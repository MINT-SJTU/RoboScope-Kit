# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""RoboDojo's single- and batched-environment evaluation loops for a RoboScope Policy."""

from __future__ import annotations

import os
import time
from collections import deque

import numpy as np

from roboscope_kit import Observation


def _observation(episode_id, step, raw):
    vision, state = raw["vision"], raw["state"]
    joints = []
    for side in ("left", "right"):
        arm = np.asarray(state[f"{side}_arm_joint_state"], dtype=np.float32).reshape(-1)
        grip = np.asarray(state[f"{side}_ee_joint_state"], dtype=np.float32).reshape(-1)
        if arm.shape != (6,) or grip.shape != (1,):
            raise ValueError("RoboDojo X5 observation requires six joints and one gripper per arm")
        joints.extend((arm, grip))
    instruction = raw.get("instruction", "")
    if isinstance(instruction, (list, tuple)):
        instruction = instruction[0] if instruction else ""
    return Observation(
        episode_id=episode_id,
        step=step,
        features={
            "images.head": np.array(vision["cam_head"]["color"], dtype=np.uint8, order="C", copy=True),
            "images.left_wrist": np.array(
                vision["cam_left_wrist"]["color"], dtype=np.uint8, order="C", copy=True
            ),
            "images.right_wrist": np.array(
                vision["cam_right_wrist"]["color"], dtype=np.uint8, order="C", copy=True
            ),
            "state.joints": np.concatenate(joints),
            "state.ee_pose": np.concatenate([
                np.asarray(state[f"{side}_ee_pose"], dtype=np.float32).reshape(7)
                for side in ("left", "right")
            ]),
            "language.instruction": str(instruction or ""),
        },
        timestamp_s=None,
    )


def _quaternion(qxyz):
    xyz = np.asarray(qxyz, dtype=np.float64)
    squared_norm = float(np.dot(xyz, xyz))
    if squared_norm > 1.0 + 1e-5:
        raise ValueError("RoboDojo compact quaternion xyz squared norm exceeds one")
    if squared_norm > 1.0:
        xyz = xyz / np.sqrt(squared_norm)
        squared_norm = 1.0
    return np.concatenate(([np.sqrt(1.0 - squared_norm)], xyz)).astype(np.float32)


def _action(row, representation):
    row = np.asarray(row, dtype=np.float32)
    if row.shape != (14,) or not np.isfinite(row).all():
        raise ValueError("RoboDojo Policy actions must contain 14 finite values")
    if representation == "robodojo.x5-joint-v1":
        return {
            "left_arm_joint_state": row[:6],
            "left_ee_joint_state": row[6:7],
            "right_arm_joint_state": row[7:13],
            "right_ee_joint_state": row[13:14],
        }
    if representation == "robodojo.x5-ee-compact-quat-v1":
        return {
            "left_ee_pose": np.concatenate((row[:3], _quaternion(row[3:6]))),
            "left_ee_joint_state": row[6:7],
            "right_ee_pose": np.concatenate((row[7:10], _quaternion(row[10:13]))),
            "right_ee_joint_state": row[13:14],
        }
    raise ValueError(f"unsupported RoboDojo action representation: {representation!r}")


def _normalize_actions(raw_actions) -> np.ndarray:
    actions = np.asarray(raw_actions, dtype=np.float32)
    if actions.ndim == 1:
        actions = actions[None, :]
    if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != 14:
        raise ValueError("RoboDojo Policy returned an invalid action chunk")
    return actions


def _render_warmup_frames() -> int:
    """Intermediate RTX warmup frames rendered before each observed step (-1 renders every step)."""
    return int(os.environ.get("ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES", "-1"))


def _steps_to_next_obs(step: int, stride: int, remaining_in_chunk: int) -> int:
    """Steps until the next camera observation (either strided observe or next chunk act)."""
    to_stride = stride - (step % stride)
    return min(to_stride, remaining_in_chunk)


def _render_skipped_step(TASK_ENV) -> None:
    obs_manager = getattr(TASK_ENV, "obs_manager", None)
    if obs_manager is not None and hasattr(obs_manager, "render_for_capture"):
        obs_manager.render_for_capture()
    else:
        TASK_ENV.get_obs()


def eval_one_episode(TASK_ENV, model_client):
    task = str(TASK_ENV.task_name)
    layout_id = int(TASK_ENV.env_seeds[0])
    representation = os.environ["ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION"]
    step_updates = os.environ.get("ROBOSCOPE_ROBODOJO_STEP_UPDATES") == "1"
    stride = int(os.environ.get("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", "1"))
    warmup_frames = _render_warmup_frames()
    episode_id = model_client.begin_episode(task, layout_id)
    started = time.monotonic()
    try:
        while not TASK_ENV.is_episode_end():
            step = int(TASK_ENV.take_action_cnt[0])
            observation = _observation(episode_id, step, TASK_ENV.get_obs())
            actions = _normalize_actions(model_client.act(observation))
            chunk_len = len(actions)
            for index, action in enumerate(actions):
                TASK_ENV.take_action(_action(action, representation))
                if TASK_ENV.is_episode_end():
                    break
                if step_updates and index + 1 < chunk_len:
                    step = int(TASK_ENV.take_action_cnt[0])
                    if step % stride == 0:
                        observation = _observation(episode_id, step, TASK_ENV.get_obs())
                        model_client.observe(observation)
                    elif warmup_frames < 0 or _steps_to_next_obs(step, stride, chunk_len - index - 1) <= warmup_frames:
                        # Keep RTX rendering so temporal state stays warm without reading back
                        # unused images, deep-copying, or encoding video.
                        _render_skipped_step(TASK_ENV)
    except BaseException as primary:
        try:
            model_client.end_episode()
        except BaseException as cleanup:
            raise primary from cleanup
        raise
    finally:
        TASK_ENV._roboscope_episode_elapsed_s = time.monotonic() - started
    if model_client.episode_id:
        model_client.end_episode()


def eval_one_episode_batch(TASK_ENV, model_client):
    task = str(TASK_ENV.task_name)
    representation = os.environ["ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION"]
    step_updates = os.environ.get("ROBOSCOPE_ROBODOJO_STEP_UPDATES") == "1"
    stride = int(os.environ.get("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", "1"))
    warmup_frames = _render_warmup_frames()

    active_envs = list(TASK_ENV.get_running_env_idx_list())
    if not active_envs:
        TASK_ENV._roboscope_episode_elapsed_s = 0.0
        TASK_ENV._roboscope_episode_elapsed_s_by_env = {}
        return

    episode_ids = {
        env_idx: model_client.begin_episode_for_env(env_idx, task, int(TASK_ENV.env_seeds[env_idx]))
        for env_idx in active_envs
    }
    queued_actions: dict[int, deque[np.ndarray]] = {env_idx: deque() for env_idx in active_envs}
    elapsed_by_env: dict[int, float] = {}
    started = time.monotonic()
    try:
        while True:
            still_running = [env_idx for env_idx in active_envs if not TASK_ENV.end_flag[env_idx]]
            if not still_running:
                break

            need_act = [env_idx for env_idx in still_running if not queued_actions[env_idx]]
            if need_act:
                raw_batch = TASK_ENV.get_obs_batch(env_idx_list=need_act)
                observations = [
                    _observation(episode_ids[env_idx], int(TASK_ENV.take_action_cnt[env_idx]), raw)
                    for env_idx, raw in zip(need_act, raw_batch, strict=True)
                ]
                chunks = model_client.act_many(observations)
                for env_idx, raw_actions in zip(need_act, chunks, strict=True):
                    queued_actions[env_idx].extend(_normalize_actions(raw_actions))

            step_actions = [_action(queued_actions[env_idx].popleft(), representation) for env_idx in still_running]
            TASK_ENV.take_action_batch(step_actions, env_idx_list=still_running)

            now = time.monotonic()
            continuing = []
            for env_idx in still_running:
                if TASK_ENV.end_flag[env_idx]:
                    elapsed_by_env[env_idx] = now - started
                    model_client.end_episode_for_env(env_idx)
                else:
                    continuing.append(env_idx)
            if not continuing:
                break

            if step_updates:
                # Envs with remaining queued actions are on intermediate chunk steps.
                mid_chunk = [env_idx for env_idx in continuing if queued_actions[env_idx]]
                if mid_chunk:
                    observed_envs = [
                        env_idx for env_idx in mid_chunk if int(TASK_ENV.take_action_cnt[env_idx]) % stride == 0
                    ]
                    if observed_envs:
                        obs_batch = TASK_ENV.get_obs_batch(env_idx_list=observed_envs)
                        for env_idx, raw in zip(observed_envs, obs_batch, strict=True):
                            model_client.observe(
                                _observation(episode_ids[env_idx], int(TASK_ENV.take_action_cnt[env_idx]), raw)
                            )
                    elif not any(not queued_actions[env_idx] for env_idx in continuing):
                        should_render = warmup_frames < 0 or any(
                            _steps_to_next_obs(
                                int(TASK_ENV.take_action_cnt[env_idx]), stride, len(queued_actions[env_idx])
                            )
                            <= warmup_frames
                            for env_idx in mid_chunk
                        )
                        if should_render:
                            _render_skipped_step(TASK_ENV)
    except BaseException as primary:
        try:
            model_client.end_all_episodes()
        except BaseException as cleanup:
            raise primary from cleanup
        raise
    finally:
        finished = time.monotonic() - started
        for env_idx in active_envs:
            elapsed_by_env.setdefault(env_idx, finished)
        TASK_ENV._roboscope_episode_elapsed_s = finished
        TASK_ENV._roboscope_episode_elapsed_s_by_env = elapsed_by_env
    model_client.end_all_episodes()
