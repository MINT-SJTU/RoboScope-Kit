# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""RoboDojo's single- and batched-environment evaluation loops for a RoboScope Policy."""

from __future__ import annotations

import contextlib
import os
import time
from collections import deque
from copy import deepcopy

import numpy as np

from roboscope_kit import ActionChunk, EpisodeControl, Observation


def _observation(episode_id, step, raw, native_status=None, *, images_omitted=False):
    vision = raw.get("vision") or {}
    state = raw["state"]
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
    metadata = {}
    if images_omitted:
        metadata["images_omitted"] = True
    if native_status is not None:
        metadata["robodojo_status"] = dict(native_status)
        other = deepcopy(
            {key: value for key, value in raw.items() if key not in ("vision", "state", "instruction")}
        )
        metadata["robodojo_native"] = {
            "state": deepcopy(state),
            "vision": {}
            if images_omitted
            else deepcopy(
                {
                    name: {key: value for key, value in camera.items() if key != "color"}
                    if name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                    else camera
                    for name, camera in vision.items()
                }
            ),
            "other": other,
        }
    features = {
        "state.joints": np.concatenate(joints),
        "state.ee_pose": np.concatenate([
            np.asarray(state[f"{side}_ee_pose"], dtype=np.float32).reshape(7)
            for side in ("left", "right")
        ]),
        "language.instruction": str(instruction or ""),
    }
    if not images_omitted:
        features["images.head"] = np.array(
            vision["cam_head"]["color"], dtype=np.uint8, order="C", copy=True
        )
        features["images.left_wrist"] = np.array(
            vision["cam_left_wrist"]["color"], dtype=np.uint8, order="C", copy=True
        )
        features["images.right_wrist"] = np.array(
            vision["cam_right_wrist"]["color"], dtype=np.uint8, order="C", copy=True
        )
    return Observation(
        episode_id=episode_id,
        step=step,
        features=features,
        timestamp_s=None,
        metadata=metadata,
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


def _capture_already_rendered_raw(task_env):
    """Read full observation when ``obs_manager.render_for_capture()`` already ran for this step."""
    if getattr(task_env, "physx_monitor_enabled", False):
        if hasattr(task_env, "_check_physx_broken_envs"):
            task_env._check_physx_broken_envs()
        if hasattr(task_env, "_check_endpose_finite"):
            task_env._check_endpose_finite([0])
    obs_manager = getattr(task_env, "obs_manager", None)
    if obs_manager is not None and hasattr(obs_manager, "get_obs"):
        data = obs_manager.get_obs(env_idx_list=[0])
        raw = data[0] if isinstance(data, dict) and 0 in data else data
        if isinstance(raw, dict) and "vision" in raw and "state" in raw:
            end_flag = getattr(task_env, "end_flag", None)
            if hasattr(task_env, "_stream_vision") and (not end_flag or not end_flag[0]):
                task_env._stream_vision(0, raw)
            return raw
    return task_env.get_obs()


def _state_only_raw(task_env):
    """Read proprioceptive and task metadata without camera capture or GPU->CPU image readback."""
    if getattr(task_env, "physx_monitor_enabled", False):
        if hasattr(task_env, "_check_physx_broken_envs"):
            task_env._check_physx_broken_envs()
        if hasattr(task_env, "_check_endpose_finite"):
            task_env._check_endpose_finite([0])
    obs_manager = getattr(task_env, "obs_manager", None)
    if obs_manager is not None and hasattr(obs_manager, "get_obs"):
        saved = getattr(obs_manager, "capture_manager", None)
        if saved is not None:
            obs_manager.capture_manager = None
        try:
            data = obs_manager.get_obs(env_idx_list=[0])
        finally:
            if saved is not None:
                obs_manager.capture_manager = saved
        raw = data[0] if isinstance(data, dict) and 0 in data else data
        if isinstance(raw, dict) and "state" in raw:
            return raw
    return task_env.get_obs()


def _native_status(task_env):
    """Benchmark-level episode status metadata for interactive policies."""
    try:
        from env.camera_manager.capture import render_sync  # noqa: F401
        pictures_behind = 0
    except Exception:  # noqa: BLE001 - older evaluation client
        pictures_behind = 1
    info = {"pictures_behind": pictures_behind}
    taken = getattr(task_env, "take_action_cnt", None)
    try:
        info["step"] = int(taken[0])
    except (TypeError, IndexError, ValueError):
        if isinstance(getattr(task_env, "episode_step", None), int):
            info["step"] = task_env.episode_step
    for name in ("step_lim", "episode_step_limit"):
        try:
            info["step_limit"] = int(getattr(task_env, name))
            break
        except (TypeError, ValueError, AttributeError):
            continue
    for name in ("task_name", "eval_seed"):
        value = getattr(task_env, name, None)
        if value is not None:
            info[name] = value
    with contextlib.suppress(TypeError, IndexError, ValueError, AttributeError):
        info["layout"] = int(task_env.env_seeds[0])
    return info


def _judge_as_it_stands(task_env):
    if task_env.is_episode_end() or not hasattr(task_env, "success"):
        return
    running = task_env.get_running_env_idx_list() if hasattr(task_env, "get_running_env_idx_list") else [0]
    for env_idx in running:
        task_env.success[env_idx] = False
    task_env.is_episode_end()


def _close_episode(task_env, model_client, episode_id, interactive):
    try:
        if interactive:
            _judge_as_it_stands(task_env)
            outcome = _native_status(task_env)
            try:
                outcome["success"] = bool(task_env.success[0])
            except (TypeError, IndexError, AttributeError):
                outcome["success"] = False
            model_client.episode_outcome(episode_id, outcome)
    finally:
        if interactive:
            model_client.end_episode(episode_id)
        else:
            model_client.end_episode()


def _maybe_disable_video(task_env) -> None:
    """Skip unused per-camera ffmpeg writers when the runtime does not collect native videos."""
    if os.environ.get("ROBOSCOPE_ROBODOJO_SKIP_VIDEO") == "1" and hasattr(task_env, "_stream_vision"):
        task_env._stream_vision = lambda *_args, **_kwargs: None


def eval_one_episode(TASK_ENV, model_client):
    _maybe_disable_video(TASK_ENV)
    task = str(TASK_ENV.task_name)
    layout_id = int(TASK_ENV.env_seeds[0])
    representation = os.environ["ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION"]
    step_updates = os.environ.get("ROBOSCOPE_ROBODOJO_STEP_UPDATES") == "1"
    interactive = os.environ.get("ROBOSCOPE_ROBODOJO_INTERACTIVE") == "1"
    stride = int(os.environ.get("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", "1"))
    warmup_frames = _render_warmup_frames()
    episode_id = model_client.begin_episode(task, layout_id)
    started = time.monotonic()
    need_images = True
    unrendered_steps = 0
    warmed_frames = 0
    rendered_step: int | None = None
    try:
        while not TASK_ENV.is_episode_end():
            step = int(TASK_ENV.take_action_cnt[0])
            if need_images:
                if interactive and rendered_step == step:
                    raw = _capture_already_rendered_raw(TASK_ENV)
                else:
                    if interactive and unrendered_steps > 0 and warmup_frames > 0:
                        needed = min(unrendered_steps, warmup_frames) - warmed_frames
                        for _ in range(max(0, needed)):
                            _render_skipped_step(TASK_ENV)
                    raw = TASK_ENV.get_obs()
                unrendered_steps = 0
                warmed_frames = 0
                rendered_step = step
            else:
                raw = _state_only_raw(TASK_ENV)
            observation = _observation(
                episode_id,
                step,
                raw,
                _native_status(TASK_ENV) if interactive else None,
                images_omitted=not need_images,
            )
            answer = model_client.act(observation)
            while isinstance(answer, EpisodeControl) and answer.kind == "wait":
                if not interactive:
                    raise RuntimeError("unexpected interactive policy response")
                poll_started = time.monotonic()
                answer = model_client.poll(episode_id)
                if isinstance(answer, EpisodeControl) and answer.kind == "wait":
                    # Avoid tight spinning if a policy returns wait immediately rather than long-polling.
                    if time.monotonic() - poll_started < 0.02:
                        time.sleep(0.05)
            if isinstance(answer, EpisodeControl):
                if not interactive:
                    raise RuntimeError("unexpected interactive policy response")
                if answer.kind == "finish":
                    break
                if answer.kind == "observe":
                    need_images = True
                    continue
                raise RuntimeError(f"unexpected interactive policy response: {answer.kind!r}")
            observe_images = answer.observe_images if isinstance(answer, ActionChunk) else True
            raw_actions = answer.actions if isinstance(answer, ActionChunk) else answer
            actions = _normalize_actions(raw_actions)
            chunk_len = len(actions)
            for index, action in enumerate(actions):
                TASK_ENV.take_action(_action(action, representation))
                rendered_step = None
                if TASK_ENV.is_episode_end():
                    break
                if index + 1 < chunk_len:
                    if step_updates:
                        step = int(TASK_ENV.take_action_cnt[0])
                        if step % stride == 0:
                            observation = _observation(episode_id, step, TASK_ENV.get_obs())
                            model_client.observe(observation)
                            rendered_step = step
                        elif (
                            warmup_frames < 0
                            or _steps_to_next_obs(step, stride, chunk_len - index - 1) <= warmup_frames
                        ):
                            _render_skipped_step(TASK_ENV)
                            rendered_step = step
                    elif interactive:
                        if warmup_frames < 0 or (
                            observe_images and (chunk_len - index - 1) <= warmup_frames
                        ):
                            # Keep RTX temporal state warm across multi-step open-loop trajectories
                            # without GPU->CPU image readbacks or per-waypoint IPC.
                            _render_skipped_step(TASK_ENV)
                            warmed_frames += 1
                            rendered_step = int(TASK_ENV.take_action_cnt[0])
                        else:
                            unrendered_steps += 1
                            warmed_frames = 0
            if interactive and not TASK_ENV.is_episode_end():
                if not observe_images:
                    if warmup_frames < 0:
                        _render_skipped_step(TASK_ENV)
                        warmed_frames += 1
                        rendered_step = int(TASK_ENV.take_action_cnt[0])
                    else:
                        unrendered_steps += 1
                        warmed_frames = 0
                    need_images = False
                else:
                    need_images = True
    except BaseException as primary:
        try:
            _close_episode(TASK_ENV, model_client, episode_id, interactive)
        except BaseException as cleanup:
            raise primary from cleanup
        raise
    finally:
        TASK_ENV._roboscope_episode_elapsed_s = time.monotonic() - started
    if model_client.episode_id:
        _close_episode(TASK_ENV, model_client, episode_id, interactive)


def eval_one_episode_batch(TASK_ENV, model_client):
    _maybe_disable_video(TASK_ENV)
    if os.environ.get("ROBOSCOPE_ROBODOJO_INTERACTIVE") == "1":
        num_envs = int(getattr(TASK_ENV, "num_envs", len(getattr(TASK_ENV, "env_seeds", ()))))
        if num_envs > 1:
            raise ValueError("interactive RoboDojo policies require one environment per worker")
        eval_one_episode(TASK_ENV, model_client)
        return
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
            need_observe = (
                [
                    env_idx
                    for env_idx in still_running
                    if queued_actions[env_idx]
                    and int(TASK_ENV.take_action_cnt[env_idx]) > 0
                    and int(TASK_ENV.take_action_cnt[env_idx]) % stride == 0
                ]
                if step_updates
                else []
            )
            need_obs = need_act + need_observe
            if need_obs:
                raw_batch = TASK_ENV.get_obs_batch(env_idx_list=need_obs)
                raw_by_env = dict(zip(need_obs, raw_batch, strict=True))
                for env_idx in need_observe:
                    model_client.observe(
                        _observation(
                            episode_ids[env_idx],
                            int(TASK_ENV.take_action_cnt[env_idx]),
                            raw_by_env[env_idx],
                        )
                    )
                if need_act:
                    observations = [
                        _observation(
                            episode_ids[env_idx], int(TASK_ENV.take_action_cnt[env_idx]), raw_by_env[env_idx]
                        )
                        for env_idx in need_act
                    ]
                    chunks = model_client.act_many(observations)
                    for env_idx, raw_actions in zip(need_act, chunks, strict=True):
                        queued_actions[env_idx].extend(_normalize_actions(raw_actions))
            elif step_updates:
                should_render = warmup_frames < 0 or any(
                    _steps_to_next_obs(
                        int(TASK_ENV.take_action_cnt[env_idx]), stride, len(queued_actions[env_idx])
                    )
                    <= warmup_frames
                    for env_idx in still_running
                )
                if should_render:
                    _render_skipped_step(TASK_ENV)

            step_actions = [
                _action(queued_actions[env_idx].popleft(), representation) for env_idx in still_running
            ]
            TASK_ENV.take_action_batch(step_actions, env_idx_list=still_running)

            now = time.monotonic()
            for env_idx in still_running:
                if TASK_ENV.end_flag[env_idx]:
                    elapsed_by_env[env_idx] = now - started
                    model_client.end_episode_for_env(env_idx)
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
