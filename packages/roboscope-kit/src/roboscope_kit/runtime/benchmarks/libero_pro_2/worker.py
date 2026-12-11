# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Run LIBERO-Pro2.0 episodes against an SDK-native user policy.

Every episode reproduces one session of the upstream evaluation service (``libero_remote``,
``environment/libero.py``): a new ``OffScreenRenderEnv`` for the instance's BDDL file, then seed,
perturbation seed, reset, the base task's initial state, ten settle steps, the perturbation seed again,
the start of the perturbation rollout and the requested controller mode. The simulator owns every static
and runtime perturbation, including observation transforms and instruction changes during the episode;
the worker reads the current instruction after every step and sends it with the next observation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from roboscope_kit import EpisodeContext
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.video import VIDEO_MODES, AsyncVideoWriter, FrameRecorder

from ..libero.worker import (
    LIBERO_ABSOLUTE_ACTION,
    LIBERO_DELTA_ACTION,
    PolicyActionQueue,
    create_video_writer,
)
from ..mujoco_egl import select_mujoco_egl_device
from .protocol import INIT_STATE_ID, MAX_STEPS, SETTLE_STEPS, episode_seed, parse_instance

LIBERO_NOOP_ACTION = np.asarray([0.0] * 6 + [-1.0], dtype=np.float32)
CAMERAS = ("agentview", "robot0_eye_in_hand")
CAMERA_SIZE = 256
# Proprioceptive state a trace records: end-effector position and xyzw quaternion, gripper and arm joints.
STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_joint_pos")
# Bounds of absolute OSC_POSE targets in the upstream service (_controller_action_bounds).
ABSOLUTE_POSITION_LIMIT = np.float32(2.0)
ABSOLUTE_ROTATION_LIMIT = np.float32(np.pi)


class InvalidActionError(RuntimeError):
    """The Policy returned an action the upstream service rejects; the episode has no valid result."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--policy-socket", type=Path, required=True)
    parser.add_argument("--suite", required=True, choices=sorted(MAX_STEPS))
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument(
        "--action-representation",
        choices=(LIBERO_DELTA_ACTION, LIBERO_ABSOLUTE_ACTION),
        default=LIBERO_DELTA_ACTION,
        help="negotiated action representation: relative (delta) or absolute OSC_POSE control",
    )
    parser.add_argument("--queue-dir", type=Path, required=True)
    parser.add_argument("--worker-state-dir", type=Path, required=True)
    parser.add_argument("--video-mode", choices=VIDEO_MODES)
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--trace-dir", type=Path, help="write each episode's observation and action digests")
    parser.add_argument("--poll-interval", type=float, default=0.05)
    args = parser.parse_args()
    if args.video_mode is None:
        args.video_mode = "all" if args.video_dir is not None else "none"
    if args.video_mode != "none" and args.video_dir is None:
        parser.error("--video-mode needs --video-dir")
    if args.max_videos is not None and args.max_videos < 1:
        parser.error("--max-videos must be positive")
    return args


def load_task_manifest(path: Path, suite: str) -> dict[tuple[int, str], dict]:
    """The instances of ``suite`` in upstream task_manifest.json, with BDDL paths resolved and checked."""
    payload = json.loads(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
    entries: dict[tuple[int, str], dict] = {}
    for entry in payload["tasks"]:
        if entry["suite"] != suite:
            continue
        key = (int(entry["base_task_id"]), str(entry["case_id"]).strip().upper())
        entries[key] = {**entry, "bddl_file": (path.parent / entry["bddl_path"]).resolve()}
    return entries


def bddl_digest(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def action_bounds(env: object, absolute: bool) -> tuple[np.ndarray, np.ndarray]:
    low, high = (np.asarray(bound, dtype=np.float32) for bound in env.env.action_spec)
    if not absolute:
        return low, high
    position = [ABSOLUTE_POSITION_LIMIT] * 3
    rotation = [ABSOLUTE_ROTATION_LIMIT] * 3
    return (
        np.asarray([-value for value in position + rotation] + [low[-1]], dtype=np.float32),
        np.asarray(position + rotation + [high[-1]], dtype=np.float32),
    )


def validate_action(action: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    action = np.ascontiguousarray(action, dtype=np.float32)
    if action.shape != low.shape or not np.isfinite(action).all():
        raise InvalidActionError(
            f"action {action.tolist()} does not match the shape {low.shape} or is not finite"
        )
    if np.any(action < low) or np.any(action > high):
        raise InvalidActionError(f"action {action.tolist()} is outside the environment bounds")
    return action


def settle(env: object) -> dict:
    """Upstream _settle_environment: ten no-op steps that do not trigger a persistent D03 obstacle."""
    runtime = getattr(env.env, "perturbation_runtime", None)
    persistent = runtime is not None and runtime._persistent_d03_obstacle_name() is not None
    if persistent:
        suspended = runtime._suspend_persistent_obstacle_trigger
        runtime._suspend_persistent_obstacle_trigger = True
    try:
        observation = None
        for _ in range(SETTLE_STEPS):
            observation, _reward, _done, _info = env.step(LIBERO_NOOP_ACTION.copy())
    finally:
        if persistent:
            runtime._suspend_persistent_obstacle_trigger = suspended
    return observation


def start_episode(bddl_file: Path, init_state: np.ndarray, seed: int, absolute: bool) -> tuple[object, dict]:
    """Create and reset one environment exactly as an upstream evaluation session does."""
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_file),
        camera_names=list(CAMERAS),
        camera_heights=CAMERA_SIZE,
        camera_widths=CAMERA_SIZE,
    )
    try:
        env.seed(seed)
        env.set_perturbation_seed(seed)
        env.reset()
        env.set_init_state(init_state)
        settle(env)
        env.set_perturbation_seed(seed)
        observation = env.begin_perturbation_rollout()
        for robot in env.robots:
            robot.controller.use_delta = not absolute
    except BaseException:
        env.close()
        raise
    return env, observation


def observation_trace(observation: dict) -> dict:
    """A step's observation in a trace: a digest of both camera images and the proprioceptive state."""
    digest = hashlib.sha256()
    for key in ("agentview_image", "robot0_eye_in_hand_image"):
        digest.update(np.ascontiguousarray(observation[key], dtype=np.uint8))
    state = np.concatenate([np.asarray(observation[key], dtype=np.float32).reshape(-1) for key in STATE_KEYS])
    return {"images": digest.hexdigest()[:16], "state": state.tolist()}


def run_episode(
    env: object,
    observation: dict,
    policy: PolicyActionQueue,
    *,
    record_id: str,
    task_key: str,
    seed: int,
    max_steps: int,
    absolute: bool,
    save_frames: bool,
    trace: list[dict] | None,
) -> tuple[bool, int, str, list[np.ndarray]]:
    instruction = str(env.language_instruction)
    first_instruction = instruction
    low, high = action_bounds(env, absolute)
    recorder = FrameRecorder()
    policy.reset(
        EpisodeContext(
            episode_id=record_id,
            task_id=task_key,
            metadata={"seed": seed, "init_state_id": INIT_STATE_ID, "instruction": instruction},
        )
    )
    try:
        steps = 0
        success = False
        while True:
            if save_frames:
                recorder.append(observation["agentview_image"])
            action = validate_action(policy.step(observation, instruction, steps), low, high)
            if trace is not None:
                trace.append(
                    {
                        "step": steps,
                        **observation_trace(observation),
                        "instruction": instruction,
                        "action": action.tolist(),
                    }
                )
            observation, _reward, done, info = env.step(action)
            steps += 1
            success = bool(env.check_success())
            instruction = str(env.language_instruction)
            if done or success or steps >= max_steps:
                break
        del info
        return success, steps, first_instruction, recorder.frames
    finally:
        policy.end_episode()


def run_chunk(
    args: argparse.Namespace,
    item: WorkItem,
    entries: dict[tuple[int, str], dict],
    init_states: dict[int, np.ndarray],
    policy: PolicyActionQueue,
    videos: AsyncVideoWriter | None,
) -> WorkResult:
    from libero.libero import benchmark

    instance = parse_instance(args.suite, str(item.payload["instance"]))
    entry = entries.get((instance.task_id, instance.case_id))
    if entry is None:
        raise RuntimeError(f"task_manifest.json has no {args.suite} instance {instance.key}")
    if bddl_digest(entry["bddl_file"]) != entry["bddl_sha256"]:
        raise RuntimeError(f"{entry['bddl_file']} does not match its task_manifest.json SHA-256")
    if instance.task_id not in init_states:
        suite = benchmark.get_benchmark_dict()[args.suite]()
        init_states[instance.task_id] = suite.get_task_init_states(instance.task_id)
    init_state = init_states[instance.task_id][INIT_STATE_ID]
    absolute = args.action_representation == LIBERO_ABSOLUTE_ACTION
    max_steps = int(entry["max_steps"])
    records: list[EvaluationRecord] = []
    started = time.perf_counter()
    inference_wait_before = policy.inference_wait_s
    instruction = ""
    start = int(item.payload["start_episode"])
    for episode_index in range(start, start + int(item.payload["num_trials"])):
        seed = episode_seed(episode_index)
        record_id = f"{instance.key}-episode-{episode_index:04d}"
        episode_started = time.perf_counter()
        env, observation = start_episode(entry["bddl_file"], init_state, seed, absolute)
        trace: list[dict] | None = [] if args.trace_dir is not None else None
        try:
            success, steps, instruction, frames = run_episode(
                env,
                observation,
                policy,
                record_id=record_id,
                task_key=instance.key,
                seed=seed,
                max_steps=max_steps,
                absolute=absolute,
                save_frames=videos is not None and videos.records,
                trace=trace,
            )
        finally:
            env.close()
        metadata: dict[str, object] = {
            "instance": instance.key,
            "task_id": instance.task_id,
            "case_id": instance.case_id,
            "group": instance.group,
            "episode_index": episode_index,
            "seed": seed,
            "init_state_id": INIT_STATE_ID,
        }
        if trace is not None:
            args.trace_dir.mkdir(parents=True, exist_ok=True)
            (args.trace_dir / f"{record_id}.json").write_text(
                json.dumps({**metadata, "success": success, "steps": steps, "trace": trace}),
                encoding="utf-8",
            )
        if videos is not None:
            video = videos.submit(record_id, instruction, success, frames)
            if video is not None:
                metadata["video"] = video
        del frames
        records.append(
            EvaluationRecord(
                record_id=record_id,
                success=success,
                steps=steps,
                elapsed_s=time.perf_counter() - episode_started,
                metadata=metadata,
            )
        )
    return WorkResult(
        item_id=item.item_id,
        group_id=item.group_id,
        worker_id=args.worker_id,
        records=tuple(records),
        metadata={
            "suite": args.suite,
            "instance": instance.key,
            "task_id": instance.task_id,
            "case_id": instance.case_id,
            "group": instance.group,
            "max_steps": max_steps,
            "task_description": instruction,
            "elapsed_s": time.perf_counter() - started,
            "inference_wait_s": policy.inference_wait_s - inference_wait_before,
            "policy_encoding": policy.encoding,
        },
    )


def main() -> None:
    args = parse_args()
    if args.poll_interval <= 0:
        raise ValueError("poll-interval must be positive")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    select_mujoco_egl_device()
    entries = load_task_manifest(args.task_manifest, args.suite)
    init_states: dict[int, np.ndarray] = {}
    policy = PolicyActionQueue(args.policy_socket)
    args.chunk_camera_rendering = False
    videos = create_video_writer(args)
    try:
        WorkerLoop(
            worker_id=args.worker_id,
            queue_dir=args.queue_dir,
            state_dir=args.worker_state_dir,
            poll_interval_s=args.poll_interval,
        ).run(lambda item: run_chunk(args, item, entries, init_states, policy, videos))
    finally:
        if videos is not None:
            videos.close()


if __name__ == "__main__":
    main()
