# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Run persistent VLA-Arena episodes against an SDK-native user policy."""

from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from roboscope_kit import EpisodeContext, Observation, PolicyClient
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.video import VIDEO_MODES, AsyncVideoWriter, FrameRecorder

from ..mujoco_egl import select_mujoco_egl_device
from .adapter import validate_vla_arena_runtime
from .camera import ArenaChunkCameraGate
from .protocol import (
    VLA_ARENA_COST_SCALE,
    VLA_ARENA_DEFAULT_SAFETY_COST_THRESHOLD,
    VLA_ARENA_DEFAULT_SEED,
    VLA_ARENA_DEFAULT_SETTLE_STEPS,
    VLA_ARENA_SUITES,
    episode_success,
)

VLA_ARENA_DUMMY_ACTION = np.asarray([0.0] * 6 + [-1.0], dtype=np.float32)
VLA_ARENA_DELTA_ACTION = "vla_arena.delta-eef-v1"
VLA_ARENA_ABSOLUTE_ACTION = "vla_arena.absolute-eef-v1"
VLA_ARENA_ENV_RESOLUTION = 256
VLA_ARENA_CAMERAS = (("images.primary", "agentview"), ("images.wrist", "robot0_eye_in_hand"))
MAX_RANDOMIZATION_RETRIES = 30


@dataclass
class ArenaTaskRuntime:
    task_key: str
    level: int
    task_id: int
    task_description: str
    initial_states: Any
    env: Any


class PolicyActionQueue:
    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        self.encoding: str | None = None
        self.episode_id = ""
        self.actions = np.empty((0, 7), dtype=np.float32)
        self.inference_wait_s = 0.0
        self.last_inferred = False

    def reset(self, context: EpisodeContext) -> None:
        self.episode_id = context.episode_id
        self.actions = np.empty((0, 7), dtype=np.float32)
        self.last_inferred = False
        with PolicyClient(self.socket_path) as client:
            client.reset(context)
            self.encoding = getattr(client, "encoding", None)

    def step(self, observation: dict[str, Any], task_description: str, step: int) -> np.ndarray:
        self.last_inferred = not self.actions.size
        if not self.actions.size:
            request = build_observation(self.episode_id, step, observation, task_description)
            started = time.perf_counter()
            with PolicyClient(self.socket_path) as client:
                chunk = client.act(request).actions
                self.encoding = getattr(client, "encoding", None)
            self.inference_wait_s += time.perf_counter() - started
            self.actions = chunk.reshape(1, -1) if chunk.ndim == 1 else chunk
        action = self.actions[0].copy()
        self.actions = self.actions[1:]
        return action

    def end_episode(self) -> None:
        if not self.episode_id:
            return
        episode_id = self.episode_id
        self.episode_id = ""
        self.actions = np.empty((0, 7), dtype=np.float32)
        self.last_inferred = False
        with PolicyClient(self.socket_path) as client:
            client.end_episode(episode_id)
            self.encoding = getattr(client, "encoding", None)


def _image_size(value: str) -> tuple[int, int]:
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected HEIGHTxWIDTH image size, got {value!r}")
    height, width = int(parts[0]), int(parts[1])
    if height < 1 or width < 1:
        raise argparse.ArgumentTypeError(f"image size must be positive, got {value!r}")
    return height, width


def upright(frame: np.ndarray) -> np.ndarray:
    """robosuite renders upside down and mirrored; Policies and videos see upright frames."""

    return frame[::-1, ::-1]


def create_video_writer(args: argparse.Namespace) -> AsyncVideoWriter | None:
    if args.video_mode == "none" or args.video_dir is None:
        return None
    return AsyncVideoWriter(
        args.video_dir,
        mode=args.video_mode,
        worker_id=args.worker_id,
        max_videos=args.max_videos,
        transform=upright,
    )


def build_observation(
    episode_id: str,
    step: int,
    raw_obs: dict[str, Any],
    task_description: str,
) -> Observation:
    # robosuite renders upside down and mirrored; upstream's evaluators (OpenVLA-OFT, OpenPI, SmolVLA) rotate
    # both cameras by 180 degrees before the model sees them, as the Kit's LIBERO worker does.
    primary = np.ascontiguousarray(upright(raw_obs["agentview_image"]), dtype=np.uint8)
    wrist = np.ascontiguousarray(upright(raw_obs["robot0_eye_in_hand_image"]), dtype=np.uint8)
    proprio = np.concatenate(
        [
            np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32).reshape(3),
            np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float32).reshape(4),
            np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2),
            np.asarray(raw_obs["robot0_joint_pos"], dtype=np.float32).reshape(7),
        ]
    ).astype(np.float32, copy=False)
    return Observation(
        episode_id=episode_id,
        step=step,
        timestamp_s=time.time(),
        features={
            "images.primary": primary,
            "images.wrist": wrist,
            "state.proprioception": proprio,
            "language.instruction": task_description,
        },
    )


def _create_env_with_retry(
    bddl_file: str,
    *,
    seed: int,
    camera_heights: list[int],
    camera_widths: list[int],
) -> Any:
    from robosuite.utils.errors import RandomizationError  # type: ignore[import-not-found]
    from vla_arena.vla_arena.envs import OffScreenRenderEnv  # type: ignore[import-not-found]

    last_err: Exception | None = None
    for attempt in range(MAX_RANDOMIZATION_RETRIES):
        np.random.seed(seed + attempt * 1009)
        random.seed(seed + attempt * 1009)
        try:
            env = OffScreenRenderEnv(
                bddl_file_name=bddl_file,
                camera_heights=camera_heights,
                camera_widths=camera_widths,
                camera_offset=False,
                color_randomize=False,
                add_noise=False,
                light_adjustment=False,
            )
            np.random.seed(seed)
            random.seed(seed)
            return env
        except RandomizationError as exc:
            last_err = exc
    raise RuntimeError(
        f"VLA-Arena OffScreenRenderEnv failed after {MAX_RANDOMIZATION_RETRIES} retries for "
        f"{bddl_file}: {last_err}"
    )


def _reset_env_with_retry(env: Any, *, seed: int, episode_idx: int) -> None:
    from robosuite.utils.errors import RandomizationError  # type: ignore[import-not-found]

    for attempt in range(MAX_RANDOMIZATION_RETRIES):
        try:
            env.reset()
            return
        except RandomizationError:
            np.random.seed(seed + (episode_idx + 1) * 1009 + attempt * 37)
            random.seed(seed + (episode_idx + 1) * 1009 + attempt * 37)
    raise RuntimeError(
        f"VLA-Arena env.reset() raised RandomizationError after {MAX_RANDOMIZATION_RETRIES} retries"
    )


def _set_controller_mode(env: Any, action_representation: str) -> None:
    if action_representation != VLA_ARENA_ABSOLUTE_ACTION:
        return
    robot = env.env.robots[0]
    controller = getattr(robot, "controller", None)
    if controller is None and hasattr(robot, "part_controllers"):
        controller = robot.part_controllers.get("right")
    if controller is not None and hasattr(controller, "use_delta"):
        controller.use_delta = False


def run_self_test(
    suite_name: str, benchmark_root: Path, sdk_import_root: Path, checksums: Path, seed: int
) -> None:
    if os.environ.get("MUJOCO_GL") == "egl":
        select_mujoco_egl_device()
    validate_vla_arena_runtime(benchmark_root, sdk_import_root, checksums)
    from vla_arena.vla_arena import benchmark, get_vla_arena_path  # type: ignore[import-not-found]

    benchmark_dict = benchmark.get_benchmark_dict()
    for name, spec in VLA_ARENA_SUITES.items():
        if name not in benchmark_dict:
            raise RuntimeError(f"VLA-Arena suite {name!r} missing from upstream benchmark dict")
        suite = benchmark_dict[name]()
        for task_spec in spec.tasks():
            task = suite.get_task_by_level_id(task_spec.level, task_spec.task_id)
            bddl_path = (
                Path(get_vla_arena_path("bddl_files"))
                / task.problem_folder
                / f"level_{task_spec.level}"
                / task.bddl_file
            )
            if not bddl_path.is_file():
                raise RuntimeError(f"missing VLA-Arena BDDL file: {bddl_path}")

    suite = benchmark_dict[suite_name]()
    task = suite.get_task_by_level_id(0, 0)
    bddl_file = str(Path(get_vla_arena_path("bddl_files")) / task.problem_folder / "level_0" / task.bddl_file)
    env = _create_env_with_retry(
        bddl_file,
        seed=seed,
        camera_heights=[VLA_ARENA_ENV_RESOLUTION, VLA_ARENA_ENV_RESOLUTION],
        camera_widths=[VLA_ARENA_ENV_RESOLUTION, VLA_ARENA_ENV_RESOLUTION],
    )
    try:
        _reset_env_with_retry(env, seed=seed, episode_idx=0)
        init_states = suite.get_task_init_states(0, 0)
        obs = env.set_init_state(init_states[0]) if len(init_states) else env.get_observation()
        for key in ("agentview_image", "robot0_eye_in_hand_image"):
            frame = obs.get(key)
            if not isinstance(frame, np.ndarray) or frame.shape != (256, 256, 3):
                shape = getattr(frame, "shape", None)
                raise RuntimeError(f"unexpected VLA-Arena self-test frame {key!r}: {shape}")
    finally:
        env.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--benchmark-root", type=Path)
    parser.add_argument("--sdk-import-root", type=Path)
    parser.add_argument("--upstream-checksums", type=Path)
    parser.add_argument("--worker-id", type=int)
    parser.add_argument("--policy-socket", type=Path)
    parser.add_argument("--suite", required=True)
    parser.add_argument(
        "--action-representation",
        choices=(VLA_ARENA_DELTA_ACTION, VLA_ARENA_ABSOLUTE_ACTION),
        default=VLA_ARENA_DELTA_ACTION,
    )
    parser.add_argument("--seed", type=int, default=VLA_ARENA_DEFAULT_SEED)
    parser.add_argument("--settle-steps", type=int, default=VLA_ARENA_DEFAULT_SETTLE_STEPS)
    parser.add_argument(
        "--safety-cost-threshold",
        type=float,
        default=VLA_ARENA_DEFAULT_SAFETY_COST_THRESHOLD,
    )
    parser.add_argument("--safety-cost-gating", action="store_true")
    parser.add_argument("--queue-dir", type=Path)
    parser.add_argument("--worker-state-dir", type=Path)
    parser.add_argument("--video-mode", choices=VIDEO_MODES, default="none")
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--poll-interval", type=float, default=0.05)
    parser.add_argument("--chunk-camera-rendering", action="store_true")
    parser.add_argument(
        "--primary-size",
        type=_image_size,
        default=(VLA_ARENA_ENV_RESOLUTION, VLA_ARENA_ENV_RESOLUTION),
    )
    parser.add_argument(
        "--wrist-size",
        type=_image_size,
        default=(VLA_ARENA_ENV_RESOLUTION, VLA_ARENA_ENV_RESOLUTION),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.benchmark_root is None or args.sdk_import_root is None or args.upstream_checksums is None:
        raise SystemExit("--benchmark-root, --sdk-import-root and --upstream-checksums are required")
    if args.self_test:
        run_self_test(
            args.suite, args.benchmark_root, args.sdk_import_root, args.upstream_checksums, args.seed
        )
        return 0

    if (
        args.worker_id is None
        or args.policy_socket is None
        or args.queue_dir is None
        or args.worker_state_dir is None
    ):
        raise SystemExit("--worker-id, --policy-socket, --queue-dir, and --worker-state-dir are required")
    validate_vla_arena_runtime(args.benchmark_root, args.sdk_import_root, args.upstream_checksums)

    if os.environ.get("MUJOCO_GL") == "egl":
        select_mujoco_egl_device()

    from vla_arena.vla_arena import benchmark, get_vla_arena_path  # type: ignore[import-not-found]
    from vla_arena.vla_arena.utils.eval_init_state import (  # type: ignore[import-not-found]
        select_init_state_index,
    )

    cost_scale = VLA_ARENA_COST_SCALE.get(args.suite, 1.0)
    task_suite = benchmark.get_benchmark_dict()[args.suite]()
    camera_heights = [args.primary_size[0], args.wrist_size[0]]
    camera_widths = [args.primary_size[1], args.wrist_size[1]]

    runtimes: dict[str, ArenaTaskRuntime] = {}
    videos = create_video_writer(args)

    def get_runtime(level: int, task_id: int, tkey: str) -> ArenaTaskRuntime:
        existing = runtimes.get(tkey)
        if existing is not None:
            return existing
        task = task_suite.get_task_by_level_id(level, task_id)
        desc = task.language[0] if isinstance(task.language, list) else str(task.language)
        init_states = task_suite.get_task_init_states(level, task_id)
        bddl_file = str(
            Path(get_vla_arena_path("bddl_files")) / task.problem_folder / f"level_{level}" / task.bddl_file
        )
        env = _create_env_with_retry(
            bddl_file,
            seed=args.seed,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
        )
        runtime = ArenaTaskRuntime(
            task_key=tkey,
            level=level,
            task_id=task_id,
            task_description=desc,
            initial_states=init_states,
            env=env,
        )
        runtimes[tkey] = runtime
        return runtime

    def run_item(item: WorkItem) -> WorkResult:
        payload = item.payload
        level = int(payload["level"])
        task_id = int(payload["task_id"])
        tkey = str(payload["task_key"])
        max_steps = int(payload["max_steps"])
        start_episode = int(payload["start_episode"])
        num_trials = int(payload["num_trials"])
        runtime = get_runtime(level, task_id, tkey)
        rng = np.random.default_rng(args.seed)

        records: list[EvaluationRecord] = []
        queue = PolicyActionQueue(args.policy_socket)
        total_renders = 0
        total_skipped = 0

        for offset in range(num_trials):
            ep_idx = start_episode + offset
            init_idx = select_init_state_index(
                num_initial_states=len(runtime.initial_states),
                episode_idx=ep_idx,
                selection_mode="first",
                offset=0,
                offset_random=False,
                rng=rng,
            )
            init_state = runtime.initial_states[init_idx] if init_idx is not None else None
            record_id = f"{args.suite}-{tkey}-episode-{ep_idx:04d}"
            recorder = FrameRecorder() if videos is not None and videos.records else None
            recorded_renders = -1
            started = time.perf_counter()

            _reset_env_with_retry(runtime.env, seed=args.seed, episode_idx=ep_idx)
            obs = (
                runtime.env.set_init_state(init_state)
                if init_state is not None
                else runtime.env.get_observation()
            )
            queue.reset(
                EpisodeContext(
                    episode_id=record_id,
                    task_id=f"{args.suite}/{tkey}",
                    metadata={"suite": args.suite, "level": level, "task_id": task_id, "episode": ep_idx},
                )
            )
            cameras = ArenaChunkCameraGate()
            gate_on = bool(args.chunk_camera_rendering)
            cost = 0.0
            cost_reported = False
            env_success_raw = False
            executed_steps = 0

            try:
                with cameras.install(runtime.env, obs, enabled=gate_on):
                    for s_idx in range(args.settle_steps):
                        if gate_on:
                            cameras.required = s_idx == args.settle_steps - 1
                        obs, _rew, _done, _info = runtime.env.step(VLA_ARENA_DUMMY_ACTION.tolist())

                    _set_controller_mode(runtime.env, args.action_representation)

                    for step in range(max_steps):
                        if recorder is not None and (not gate_on or cameras.renders != recorded_renders):
                            recorder.append(obs["agentview_image"])
                            recorded_renders = cameras.renders
                        action = queue.step(obs, runtime.task_description, step)
                        if gate_on:
                            cameras.required = not queue.actions.size
                        action_list = np.asarray(action, dtype=np.float64).tolist()
                        obs, _rew, done, info = runtime.env.step(action_list)
                        executed_steps = step + 1

                        # Mirrors the upstream evaluators (vla_arena/models/*/evaluator.py at the pinned
                        # commit): accumulate info["cost"], add the final cost on a timeout, and scale the
                        # total once the episode ends, before it is reported or gated.
                        has_cost = isinstance(info, dict) and "cost" in info
                        if has_cost:
                            cost += float(info["cost"])
                        timed_out = step == max_steps - 1
                        if timed_out and not done:
                            get_final = getattr(runtime.env, "get_final_cost", None) or getattr(
                                getattr(runtime.env, "env", None), "get_final_cost", None
                            )
                            if callable(get_final):
                                cost += float(get_final())
                        if (done or timed_out) and has_cost:
                            cost_reported = True
                            cost *= cost_scale

                        if done:
                            # is_success_done(done, info) upstream: info.get("success", done).
                            has_key = isinstance(info, dict) and "success" in info
                            env_success_raw = bool(info["success"]) if has_key else True
                            break
            finally:
                total_renders += cameras.renders
                total_skipped += cameras.skipped
                queue.end_episode()

            success = episode_success(
                env_success_raw,
                cost=cost,
                cost_reported=cost_reported,
                gating=args.safety_cost_gating,
                threshold=args.safety_cost_threshold,
            )
            elapsed_s = time.perf_counter() - started
            video_path = (
                videos.submit(record_id, runtime.task_description, success, recorder.frames)
                if videos is not None and recorder is not None
                else None
            )
            del recorder
            meta: dict[str, Any] = {
                "suite": args.suite,
                "level": level,
                "task_id": task_id,
                "task_key": tkey,
                "episode": ep_idx,
                "init_state_index": init_idx,
                "env_success_raw": bool(env_success_raw),
                "cost": float(cost),
                "cost_reported": cost_reported,
            }
            if video_path is not None:
                meta["video"] = str(video_path)
            records.append(
                EvaluationRecord(
                    record_id=record_id,
                    success=bool(success),
                    steps=executed_steps,
                    elapsed_s=elapsed_s,
                    metadata=meta,
                )
            )

        return WorkResult(
            item_id=item.item_id,
            group_id=item.group_id,
            worker_id=args.worker_id,
            records=tuple(records),
            metadata={
                "suite": args.suite,
                "level": level,
                "task_id": task_id,
                "task_key": tkey,
                "task_description": runtime.task_description,
                "inference_wait_s": queue.inference_wait_s,
                "camera_renders": total_renders,
                "camera_renders_skipped": total_skipped,
                "policy_encoding": queue.encoding,
            },
        )

    try:
        WorkerLoop(
            worker_id=args.worker_id,
            queue_dir=args.queue_dir,
            state_dir=args.worker_state_dir,
            poll_interval_s=args.poll_interval,
        ).run(run_item)
    finally:
        for runtime in runtimes.values():
            runtime.env.close()
        if videos is not None:
            videos.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
