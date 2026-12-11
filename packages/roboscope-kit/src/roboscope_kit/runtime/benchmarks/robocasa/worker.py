# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Persistent RoboCasa GR1 Tabletop worker using an SDK Policy replica."""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from roboscope_kit import EpisodeContext, Observation, PolicyClient
from roboscope_kit.runtime.benchmark import (
    EvaluationRecord,
    WorkerLoop,
    WorkItem,
    WorkQueue,
    WorkResult,
)
from roboscope_kit.runtime.benchmark.video import VIDEO_FPS, VIDEO_MODES, EncodedVideos

from ..mujoco_egl import select_mujoco_egl_device

ACTION_DIMENSION = 29
STATE_KEYS = ("state.left_arm", "state.right_arm", "state.left_hand", "state.right_hand", "state.waist")
IMAGE_KEYS = ("video.ego_view", "video.ego_view_bg_crop_pad_res256_freq20")
LANGUAGE_KEY = "annotation.human.coarse_action"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--policy-socket", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--queue-dir", type=Path, required=True)
    parser.add_argument("--worker-state-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--action-steps", type=int, default=12)
    parser.add_argument("--max-episode-steps", type=int, default=720)
    parser.add_argument("--disable-video", action="store_true")
    parser.add_argument(
        "--video-mode",
        choices=VIDEO_MODES,
        help="episodes that keep a video in --video-dir (default: all unless --disable-video)",
    )
    parser.add_argument("--video-dir", type=Path, help="flat directory the episode videos go to")
    parser.add_argument("--max-videos", type=int, help="most videos the run keeps across its Workers")
    parser.add_argument("--poll-interval", type=float, default=0.05)
    args = parser.parse_args()
    if args.disable_video:
        args.video_mode = "none"
    elif args.video_mode is None:
        args.video_mode = "all"
    if args.video_mode != "none" and args.video_dir is None:
        parser.error("--video-mode needs --video-dir")
    return args


# StarVLA's VideoRecordingWrapper encodes env.render() after every second native step.
STEPS_PER_RENDER = 2


class FrameTap:
    """Hands on the frames StarVLA's ``VideoRecordingWrapper`` would encode.

    It sits where that wrapper would, under the ``MultiStepWrapper``, and forwards everything else to the
    environment it wraps. ``recorder`` is the current episode's :class:`StreamingEncoder`, or ``None``.
    """

    def __init__(self, env: Any) -> None:
        self.env = env
        self.recorder: StreamingEncoder | None = None
        self.step_count = 0

    def reset(self, **kwargs: Any) -> Any:
        result = self.env.reset(**kwargs)
        self.step_count = 1
        return result

    def step(self, action: Any) -> Any:
        result = self.env.step(action)
        self.step_count += 1
        if self.recorder is not None and self.step_count % STEPS_PER_RENDER == 0:
            self.recorder.append(self.env.render())
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)


# Frames waiting for the encoder; the episode waits rather than hold more (one frame is about 3 MB).
ENCODER_QUEUE_FRAMES = 8


class StreamingEncoder:
    """Encodes one episode's frames into ``path`` as they are rendered, on a background thread.

    It encodes as StarVLA's ``VideoRecorder.create_h264`` does (PyAV, h264, CRF 22, yuv420p, one thread), and
    writes ``<path>.ok`` once the file is complete, so :class:`EncodedVideos` never keeps a broken file.
    """

    def __init__(self, path: Path, fps: int = VIDEO_FPS) -> None:
        self.path = path
        self.fps = fps
        self.error: BaseException | None = None
        self._frames: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=ENCODER_QUEUE_FRAMES)
        self._thread = threading.Thread(target=self._run, name="video-encoder", daemon=True)
        self._thread.start()

    def append(self, frame: Any) -> None:
        self._frames.put(np.array(frame, dtype=np.uint8, copy=True))  # The renderer may reuse its buffer.

    def finish(self) -> bool:
        """Wait for the last frame; whether the video is complete."""

        self._frames.put(None)
        self._thread.join()
        if self.error is not None:
            print(f"video {self.path.name} failed: {self.error!r}", file=sys.stderr, flush=True)
            return False
        self.path.with_name(self.path.name + ".ok").touch()
        return True

    def _run(self) -> None:
        try:
            self._encode()
        except BaseException as error:  # noqa: BLE001 - reported by finish(); the episode goes on.
            self.error = error
            while self._frames.get() is not None:  # Keep taking frames so the episode never blocks.
                pass

    def _encode(self) -> None:
        import av

        with av.open(str(self.path), mode="w") as container:
            stream = container.add_stream("h264", rate=self.fps)
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "22", "profile:v": "high"}
            stream.codec_context.thread_type = "FRAME"
            stream.codec_context.thread_count = 1
            first = True
            while (frame := self._frames.get()) is not None:
                if first:
                    stream.width, stream.height = frame.shape[1], frame.shape[0]
                    first = False
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)


def create_videos(args: argparse.Namespace) -> EncodedVideos | None:
    if getattr(args, "video_mode", "none") == "none":
        return None
    videos = EncodedVideos(
        args.video_dir, mode=args.video_mode, max_videos=args.max_videos, root=args.output_dir,
    )
    videos.discard(f".tmp-w{args.worker_id}-")  # Left by an earlier attempt of this Worker that was killed.
    return videos


def _video_temp(args: argparse.Namespace, videos: EncodedVideos, task_name: str, episode_index: int) -> Path:
    name = f".tmp-w{args.worker_id}-{os.getpid()}-{task_name}-episode-{episode_index:04d}.mp4"
    return videos.directory / name


def _create_env(config: Any, tap: bool) -> Any:
    from examples.simBenchmarks.Robocasa_tabletop.eval_files.simulation_env import _create_single_env

    env = _create_single_env(config=config, idx=0)
    if tap:
        env.env = FrameTap(env.env)  # Under the MultiStepWrapper, where VideoRecordingWrapper would be.
    return env


def _latest(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim < 2 or array.shape[0] != 1:
        raise RuntimeError(f"RoboCasa observation must have one environment, received {array.shape}")
    return np.asarray(array[0, -1] if array.ndim >= 3 else array[0])


def _instruction(value: Any) -> str:
    current = value
    while isinstance(current, (list, tuple, np.ndarray)):
        if len(current) == 0:
            raise RuntimeError("RoboCasa instruction cannot be empty")
        current = current[0]
    instruction = str(current).strip()
    if not instruction:
        raise RuntimeError("RoboCasa instruction cannot be blank")
    return instruction


def build_observation(episode_id: str, step: int, native: dict[str, Any]) -> Observation:
    image_key = next((name for name in IMAGE_KEYS if name in native), None)
    if image_key is None:
        raise RuntimeError("RoboCasa observation is missing the ego-view image")
    missing_state = [name for name in STATE_KEYS if name not in native]
    if missing_state:
        raise RuntimeError(f"RoboCasa observation is missing state features: {', '.join(missing_state)}")
    state = np.concatenate([_latest(native[name]).reshape(-1) for name in STATE_KEYS])
    if state.shape != (ACTION_DIMENSION,):
        raise RuntimeError(f"RoboCasa state shape is {state.shape}, expected {(ACTION_DIMENSION,)}")
    return Observation(
        episode_id=episode_id,
        step=step,
        timestamp_s=time.time(),
        features={
            "images.primary": np.ascontiguousarray(_latest(native[image_key]), dtype=np.uint8),
            "state.proprioception": np.ascontiguousarray(state, dtype=np.float32),
            "language.instruction": _instruction(native[LANGUAGE_KEY]),
        },
    )


def native_action(chunk: np.ndarray, action_steps: int) -> dict[str, np.ndarray]:
    actions = np.asarray(chunk, dtype=np.float32)
    if actions.ndim == 1:
        actions = actions.reshape(1, -1)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIMENSION:
        raise RuntimeError(
            f"RoboCasa Policy action shape is {actions.shape}, expected (N, {ACTION_DIMENSION})"
        )
    if actions.shape[0] < action_steps:
        raise RuntimeError(
            f"RoboCasa Policy returned {actions.shape[0]} actions, but {action_steps} are required"
        )
    selected = np.ascontiguousarray(actions[:action_steps])
    return {
        "action.left_arm": selected[None, :, 0:7],
        "action.right_arm": selected[None, :, 7:14],
        "action.left_hand": selected[None, :, 14:20],
        "action.right_hand": selected[None, :, 20:26],
        "action.waist": selected[None, :, 26:29],
    }


def run_task(args: argparse.Namespace, item: WorkItem, videos: EncodedVideos | None = None) -> WorkResult:
    import gymnasium as gym
    from examples.simBenchmarks.Robocasa_tabletop.eval_files.simulation_env import (
        MultiStepConfig,
        SimulationConfig,
        VideoConfig,
    )

    task_name = str(item.payload["task_name"])
    env_name = str(item.payload["env_name"])
    episodes = int(item.payload["episodes"])
    config = SimulationConfig(
        env_name=env_name,
        n_episodes=1,
        n_envs=1,
        # StarVLA's video wrapper encodes into its own tree; a FrameTap streams the same frames to the Worker.
        video=VideoConfig(video_dir=None),
        multistep=MultiStepConfig(
            n_action_steps=args.action_steps,
            max_episode_steps=args.max_episode_steps,
        ),
    )
    environment = gym.vector.SyncVectorEnv([partial(_create_env, config, videos is not None)])
    tap = environment.envs[0].env if videos is not None else None
    records: list[EvaluationRecord] = []
    queue = WorkQueue(args.queue_dir)
    started = time.perf_counter()
    try:
        for episode_index in range(episodes):
            native_observation, _ = environment.reset()
            episode_id = f"{task_name}-episode-{episode_index:04d}"
            episode_started = time.perf_counter()
            if tap is not None:
                # Every episode is encoded as it runs; its outcome then keeps or deletes the file.
                tap.recorder = StreamingEncoder(_video_temp(args, videos, task_name, episode_index))
            native_steps = 0
            success = False
            done = False
            with PolicyClient(args.policy_socket) as client:
                client.reset(
                    EpisodeContext(
                        episode_id=episode_id,
                        task_id=task_name,
                        metadata={"env_name": env_name, "episode_index": episode_index},
                    )
                )
                try:
                    while not done:
                        action_chunk = client.act(
                            build_observation(episode_id, native_steps, native_observation)
                        ).actions
                        native_observation, _, terminations, truncations, infos = environment.step(
                            native_action(action_chunk, args.action_steps)
                        )
                        native_steps += args.action_steps
                        success |= bool(np.asarray(infos["success"])[0, 0])
                        done = bool(terminations[0] or truncations[0])
                finally:
                    client.end_episode(episode_id)
            record_id = f"{task_name}-episode-{episode_index:04d}"
            metadata: dict[str, Any] = {
                "task_name": task_name,
                "env_name": env_name,
                "episode_index": episode_index,
            }
            if tap is not None and tap.recorder is not None:
                encoder, tap.recorder = tap.recorder, None
                encoder.finish()
                video = videos.keep(record_id, "", success, encoder.path)
                if video is not None:
                    metadata["video"] = video
            records.append(
                EvaluationRecord(
                    record_id=record_id,
                    success=success,
                    steps=native_steps,
                    elapsed_s=time.perf_counter() - episode_started,
                    metadata=metadata,
                )
            )
            queue.publish_partial(
                item,
                WorkResult(
                    item_id=item.item_id,
                    group_id=item.group_id,
                    worker_id=args.worker_id,
                    records=tuple(records),
                    metadata={"task_name": task_name, "env_name": env_name},
                ),
            )
    finally:
        if tap is not None and tap.recorder is not None:
            tap.recorder.finish()  # An episode that raised: stop its encoder and drop its file.
            tap.recorder = None
        if videos is not None:
            videos.discard(f".tmp-w{args.worker_id}-{os.getpid()}-{task_name}-")
        environment.close()
    return WorkResult(
        item_id=item.item_id,
        group_id=item.group_id,
        worker_id=args.worker_id,
        records=tuple(records),
        metadata={
            "task_name": task_name,
            "env_name": env_name,
            "elapsed_s": time.perf_counter() - started,
        },
    )


def main() -> None:
    args = parse_args()
    if args.action_steps < 1 or args.max_episode_steps < 1 or args.poll_interval <= 0:
        raise ValueError("RoboCasa worker numeric arguments must be positive")
    select_mujoco_egl_device()
    videos = create_videos(args)
    WorkerLoop(
        worker_id=args.worker_id,
        queue_dir=args.queue_dir,
        state_dir=args.worker_state_dir,
        poll_interval_s=args.poll_interval,
    ).run(lambda item: run_task(args, item, videos))


if __name__ == "__main__":
    main()
