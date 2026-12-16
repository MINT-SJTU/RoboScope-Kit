# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Episode video output shared by benchmark Workers.

``--videos none|all|failures|successes`` picks which episodes keep a video and ``--max-videos N``
caps how many a run keeps across all of its Workers. Videos go flat into ``<output-dir>/videos/``
as ``<record_id>--<task_slug>--<success|failure>.mp4``.

Recording stays off the simulation loop: a Worker keeps references to the frames the simulator
already rendered, and only an episode whose outcome the mode selects is handed to one background
thread, which orients, encodes (ffmpeg with one thread) and atomically renames the file. An
episode the mode drops costs no copy, flip, encode or disk write. With videos off nothing starts.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import queue
import re
import shutil
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from roboscope_kit.benchmark_specs import BenchmarkName

VIDEO_MODES = ("none", "all", "failures", "successes")
VIDEOS_DIR = "videos"
# Benchmarks whose Workers record with this module; --videos is refused for the others.
VIDEO_BENCHMARKS = frozenset({
    BenchmarkName.LIBERO, BenchmarkName.LIBERO_PLUS, BenchmarkName.LIBERO_PRO, BenchmarkName.LIBERO_PRO_2,
    BenchmarkName.VLA_ARENA,
    BenchmarkName.ROBOTWIN, BenchmarkName.ROBOCASA, BenchmarkName.ROBOCASA365,
})
VIDEO_FPS = 10
# Longest video file name, in bytes; leaves room under the common 255-byte file name limit.
MAX_FILENAME_BYTES = 180
# Longest record id kept verbatim in a file name; a longer one is cut and gets a hash.
MAX_RECORD_BYTES = 96
# Encoded episodes waiting for the encoder; a Worker blocks rather than hold more frames in memory.
DEFAULT_QUEUE_SIZE = 2
QUOTA_FILE = ".quota"

_UNSAFE = re.compile(r"[^a-z0-9._-]+")


def validate_video_options(mode: str, max_videos: int | None) -> None:
    if mode not in VIDEO_MODES:
        raise ValueError(f"video mode must be one of {', '.join(VIDEO_MODES)}; got {mode!r}")
    if max_videos is not None and (type(max_videos) is not int or max_videos < 1):
        raise ValueError(f"--max-videos must be a positive integer; got {max_videos!r}")


def check_video_request(benchmark: BenchmarkName, videos: str | None, max_videos: int | None) -> None:
    """Refuse video options the benchmark or each other cannot honor, before anything starts."""

    if videos is not None:
        validate_video_options(videos, max_videos)
    elif max_videos is not None:
        validate_video_options("all", max_videos)
    if max_videos is not None and videos in (None, "none"):
        raise ValueError("--max-videos needs --videos all, failures or successes")
    if videos not in (None, "none") and benchmark not in VIDEO_BENCHMARKS:
        supported = ", ".join(sorted(item.value for item in VIDEO_BENCHMARKS))
        raise ValueError(f"--videos is not supported for {benchmark.value} yet; supported: {supported}")
    recording = videos not in (None, "none")
    if recording and benchmark is BenchmarkName.ROBOTWIN and shutil.which("ffmpeg") is None:
        # RoboTwin's evaluator pipes its frames into the ffmpeg executable itself.
        raise ValueError(
            "RoboTwin --videos needs the ffmpeg executable on PATH (for example `apt-get install ffmpeg`)"
        )


def resolve_video_mode(videos: str | None, quick_test: bool, manifest_defaults: dict[str, Any]) -> str:
    """The run's video mode: an explicit ``--videos`` wins; a quick test records none; otherwise the
    manifest's legacy ``save_videos: true`` means ``all``."""

    if videos is not None:
        return videos
    if quick_test:
        return "none"
    return "all" if bool(manifest_defaults.get("save_videos", False)) else "none"


def wants_video(mode: str, success: bool) -> bool:
    return mode == "all" or (mode == "failures" and not success) or (mode == "successes" and success)


def _slug(text: str) -> str:
    return _UNSAFE.sub("-", text.lower()).strip("-.")


def video_filename(record_id: str, task: str, success: bool) -> str:
    """``<record_id>--<task_slug>--<success|failure>.mp4``, at most :data:`MAX_FILENAME_BYTES` bytes.

    The record id makes the name unique. It is kept verbatim when it is already lower-case and
    file-name safe; when sanitizing changes it, or it is cut to length, ``--<sha256(record_id)[:8]>``
    follows it so that ids that differ only in case or unsafe characters never share a file, also on
    case-insensitive file systems. The task slug only describes the video and is cut to fit.
    """

    if not record_id:
        raise ValueError("record_id cannot be empty")
    record = _slug(record_id)
    exact = record == record_id
    if len(record) > MAX_RECORD_BYTES:
        record, exact = record[:MAX_RECORD_BYTES].rstrip("-."), False
    if not exact:
        record = f"{record}--{hashlib.sha256(record_id.encode()).hexdigest()[:8]}".lstrip("-")
    outcome = "success" if success else "failure"
    tail = f"--{outcome}.mp4"
    room = MAX_FILENAME_BYTES - len(record) - len(tail) - 2
    task_slug = _slug(task)[:max(room, 0)].rstrip("-.")
    return f"{record}--{task_slug}{tail}" if task_slug else f"{record}{tail}"


class VideoQuota:
    """A count of reserved videos shared by every Worker of a run through a ``flock``-ed file.

    A reservation is taken before a video is queued, so the run never keeps more than ``limit``
    videos. A Worker only takes the lock for an episode it is going to keep.
    """

    def __init__(self, directory: Path, limit: int) -> None:
        self.path = directory / QUOTA_FILE
        self.limit = limit
        self.exhausted = False

    def reserve(self) -> bool:
        if self.exhausted:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            raw = os.pread(descriptor, 64, 0).strip()
            used = int(raw) if raw else 0
            if used >= self.limit:
                self.exhausted = True
                return False
            data = str(used + 1).encode()
            os.pwrite(descriptor, data, 0)
            os.ftruncate(descriptor, len(data))
            self.exhausted = used + 1 >= self.limit
            return True
        finally:
            os.close(descriptor)  # Closing releases the lock.


class FrameRecorder:
    """Frames of one episode, kept by reference: the hot loop neither copies nor flips them.

    A simulator that renders into a fresh array per frame needs nothing more. One that hands back the
    same buffer again would overwrite the kept frames, so the first time a frame shares memory with
    the previous one, it and every later frame are copied. A repeat of the very same array (a camera
    sample that was skipped) is not kept twice.
    """

    __slots__ = ("_copy", "frames")

    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []
        self._copy = False

    def append(self, frame: np.ndarray) -> None:
        frames = self.frames
        if frames:
            last = frames[-1]
            if frame is last:
                return
            if self._copy or np.may_share_memory(frame, last):
                self._copy = True
                frame = frame.copy()
        frames.append(frame)


Encoder = Callable[[Path, Sequence[np.ndarray], int, Callable[[np.ndarray], np.ndarray] | None], None]


def encode_mp4(
    path: Path,
    frames: Sequence[np.ndarray],
    fps: int,
    transform: Callable[[np.ndarray], np.ndarray] | None,
) -> None:
    """Encode ``frames`` with imageio's ffmpeg writer, one frame at a time, on one ffmpeg thread."""

    import imageio  # Installed by the simulator environments that record video.

    with imageio.get_writer(str(path), format="FFMPEG", fps=fps, ffmpeg_params=["-threads", "1"]) as writer:
        for frame in frames:
            writer.append_data(np.ascontiguousarray(transform(frame) if transform else frame, dtype=np.uint8))


@dataclass(frozen=True)
class _Job:
    final: Path
    temporary: Path
    frames: Sequence[np.ndarray]


_STOP = object()


class AsyncVideoWriter:
    """Encode the selected episodes of one Worker on a background thread.

    ``submit`` decides from the outcome whether an episode keeps its video, reserves it under
    ``max_videos`` and queues it; the queue is bounded, so a Worker that outruns the encoder waits
    instead of holding every episode's frames. Each video is written to a Worker-private temporary
    file in the videos directory and renamed into place when complete, so a reader never sees a
    partial video and a failed encode leaves nothing behind. ``close`` waits for the queue and raises
    the first encoding error; an earlier error is also raised by the next ``submit``.
    """

    def __init__(
        self,
        directory: Path,
        *,
        mode: str,
        worker_id: int,
        max_videos: int | None = None,
        root: Path | None = None,
        fps: int = VIDEO_FPS,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        encoder: Encoder = encode_mp4,
    ) -> None:
        validate_video_options(mode, max_videos)
        if queue_size < 1:
            raise ValueError("video queue_size must be positive")
        self.directory = directory
        self.root = root if root is not None else directory.parent
        self.mode = mode
        self.worker_id = worker_id
        self.fps = fps
        self.transform = transform
        self.quota = VideoQuota(directory, max_videos) if max_videos is not None else None
        self._queue_size = queue_size
        self._encoder = encoder
        self._queue: queue.Queue[Any] | None = None
        self._thread: threading.Thread | None = None
        self._sequence = 0
        self._error: BaseException | None = None
        self.written = 0

    @property
    def records(self) -> bool:
        """Whether episodes still need their frames kept: false once the run's quota is used up."""

        return self.mode != "none" and not (self.quota is not None and self.quota.exhausted)

    def wants(self, success: bool) -> bool:
        return wants_video(self.mode, success)

    def submit(self, record_id: str, task: str, success: bool, frames: Sequence[np.ndarray]) -> str | None:
        """Queue the episode's video if the mode and quota keep it; its path relative to ``root``."""

        self._raise_error()
        if not frames or not self.wants(success):
            return None
        if self.quota is not None and not self.quota.reserve():
            return None
        name = video_filename(record_id, task, success)
        self._sequence += 1
        temporary = self.directory / f".tmp-w{self.worker_id}-{os.getpid()}-{self._sequence}.mp4"
        self._start()
        assert self._queue is not None
        self._queue.put(_Job(self.directory / name, temporary, frames))
        return (self.directory / name).relative_to(self.root).as_posix()

    def close(self) -> None:
        if self._thread is not None:
            assert self._queue is not None
            self._queue.put(_STOP)
            self._thread.join()
            self._thread = None
        self._raise_error()

    def __enter__(self) -> AsyncVideoWriter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _start(self) -> None:
        if self._thread is not None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        self._queue = queue.Queue(maxsize=self._queue_size)
        self._thread = threading.Thread(
            target=self._run, name=f"video-encoder-w{self.worker_id}", daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        assert self._queue is not None
        while True:
            job = self._queue.get()
            if job is _STOP:
                return
            if self._error is not None:
                continue  # Drain without encoding; the error is raised to the Worker.
            try:
                self._encoder(job.temporary, job.frames, self.fps, self.transform)
                os.replace(job.temporary, job.final)
                self.written += 1
            except BaseException as exc:  # noqa: BLE001 - handed to the Worker thread.
                self._error = exc
                job.temporary.unlink(missing_ok=True)

    def _raise_error(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"video encoding failed: {self._error}") from self._error


class EncodedVideos:
    """Keep or drop the videos a simulator encodes itself, one Worker-private temporary file per episode.

    RoboTwin's evaluator streams every episode into ffmpeg as it runs, and writes ``<file>.ok`` once ffmpeg
    exited cleanly. Once the episode's outcome is known, :meth:`keep` renames a finished file into place when
    the mode and ``max_videos`` keep it and deletes it otherwise; a file without its ``.ok`` (ffmpeg failed or
    was cut off) is deleted with a warning, so ``videos/`` only holds complete, selected videos.
    """

    def __init__(
        self, directory: Path, *, mode: str, max_videos: int | None = None, root: Path | None = None,
    ) -> None:
        validate_video_options(mode, max_videos)
        self.directory = directory
        # The simulator's encoder opens its temporary file here and does not create the directory.
        directory.mkdir(parents=True, exist_ok=True)
        self.root = root if root is not None else directory.parent
        self.mode = mode
        self.quota = VideoQuota(directory, max_videos) if max_videos is not None else None

    def keep(self, record_id: str, task: str, success: bool, temporary: Path) -> str | None:
        """Move the finished ``temporary`` video into place if the mode keeps it; its path under ``root``."""

        finished = temporary.with_name(temporary.name + ".ok")
        try:
            if not temporary.exists() or not finished.exists():
                print(f"video of {record_id} is missing or incomplete (its encoder failed); not kept",
                      file=sys.stderr)
                return None
            if not wants_video(self.mode, success):
                return None
            if self.quota is not None and not self.quota.reserve():
                return None
            final = self.directory / video_filename(record_id, task, success)
            os.replace(temporary, final)
            return final.relative_to(self.root).as_posix()
        finally:
            temporary.unlink(missing_ok=True)
            finished.unlink(missing_ok=True)

    def discard(self, prefix: str) -> None:
        """Delete the temporary videos (and ``.ok`` files) starting with ``prefix`` that no record claimed."""

        for leftover in self.directory.glob(f"{prefix}*"):
            leftover.unlink(missing_ok=True)


__all__ = [
    "MAX_FILENAME_BYTES",
    "VIDEOS_DIR",
    "VIDEO_BENCHMARKS",
    "VIDEO_MODES",
    "AsyncVideoWriter",
    "EncodedVideos",
    "FrameRecorder",
    "VideoQuota",
    "check_video_request",
    "encode_mp4",
    "resolve_video_mode",
    "validate_video_options",
    "video_filename",
    "wants_video",
]
