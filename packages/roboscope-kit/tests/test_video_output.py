# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""``--videos`` and ``--max-videos``: options, file names, the asynchronous encoder and LIBERO Workers."""

from __future__ import annotations

import importlib
import importlib.util
import json
import multiprocessing
import os
import sys
import threading
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roboscope_kit import cli as kit_cli
from roboscope_kit import hosts
from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import cli as runtime_cli
from roboscope_kit.runtime.benchmark import video
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
from roboscope_kit.runtime.benchmark.orchestrator import aggregate_standard_results
from roboscope_kit.runtime.benchmark.queue import WorkQueue, item_filename
from roboscope_kit.runtime.benchmark.registry import benchmark_factory
from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.shard_merge import merge_shards
from roboscope_kit.runtime.benchmark.sharding import plan_shard, shard_build
from roboscope_kit.runtime.benchmarks.libero import camera as libero_camera

REPOSITORY = Path(__file__).resolve().parents[3]
LIBERO_FAMILY = ("libero", "libero_plus", "libero_pro")
SUITES = {"libero": "libero_spatial", "libero_plus": "libero_goal", "libero_pro": "libero_goal_swap"}


def _worker(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    if importlib.util.find_spec("imageio") is None:
        monkeypatch.setitem(sys.modules, "imageio", types.ModuleType("imageio"))
    return importlib.import_module("roboscope_kit.runtime.benchmarks.libero.worker")


def _manifest(benchmark: str, **defaults):
    manifest = load_benchmark_manifest(REPOSITORY / "benchmarks" / benchmark / "benchmark-manifest.json")
    return replace(manifest, defaults={**manifest.defaults, **defaults})


def _request(benchmark: str, tmp_path: Path, **options) -> BenchmarkRunRequest:
    return BenchmarkRunRequest(**{
        "benchmark": BenchmarkName(benchmark), "suite": SUITES[benchmark], "checkpoint_path": Path("/ckpt"),
        "output_dir": tmp_path / "out", "episodes": None, "quick_test": False, **options,
    })


def _context(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        worker_id=0, gpu_slot=0, gpu_device="0", replica_id=0, replica_port=1,
        replica_socket=tmp_path / "s.sock", queue_dir=tmp_path / "q", state_dir=tmp_path / "state",
        output_dir=tmp_path / "out", execution_contract=SimpleNamespace(
            action_representation="a", image_sizes={}, step_observation_updates=False,
            observation_stride=1, policy_name=None))


def _video_flags(command) -> dict[str, str]:
    command = list(command)
    return {
        flag: command[command.index(flag) + 1]
        for flag in ("--video-mode", "--video-dir", "--max-videos") if flag in command
    }


# ---------------------------------------------------------------------------------------------------------
# Options: refused before the Policy loads


def _runtime_argv(benchmark: str, *options: str) -> list[str]:
    return [
        "--benchmark", benchmark, "--suite", "x", "--output-dir", "o", "--checkpoint-source", "/ckpt",
        "--policy-config", "/policy.json", "--benchmark-manifest",
        str(REPOSITORY / "benchmarks" / benchmark / "benchmark-manifest.json"), *options,
    ]


@pytest.mark.parametrize("benchmark", ["robodojo", "metaworld", "toy"])
def test_videos_are_refused_for_benchmarks_without_video_modes(benchmark):
    refusal = runtime_cli.check_request(_runtime_argv(benchmark, "--videos", "failures"))
    assert refusal == (
        f"--videos is not supported for {benchmark} yet; supported: "
        "libero, libero_plus, libero_pro, libero_pro_2, robocasa, robocasa365, robotwin, vla_arena"
    )
    # "none" asks for nothing, so every benchmark accepts it.
    assert "--videos" not in (runtime_cli.check_request(_runtime_argv(benchmark, "--videos", "none")) or "")


@pytest.mark.parametrize("options, message", [
    (("--videos", "all", "--max-videos", "0"), "--max-videos must be a positive integer; got 0"),
    (("--videos", "all", "--max-videos", "-3"), "--max-videos must be a positive integer; got -3"),
    (("--max-videos", "3"), "--max-videos needs --videos all, failures or successes"),
    (("--videos", "none", "--max-videos", "3"), "--max-videos needs --videos all, failures or successes"),
])
def test_video_options_are_checked_before_the_policy_loads(monkeypatch, options, message):
    def no_policy(path):
        raise AssertionError("the Policy configuration was read before the video options were checked")

    monkeypatch.setattr(runtime_cli, "load_policy_runtime_config", no_policy)
    assert runtime_cli.check_request(_runtime_argv("libero", *options)) == message


def test_videos_are_refused_by_the_preflight_before_any_gpu_or_policy(monkeypatch):
    monkeypatch.setattr(runtime_cli, "detect_gpu_devices", lambda: pytest.fail("preflight went on"))
    monkeypatch.setattr(runtime_cli, "load_policy_runtime_config", lambda path: pytest.fail("policy loaded"))
    args = runtime_cli.parse_args(_runtime_argv("metaworld", "--videos", "all"))
    manifest = runtime_cli._load_manifest(args)
    with pytest.raises(ValueError, match="--videos is not supported for metaworld"):
        runtime_cli._preflight_evaluation(
            args, BenchmarkName.METAWORLD, manifest, benchmark_factory(BenchmarkName.METAWORLD))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("ROBOSCOPE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    work = tmp_path / "work"
    work.mkdir()
    (work / "p.py").write_text("")
    monkeypatch.chdir(work)
    return tmp_path


def _runtime_dir(root: Path, benchmark: str, suites: list[str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "benchmark-manifest.json").write_text(json.dumps({
        "schema_version": 3, "supported_benchmarks": [benchmark], "supported_suites": {benchmark: suites},
        "protocol_versions": {benchmark: f"{benchmark}-v1"},
        "runtime": {"python": sys.executable, "benchmark_root": str(root), "config_path": str(root)},
        "defaults": {}, "benchmark_protocols": {},
    }))
    return root


def test_roboscope_eval_forwards_the_video_options_to_the_runtime_and_hosts(home):
    runtime = _runtime_dir(home / "sim", "libero", ["libero_10"])
    args = kit_cli.build_parser().parse_args([
        "eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "c", "--runtime", str(runtime),
        "--videos", "failures", "--max-videos", "20",
    ])
    argv = kit_cli.plan_eval(args).argv
    assert argv[argv.index("--videos") + 1] == "failures"
    assert argv[argv.index("--max-videos") + 1] == "20"
    forwarded = hosts.forwarded_options(args)
    assert forwarded[forwarded.index("--videos") + 1] == "failures"
    assert forwarded[forwarded.index("--max-videos") + 1] == "20"

    plain = kit_cli.build_parser().parse_args([
        "eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "c", "--runtime", str(runtime),
    ])
    assert "--videos" not in kit_cli.plan_eval(plain).argv
    assert "--max-videos" not in kit_cli.plan_eval(plain).argv
    assert "--videos" not in hosts.forwarded_options(plain)


def test_roboscope_eval_refuses_videos_of_an_unsupported_benchmark(home):
    runtime = _runtime_dir(home / "sim", "metaworld", ["mt50"])
    args = kit_cli.build_parser().parse_args([
        "eval", "metaworld", "mt50", "--policy", "p.py", "--checkpoint", "c", "--runtime", str(runtime),
        "--videos", "all",
    ])
    with pytest.raises(kit_cli.UsageError, match="--videos is not supported for metaworld yet"):
        kit_cli.plan_evals(args)
    with pytest.raises(kit_cli._ParseError, match="argument --videos: invalid choice: 'some'"):
        kit_cli.build_parser().parse_args(["eval", "libero", "--policy", "p.py", "--videos", "some"])


# ---------------------------------------------------------------------------------------------------------
# Which runs record


@pytest.mark.parametrize("benchmark", LIBERO_FAMILY)
def test_videos_reach_the_worker_only_when_asked(benchmark, tmp_path):
    factory, manifest = benchmark_factory(BenchmarkName(benchmark)), _manifest(benchmark)
    context = _context(tmp_path)
    request = _request(benchmark, tmp_path)

    default = factory.create(request, manifest)
    assert default.config.video_mode == "none" and default.config.max_videos is None
    assert _video_flags(default.worker_process(context).command) == {}

    recorded = factory.create(replace(request, videos="failures", max_videos=3), manifest)
    assert _video_flags(recorded.worker_process(context).command) == {
        "--video-mode": "failures", "--video-dir": str(tmp_path / "out" / "videos"), "--max-videos": "3",
    }
    # The adapter's identity is the same with and without videos, so shards with videos still merge.
    assert recorded.metadata() == default.metadata()
    items = [item.to_dict() for item in default.work_items()]
    assert [item.to_dict() for item in recorded.work_items()] == items

    # A quick test records only when --videos is given.
    quick = replace(request, quick_test=True)
    assert factory.create(quick, manifest).config.video_mode == "none"
    assert factory.create(replace(quick, videos="successes"), manifest).config.video_mode == "successes"

    # The manifest's legacy save_videos: true means all, except in a quick test.
    legacy = _manifest(benchmark, save_videos=True)
    assert factory.create(request, legacy).config.video_mode == "all"
    assert factory.create(quick, legacy).config.video_mode == "none"
    assert factory.create(replace(request, videos="none"), legacy).config.video_mode == "none"

    # Autotune probes never record.
    for concurrency in (1, 8):
        probe = factory.create_probe(replace(request, videos="all", max_videos=2), legacy, concurrency)
        assert probe.config.video_mode == "none"
        assert _video_flags(probe.worker_process(context).command) == {}


def test_libero_pro_keeps_camera_gating_while_recording(tmp_path):
    factory = benchmark_factory(BenchmarkName.LIBERO_PRO)
    manifest = _manifest("libero_pro", chunk_camera_rendering=True)
    adapter = factory.create(_request("libero_pro", tmp_path, videos="all"), manifest)
    command = adapter.worker_process(_context(tmp_path)).command
    assert "--chunk-camera-rendering" in command and _video_flags(command)["--video-mode"] == "all"
    assert adapter.metadata()["chunk_camera_rendering"] is True


@pytest.mark.parametrize("mode, keeps", [
    ("none", (False, False)), ("all", (True, True)),
    ("failures", (False, True)), ("successes", (True, False)),
])
def test_modes_select_episodes_by_outcome(mode, keeps):
    assert (video.wants_video(mode, True), video.wants_video(mode, False)) == keeps


# ---------------------------------------------------------------------------------------------------------
# File names


def test_a_safe_record_id_names_its_video_verbatim():
    task = "Pick up the black bowl; put it on the plate!"
    name = video.video_filename("task-0003-episode-0007", task, False)
    assert name == "task-0003-episode-0007--pick-up-the-black-bowl-put-it-on-the-plate--failure.mp4"
    assert video.video_filename("task-0003-episode-0007", "", True) == "task-0003-episode-0007--success.mp4"


@pytest.mark.parametrize("record_id", [
    "Task-0001", "task 0001/ep:1", "../../etc/passwd", "ünïcode-ep", "a" * 300, "-.-",
])
def test_a_lossy_or_long_record_id_gets_a_deterministic_hash(record_id):
    import hashlib

    name = video.video_filename(record_id, "a task " * 80, True)
    digest = hashlib.sha256(record_id.encode()).hexdigest()[:8]
    assert f"--{digest}--" in name or name.startswith(f"{digest}--")
    assert len(name.encode()) <= video.MAX_FILENAME_BYTES
    assert "/" not in name and not name.startswith(".") and name.endswith("--success.mp4")
    assert name == video.video_filename(record_id, "a task " * 80, True)


def test_ids_that_differ_in_case_or_unsafe_characters_never_share_a_file():
    ids = ["Task-1", "task-1", "TASK-1", "task 1", "task:1", "task/1", "task-1 "]
    names = [video.video_filename(record_id, "same task", False) for record_id in ids]
    assert len({name.lower() for name in names}) == len(ids)


def test_a_long_task_is_cut_so_the_name_fits():
    name = video.video_filename("task-0000-episode-0000", "word " * 100, False)
    assert len(name.encode()) <= video.MAX_FILENAME_BYTES
    assert len(name.encode()) > video.MAX_FILENAME_BYTES - 5  # the task slug takes the room that is left
    assert name.startswith("task-0000-episode-0000--word-word-") and name.endswith("--failure.mp4")


# ---------------------------------------------------------------------------------------------------------
# The asynchronous writer


class RecordingEncoder:
    """Writes the frames it gets, after a transform, so tests can read what a video holds."""

    def __init__(self, gate: threading.Event | None = None, fail_on: str | None = None) -> None:
        self.gate = gate
        self.fail_on = fail_on
        self.calls: list[tuple[Path, int]] = []
        self.started = threading.Event()

    def __call__(self, path, frames, fps, transform):
        self.started.set()
        assert path.name.startswith(".tmp-w") and path.suffix == ".mp4"
        path.write_bytes(b"partial")
        if self.gate is not None:
            self.gate.wait(10)
        if self.fail_on is not None and self.fail_on in str(len(self.calls)):
            raise OSError("ffmpeg exited with status 1")
        data = [transform(frame) if transform else frame for frame in frames]
        path.write_bytes(np.stack(data).tobytes())
        self.calls.append((path, len(frames)))


def _frames(count: int = 3) -> list[np.ndarray]:
    return [np.full((2, 2, 3), index, dtype=np.uint8) for index in range(count)]


def test_videos_off_starts_no_thread(tmp_path, monkeypatch):
    worker = _worker(monkeypatch)
    args = SimpleNamespace(video_mode="none", video_dir=None, max_videos=None, worker_id=0)
    before = threading.active_count()
    assert worker.create_video_writer(args) is None
    assert threading.active_count() == before

    writer = video.AsyncVideoWriter(
        tmp_path / "videos", mode="failures", worker_id=0, encoder=RecordingEncoder())
    assert writer.submit("r", "t", True, _frames()) is None  # a success in failures mode
    assert writer._thread is None and not (tmp_path / "videos").exists()
    writer.close()


def test_the_writer_renames_complete_videos_into_place(tmp_path):
    gate = threading.Event()
    encoder = RecordingEncoder(gate)
    writer = video.AsyncVideoWriter(
        tmp_path / "videos", mode="all", worker_id=7, encoder=encoder, transform=lambda f: f[::-1, ::-1])
    path = writer.submit("task-0000-episode-0000", "Open the drawer", False, _frames())
    assert path == "videos/task-0000-episode-0000--open-the-drawer--failure.mp4"
    assert encoder.started.wait(10)
    # While encoding, only the Worker's private temporary file exists.
    names = os.listdir(tmp_path / "videos")
    assert names == [f".tmp-w7-{os.getpid()}-1.mp4"] and not (tmp_path / path).exists()
    gate.set()
    writer.close()
    assert os.listdir(tmp_path / "videos") == [Path(path).name]
    assert writer.written == 1


def test_a_failed_encode_leaves_nothing_and_is_raised(tmp_path):
    encoder = RecordingEncoder(fail_on="0")
    writer = video.AsyncVideoWriter(tmp_path / "videos", mode="all", worker_id=0, encoder=encoder)
    writer.submit("task-0000-episode-0000", "t", True, _frames())
    with pytest.raises(RuntimeError, match="video encoding failed: ffmpeg exited with status 1"):
        writer.close()
    assert os.listdir(tmp_path / "videos") == []

    # An earlier failure is also raised by the next submit, so a Worker stops instead of carrying on.
    writer = video.AsyncVideoWriter(
        tmp_path / "v2", mode="all", worker_id=0, encoder=RecordingEncoder(fail_on="0"))
    writer.submit("a", "t", True, _frames())
    for _ in range(200):
        if writer._error is not None:
            break
        threading.Event().wait(0.01)
    with pytest.raises(RuntimeError, match="video encoding failed"):
        writer.submit("b", "t", True, _frames())
    with pytest.raises(RuntimeError):
        writer.close()
    assert os.listdir(tmp_path / "v2") == []


def test_the_queue_is_bounded_so_a_fast_worker_waits(tmp_path):
    gate = threading.Event()
    encoder = RecordingEncoder(gate)
    writer = video.AsyncVideoWriter(
        tmp_path / "videos", mode="all", worker_id=0, encoder=encoder, queue_size=1)
    writer.submit("e0", "t", True, _frames())  # taken by the encoder, which then waits on the gate
    assert encoder.started.wait(10)
    writer.submit("e1", "t", True, _frames())  # fills the one queue slot
    third = threading.Thread(target=writer.submit, args=("e2", "t", True, _frames()))
    third.start()
    third.join(0.3)
    assert third.is_alive(), "a third episode must wait for the encoder"
    gate.set()
    third.join(10)
    writer.close()
    assert sorted(os.listdir(tmp_path / "videos")) == [f"e{i}--t--success.mp4" for i in range(3)]


def test_max_videos_holds_within_one_worker_and_stops_recording(tmp_path):
    writer = video.AsyncVideoWriter(
        tmp_path / "videos", mode="all", worker_id=0, max_videos=2, encoder=RecordingEncoder())
    paths = [writer.submit(f"e{i}", "t", bool(i % 2), _frames()) for i in range(5)]
    writer.close()
    assert [path is not None for path in paths] == [True, True, False, False, False]
    assert not writer.records  # the Worker stops keeping frames once the quota is used up
    assert len([name for name in os.listdir(tmp_path / "videos") if name.endswith(".mp4")]) == 2


def _reserve_many(directory: str, limit: int, attempts: int, results) -> None:
    quota = video.VideoQuota(Path(directory), limit)
    results.put(sum(quota.reserve() for _ in range(attempts)))


def test_max_videos_holds_across_concurrent_worker_processes(tmp_path):
    context = multiprocessing.get_context("fork")
    results = context.Queue()
    processes = [
        context.Process(target=_reserve_many, args=(str(tmp_path / "videos"), 7, 5, results))
        for _ in range(6)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(30)
    assert sum(results.get(timeout=5) for _ in processes) == 7
    assert (tmp_path / "videos" / video.QUOTA_FILE).read_text() == "7"


def test_max_videos_holds_across_writers_sharing_the_videos_directory(tmp_path):
    writers = [
        video.AsyncVideoWriter(tmp_path / "videos", mode="failures", worker_id=index, max_videos=3,
                               encoder=RecordingEncoder())
        for index in range(3)
    ]
    kept = [writer.submit(f"w{index}-e{e}", "t", False, _frames()) for e in range(4)
            for index, writer in enumerate(writers)]
    # Successes in failures mode never take the lock or a slot.
    assert all(writer.submit("ok", "t", True, _frames()) is None for writer in writers)
    for writer in writers:
        writer.close()
    assert sum(path is not None for path in kept) == 3
    assert len([name for name in os.listdir(tmp_path / "videos") if name.endswith(".mp4")]) == 3


# ---------------------------------------------------------------------------------------------------------
# The LIBERO Worker


def _observable(start: int) -> SimpleNamespace:
    count = start

    def sensor(_cache):
        nonlocal count
        count += 1
        return np.full((4, 4, 3), count % 256, dtype=np.uint8)

    return SimpleNamespace(_active=True, _sensor=sensor, _corruptor=None, _filter=None, _delay=0,
                           modality="image")


class FakeEnv:
    """Renders a fresh camera array on every sample, as robosuite does; ends after ``length`` steps."""

    def __init__(self, length: int = 1000, success: bool = False) -> None:
        self.length, self.success, self.count = length, success, 0
        self.env = SimpleNamespace(robots=[SimpleNamespace(controller=SimpleNamespace(use_delta=True))],
                                   done=False, _observables={
                                       "agentview_image": _observable(0),
                                       "robot0_eye_in_hand_image": _observable(100)})
        self.renders: list[np.ndarray] = []

    def _obs(self):
        obs = {name: item._sensor({}) for name, item in self.env._observables.items()}
        if not self.renders or obs["agentview_image"] is not self.renders[-1]:
            self.renders.append(obs["agentview_image"])
        return obs

    def reset(self):
        self.count = 0

    def set_init_state(self, _state):
        return self._obs()

    def step(self, _action):
        self.count += 1
        done = self.success and self.count >= self.length
        return self._obs(), 0.0, done, {}


class FakePolicy:
    def __init__(self, chunk: int = 1) -> None:
        self.chunk, self.actions, self.inference_wait_s, self.encoding = chunk, np.empty((0, 7)), 0.0, None

    def reset(self, _context):
        self.actions = np.empty((0, 7))

    def step(self, _observation, _task, _step):
        if not self.actions.size:
            self.actions = np.zeros((self.chunk, 7), dtype=np.float32)
        action, self.actions = self.actions[0], self.actions[1:]
        return action

    def end_episode(self):
        self.actions = np.empty((0, 7))


def test_the_hot_loop_keeps_rendered_frames_by_reference(monkeypatch):
    worker = _worker(monkeypatch)
    env = FakeEnv()
    runtime = worker.TaskRuntime(0, "t", np.zeros((1, 1)), env)
    flips = []
    monkeypatch.setattr(worker, "upright", lambda frame: flips.append(frame) or frame[::-1, ::-1])
    _success, _steps, _elapsed, frames = worker.run_episode(
        runtime, FakePolicy(), 0, max_steps=5, settle_steps=2, save_frames=True)
    # One frame per action step, each the very array the simulator rendered: no copy, no flip.
    assert len(frames) == 5
    assert all(frame is rendered for frame, rendered in zip(frames, env.renders[2:7], strict=True))
    assert flips == []


def test_a_reused_render_buffer_is_copied():
    buffer = np.zeros((2, 2, 3), dtype=np.uint8)
    recorder = video.FrameRecorder()
    for value in range(3):
        buffer[:] = value
        recorder.append(buffer[::-1])  # a new view of the same memory every step
    assert [int(frame[0, 0, 0]) for frame in recorder.frames] == [2, 1, 2]
    assert not np.may_share_memory(recorder.frames[1], buffer)
    # The very same array again (a skipped camera sample) is kept once.
    same = video.FrameRecorder()
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    same.append(frame)
    same.append(frame)
    assert len(same.frames) == 1


def test_camera_gating_stays_on_while_recording(monkeypatch):
    worker = _worker(monkeypatch)
    monkeypatch.setattr(libero_camera, "_verify_robosuite_version", lambda: None)
    env = FakeEnv()
    runtime = worker.TaskRuntime(0, "t", np.zeros((1, 1)), env)
    counters = {"camera_renders": 0, "camera_renders_skipped": 0}
    _success, steps, _elapsed, frames = worker.run_episode(
        runtime, FakePolicy(chunk=4), 0, max_steps=8, settle_steps=2, save_frames=True,
        chunk_camera_rendering=True, camera_counters=counters)
    assert steps == 8
    # Recording adds no renders: the counts are those of the gated run without videos.
    assert counters == {"camera_renders": 6, "camera_renders_skipped": 14}
    # The video holds the two frames rendered for the two policy requests, by reference.
    assert len(frames) == 2
    assert all(any(frame is rendered for rendered in env.renders) for frame in frames)


def _args(worker, tmp_path, **options):
    return SimpleNamespace(**{
        "worker_id": 0, "suite": "libero_spatial", "max_steps": 3, "settle_steps": 0,
        "action_representation": worker.LIBERO_DELTA_ACTION, "chunk_camera_rendering": False,
        "video_mode": "none", "video_dir": tmp_path / "out" / "videos", "max_videos": None, **options,
    })


def _run(worker, args, outcomes, encoder=None):
    item = WorkItem(0, "task-0000-episodes-0000-0004", "task-0000", {
        "task_id": 0, "start_episode": 0, "num_trials": len(outcomes)}, len(outcomes))
    envs = iter([FakeEnv(length=2, success=outcome) for outcome in outcomes])
    runtime = worker.TaskRuntime(0, "Put the bowl on the plate", np.zeros((len(outcomes), 1)), None)
    writer = worker.create_video_writer(args)
    if writer is not None and encoder is not None:
        writer._encoder = encoder

    original = worker.run_episode

    def run_episode(runtime, *a, **k):
        runtime.env = next(envs)
        return original(runtime, *a, **k)

    worker.run_episode = run_episode
    try:
        result = worker.run_chunk(args, item, runtime, FakePolicy(), writer)
    finally:
        worker.run_episode = original
        if writer is not None:
            writer.close()
    return result


def test_records_name_the_videos_they_kept(monkeypatch, tmp_path):
    worker = _worker(monkeypatch)
    flips: list[int] = []
    monkeypatch.setattr(worker, "upright", lambda frame: flips.append(1) or frame[::-1, ::-1])
    encoder = RecordingEncoder()
    args = _args(worker, tmp_path, video_mode="failures")
    result = _run(worker, args, [True, False, True, False], encoder)
    videos = [record.metadata.get("video") for record in result.records]
    assert videos == [
        None, "videos/task-0000-episode-0001--put-the-bowl-on-the-plate--failure.mp4",
        None, "videos/task-0000-episode-0003--put-the-bowl-on-the-plate--failure.mp4",
    ]
    for path in filter(None, videos):
        assert (tmp_path / "out" / path).is_file()
    # Only the two failures were flipped (3 frames each); the successes were dropped unencoded.
    assert len(flips) == 6 and len(encoder.calls) == 2
    # A record without a video has exactly the keys it always had.
    assert result.records[0].metadata == {"task_id": 0, "episode_index": 0}
    # The records round-trip through the queue's JSON with their video paths.
    again = WorkResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert [record.metadata.get("video") for record in again.records] == videos


def test_default_records_and_result_metadata_are_unchanged(monkeypatch, tmp_path):
    worker = _worker(monkeypatch)
    result = _run(worker, _args(worker, tmp_path), [True, False])
    assert [record.metadata for record in result.records] == [
        {"task_id": 0, "episode_index": 0}, {"task_id": 0, "episode_index": 1}]
    assert result.metadata["chunk_camera_rendering"] is False
    assert not (tmp_path / "out" / "videos").exists()


def test_worker_arguments_keep_the_legacy_video_dir(monkeypatch, tmp_path):
    worker = _worker(monkeypatch)
    base = ["w", "--worker-id", "0", "--policy-socket", "s", "--suite", "libero_10", "--queue-dir", "q",
            "--worker-state-dir", "d"]

    def parse(*extra):
        monkeypatch.setattr(sys, "argv", [*base, *extra])
        return worker.parse_args()

    assert parse().video_mode == "none"
    assert parse("--video-dir", str(tmp_path / "video")).video_mode == "all"
    args = parse("--video-mode", "successes", "--video-dir", str(tmp_path), "--max-videos", "4")
    assert (args.video_mode, args.max_videos) == ("successes", 4)
    for extra in (("--video-mode", "all"), ("--video-mode", "all", "--video-dir", "v", "--max-videos", "0")):
        with pytest.raises(SystemExit):
            parse(*extra)


# ---------------------------------------------------------------------------------------------------------
# Merging shards that recorded videos


def _write_libero_shards(tmp_path: Path, video_of) -> tuple[Path, list[Path]]:
    manifest_path = REPOSITORY / "benchmarks" / "libero" / "benchmark-manifest.json"
    manifest = load_benchmark_manifest(manifest_path)
    adapter = benchmark_factory(BenchmarkName.LIBERO).create(_request("libero", tmp_path), manifest)
    full_items = list(adapter.work_items())
    build = shard_build(manifest)
    shard_dirs = []
    for index in range(2):
        items, meta = plan_shard(full_items, index, 2, 250, build=build)
        shard_dir = tmp_path / f"shard-{index}"
        completed = WorkQueue(shard_dir / "queue").completed_dir
        completed.mkdir(parents=True)
        results = []
        for item in items:
            task, episode = item.payload["task_id"], item.payload["start_episode"]
            record_id = f"task-{task:04d}-episode-{episode:04d}"
            metadata = {"task_id": task, "episode_index": episode}
            path = video_of(record_id, episode % 3 == 0)
            if path is not None:
                metadata["video"] = path
            record = EvaluationRecord(record_id, episode % 3 != 0, 10, 0.1, metadata)
            result = WorkResult(item.item_id, item.group_id, 0, (record,), {
                "task_id": task, "task_description": f"task {task}", "inference_wait_s": 0.0})
            (completed / item_filename(item)).write_text(json.dumps(result.to_dict()))
            results.append(result)
        total = sum(item.expected_results for item in items)
        identity = {"sdk_version": 1, "benchmark": adapter.metadata(), "shard": meta}
        (shard_dir / "manifest.json").write_text(json.dumps(
            {**identity, "items": [item.to_dict() for item in items], "total_records": total}))
        (shard_dir / "result.json").write_text(json.dumps(
            {**identity, "result": aggregate_standard_results(results, total), "official_result": {}}))
        shard_dirs.append(shard_dir)
    return manifest_path, shard_dirs


def test_merge_accepts_shards_whose_records_name_videos(tmp_path):
    def failures(record_id, failed):
        return f"videos/{video.video_filename(record_id, 'task', False)}" if failed else None

    manifest_path, shard_dirs = _write_libero_shards(tmp_path, failures)
    merged = merge_shards(benchmark=BenchmarkName.LIBERO, suite="libero_spatial", episodes=None,
                          manifest_path=manifest_path, shard_dirs=shard_dirs)
    assert merged["validation"]["unique_record_ids"] is True
    assert merged["result"]["episodes"] == 500
    completed = WorkQueue(shard_dirs[0] / "queue").completed_results()
    assert any(record.metadata.get("video") for result in completed for record in result.records)


@pytest.mark.parametrize("bad, message", [
    (lambda record_id: "videos/same.mp4", "name the same video"),
    (lambda record_id: "videos/A.mp4" if record_id.endswith("0") else "videos/a.mp4", "name the same video"),
    (lambda record_id: "../outside.mp4", "is not under videos/"),
    (lambda record_id: "videos/../x.mp4", "is not under videos/"),
])
def test_merge_refuses_video_paths_that_collide_or_escape(tmp_path, bad, message):
    manifest_path, shard_dirs = _write_libero_shards(
        tmp_path, lambda record_id, failed: bad(record_id) if record_id.startswith("task-0000-") else None)
    with pytest.raises(ValueError, match=message):
        merge_shards(benchmark=BenchmarkName.LIBERO, suite="libero_spatial", episodes=None,
                     manifest_path=manifest_path, shard_dirs=shard_dirs)
