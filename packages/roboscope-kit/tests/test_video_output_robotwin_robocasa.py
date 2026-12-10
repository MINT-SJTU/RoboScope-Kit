# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""``--videos`` and ``--max-videos`` for RoboTwin, RoboCasa GR-1 Tabletop and RoboCasa365."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from roboscope_kit import ActionChunk
from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import cli as runtime_cli
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
from roboscope_kit.runtime.benchmark.registry import benchmark_factory
from roboscope_kit.runtime.benchmark.schema import WorkItem
from roboscope_kit.runtime.benchmark.video import EncodedVideos

REPOSITORY = Path(__file__).resolve().parents[3]
SUITES = {"robotwin": "demo_clean", "robocasa": "tabletop", "robocasa365": "target50"}


def _manifest(benchmark: str, **defaults):
    manifest = load_benchmark_manifest(REPOSITORY / "benchmarks" / benchmark / "benchmark-manifest.json")
    return replace(manifest, defaults={**manifest.defaults, **defaults})


def _request(benchmark: str, tmp_path: Path, **options) -> BenchmarkRunRequest:
    return BenchmarkRunRequest(**{
        "benchmark": BenchmarkName(benchmark), "suite": SUITES[benchmark], "checkpoint_path": Path("/ckpt"),
        "output_dir": tmp_path / "out", "episodes": None, "quick_test": True, **options,
    })


def _context(tmp_path: Path, action_representation: str = "a") -> SimpleNamespace:
    return SimpleNamespace(
        worker_id=0, gpu_slot=0, gpu_device="0", replica_id=0, replica_port=1,
        replica_socket=tmp_path / "s.sock", queue_dir=tmp_path / "q", state_dir=tmp_path / "state",
        output_dir=tmp_path / "out", execution_contract=SimpleNamespace(
            action_representation=action_representation, image_sizes={}, step_observation_updates=False,
            observation_stride=1, policy_name=None))


def _flags(command) -> dict[str, str | None]:
    command = list(command)
    flags: dict[str, str | None] = {
        flag: command[command.index(flag) + 1]
        for flag in ("--video-mode", "--video-dir", "--max-videos") if flag in command
    }
    if "--disable-video" in command:
        flags["--disable-video"] = None
    return flags


def _runtime_argv(benchmark: str, *options: str) -> list[str]:
    return [
        "--benchmark", benchmark, "--suite", SUITES[benchmark], "--output-dir", "o",
        "--checkpoint-source", "/ckpt", "--policy-config", "/policy.json", "--benchmark-manifest",
        str(REPOSITORY / "benchmarks" / benchmark / "benchmark-manifest.json"), *options,
    ]


# ---------------------------------------------------------------------------------------------------------
# Options and which runs record


@pytest.mark.parametrize("benchmark", list(SUITES))
def test_video_options_are_accepted_and_checked_before_the_policy_loads(monkeypatch, benchmark):
    monkeypatch.setattr(runtime_cli, "load_policy_runtime_config", lambda path: pytest.fail("policy loaded"))
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    assert "--videos" not in (runtime_cli.check_request(_runtime_argv(benchmark, "--videos", "all")) or "")
    assert runtime_cli.check_request(_runtime_argv(benchmark, "--max-videos", "3")) == (
        "--max-videos needs --videos all, failures or successes"
    )


def test_robotwin_videos_need_the_ffmpeg_executable_before_the_policy_loads(monkeypatch):
    monkeypatch.setattr(runtime_cli, "load_policy_runtime_config", lambda path: pytest.fail("policy loaded"))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    message = runtime_cli.check_request(_runtime_argv("robotwin", "--videos", "all"))
    assert "needs the ffmpeg executable" in message
    for argv in (_runtime_argv("robotwin", "--videos", "none"), _runtime_argv("robocasa", "--videos", "all")):
        assert "ffmpeg" not in (runtime_cli.check_request(argv) or "")


def _create(benchmark: str, tmp_path: Path, manifest, **options):
    factory = benchmark_factory(BenchmarkName(benchmark))
    return factory.create(_request(benchmark, tmp_path, **options), manifest)


def _probe(benchmark: str, tmp_path: Path, manifest, **options):
    factory = benchmark_factory(BenchmarkName(benchmark))
    request = _request(benchmark, tmp_path, quick_test=False, **options)
    if benchmark == "robotwin":  # The formal probe validates seed generations this checkout does not have.
        return factory._create(request, manifest, ("adjust_bottle",), 1, protocol_run=False)
    return factory.create_probe(request, manifest, 1)


@pytest.mark.parametrize("benchmark", list(SUITES))
def test_videos_reach_the_worker_only_when_asked(benchmark, tmp_path):
    manifest = _manifest(benchmark)
    context = _context(tmp_path, "robotwin.qpos-v1" if benchmark == "robotwin" else "a")
    off = {"--disable-video": None} if benchmark != "robocasa365" else {}

    default = _create(benchmark, tmp_path, manifest)
    assert default.config.video_mode == "none" and default.config.max_videos is None
    assert _flags(default.worker_process(context).command) == off
    assert default.metadata()["video_logging"] is False

    recorded = _create(benchmark, tmp_path, manifest, videos="failures", max_videos=3)
    expected = {"--video-mode": "failures", "--max-videos": "3"}
    if benchmark != "robotwin":  # RoboTwin's Worker writes under its --output-dir.
        expected["--video-dir"] = str(tmp_path / "out" / "videos")
    assert _flags(recorded.worker_process(context).command) == expected
    assert [item.to_dict() for item in recorded.work_items()] == [
        item.to_dict() for item in default.work_items()
    ]

    # A quick test records only when --videos is given; the manifest's save_videos: true means all.
    legacy = _manifest(benchmark, save_videos=True)
    assert _create(benchmark, tmp_path, legacy).config.video_mode == "none"
    if benchmark != "robotwin":  # A formal RoboTwin run validates seed generations this checkout lacks.
        assert _create(benchmark, tmp_path, legacy, quick_test=False).config.video_mode == "all"
    assert _create(benchmark, tmp_path, legacy, videos="successes").config.video_mode == "successes"

    # Autotune probes never record.
    probe = _probe(benchmark, tmp_path, legacy, videos="all", max_videos=2)
    assert probe.config.video_mode == "none" and probe.config.max_videos is None


def test_robotwin_central_rendering_refuses_videos(tmp_path):
    manifest = _manifest("robotwin", render_mode="central")
    factory = benchmark_factory(BenchmarkName.ROBOTWIN)
    with pytest.raises(ValueError, match="no videos"):
        factory._create(_request("robotwin", tmp_path, videos="all"), manifest, ("adjust_bottle",), 1,
                        protocol_run=False, record_videos=True)


# ---------------------------------------------------------------------------------------------------------
# Videos a simulator encodes itself (RoboTwin)


def _encoded(directory: Path, name: str, *, finished: bool = True) -> Path:
    """A temporary video as the simulator's encoder leaves it: with ``<file>.ok`` once it closed cleanly."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"mp4")
    if finished:
        path.with_name(name + ".ok").touch()
    return path


@pytest.mark.parametrize("mode, kept", [
    ("all", (True, True)), ("failures", (False, True)), ("successes", (True, False)),
])
def test_encoded_videos_are_kept_or_deleted_by_outcome(tmp_path, mode, kept):
    videos = EncodedVideos(tmp_path / "videos", mode=mode)
    assert videos.directory.is_dir()  # The simulator's encoder opens its file here without creating it.
    paths = []
    for index, success in enumerate((True, False)):
        temporary = _encoded(videos.directory, f".tmp-w0-1-task-episode-{index:04d}.mp4")
        paths.append(videos.keep(f"demo_clean-task-episode-{index:04d}", "", success, temporary))
        assert not temporary.exists()
    assert [path is not None for path in paths] == list(kept)
    for path, outcome in zip(paths, ("success", "failure"), strict=True):
        if path is not None:
            assert path.endswith(f"--{outcome}.mp4") and (tmp_path / path).is_file()
    assert sorted(p.name for p in videos.directory.iterdir()) == sorted(
        Path(path).name for path in paths if path is not None
    )


def test_encoded_videos_hold_max_videos_and_ignore_a_missing_file(tmp_path):
    videos = EncodedVideos(tmp_path / "videos", mode="all", max_videos=1)
    first = videos.keep("a-episode-0000", "", True, _encoded(videos.directory, ".tmp-0.mp4"))
    second = videos.keep("a-episode-0001", "", True, _encoded(videos.directory, ".tmp-1.mp4"))
    assert first == "videos/a-episode-0000--success.mp4" and second is None
    assert videos.keep("a-episode-0002", "", True, videos.directory / ".tmp-2.mp4") is None
    _encoded(videos.directory, ".tmp-w0-9-task-episode-0003.mp4")
    videos.discard(".tmp-w0-9-task-")
    assert sorted(p.name for p in videos.directory.iterdir()) == [".quota", "a-episode-0000--success.mp4"]


def test_encoded_videos_drop_a_video_whose_encoder_failed(tmp_path, capsys):
    videos = EncodedVideos(tmp_path / "videos", mode="all", max_videos=2)
    broken = _encoded(videos.directory, ".tmp-w0-1-task-episode-0000.mp4", finished=False)
    assert videos.keep("demo_clean-task-episode-0000", "", False, broken) is None
    assert "missing or incomplete" in capsys.readouterr().err
    assert list(videos.directory.iterdir()) == []  # Nothing kept, and no quota spent on it.
    good = _encoded(videos.directory, ".tmp-w0-1-task-episode-0001.mp4")
    assert videos.keep("demo_clean-task-episode-0001", "", False, good) is not None
    assert sorted(p.name for p in videos.directory.iterdir()) == [
        ".quota", "demo_clean-task-episode-0001--failure.mp4",
    ]


def _robotwin_worker():
    from roboscope_kit.runtime.benchmarks.robotwin import worker

    return worker


def test_robotwin_worker_arguments(monkeypatch, tmp_path):
    worker = _robotwin_worker()
    base = ["w", "--worker-id", "2", "--gpu-id", "0", "--policy-socket", "s", "--robotwin-dir", "r",
            "--robotwin-python", "p", "--checkpoint-path", "c", "--deploy-policy", "d", "--launcher", "l",
            "--queue-dir", "q", "--worker-state-dir", "st", "--output-dir", str(tmp_path)]

    def parse(*extra):
        monkeypatch.setattr(sys, "argv", [*base, *extra])
        return worker.parse_args()

    off = parse("--disable-video")
    assert off.video_mode == "none" and worker.create_videos(off) is None and worker._video_env(off) == {}
    assert parse().video_mode == "all"  # A Worker without --disable-video kept every video before.
    args = parse("--video-mode", "failures", "--max-videos", "2")
    # A killed earlier attempt of this Worker (another pid) left a temporary video; Worker 21's stays.
    stale = _encoded(tmp_path / "videos", ".tmp-w2-999-beat_block_hammer-episode-0000.mp4")
    other = _encoded(tmp_path / "videos", ".tmp-w21-999-beat_block_hammer-episode-0000.mp4", finished=False)
    videos = worker.create_videos(args)
    assert not stale.exists() and not stale.with_name(stale.name + ".ok").exists() and other.exists()
    other.unlink()
    assert videos.directory == tmp_path / "videos" and videos.quota.limit == 2
    temp = worker._video_env(args)["ROBOTWIN_VIDEO_TEMP"]
    assert temp == str(tmp_path / "videos" / worker._video_prefix(args))

    # The launcher names an episode's file from the same prefix, task and index.
    _encoded(videos.directory, Path(temp + "beat_block_hammer-episode-0007.mp4").name)
    entry = worker._keep_video(args, videos, "demo_clean-beat_block_hammer-episode-0007",
                               "beat_block_hammer", 7, False)
    assert entry == {"video": "videos/demo_clean-beat_block_hammer-episode-0007--failure.mp4"}
    assert worker._keep_video(args, None, "x", "beat_block_hammer", 7, False) == {}


class _FakeProcess:
    def __init__(self, lines, on_record) -> None:
        self.stdout = iter(lines)
        self.stdin = None
        self.returncode = 0
        self._on_record = on_record

    def poll(self):
        return 0

    def wait(self, timeout=None):
        return 0


def test_robotwin_records_name_their_videos_and_crashed_episodes_leave_none(monkeypatch, tmp_path):
    worker = _robotwin_worker()
    args = SimpleNamespace(
        worker_id=0, output_dir=tmp_path, robotwin_dir=tmp_path, robotwin_python=Path("p"),
        launcher=Path("l"), deploy_policy=tmp_path / "deploy.yml", queue_dir=tmp_path / "q",
        checkpoint_path=Path("c"), seed_cache_dir=None, policy_socket=Path("s"), disable_video=False,
        video_mode="successes", max_videos=None, eval_session=False, gpu_id="0",
    )
    (tmp_path / "deploy.yml").write_text("x")
    videos = worker.create_videos(args)
    prefix = worker._video_prefix(args)
    record = worker.RECORD_PREFIX
    lines = []
    for index, success in enumerate((True, False)):
        _encoded(videos.directory, f"{prefix}adjust_bottle-episode-{index:04d}.mp4")
        lines.append(record + json.dumps({
            "episode_index": index, "seed": 1, "success": success, "steps": 3, "elapsed_s": 0.1}) + "\n")
    # An episode that crashed before its record leaves an unfinished file behind.
    _encoded(videos.directory, f"{prefix}adjust_bottle-episode-0002.mp4")
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **k: _FakeProcess(lines, None))
    monkeypatch.setattr(worker.WorkQueue, "publish_partial", lambda self, item, result: None)
    item = WorkItem(0, "demo_clean-adjust_bottle-episodes-0000-0002", "g", {
        "task": "adjust_bottle", "suite": "demo_clean", "seed": 0, "episode_start": 0, "episodes": 2,
        "total_episodes": 3}, 2)
    result = worker.run_task(args, item, videos)
    assert [r.metadata.get("video") for r in result.records] == [
        "videos/demo_clean-adjust_bottle-episode-0000--success.mp4", None,
    ]
    assert "video" not in result.records[1].metadata
    assert sorted(p.name for p in videos.directory.iterdir()) == [
        "demo_clean-adjust_bottle-episode-0000--success.mp4",
    ]


def _launcher():
    path = REPOSITORY / "benchmarks" / "robotwin" / "roboscope_robotwin_launcher.py"
    spec = importlib.util.spec_from_file_location("roboscope_robotwin_launcher_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("yaml", ModuleType("yaml"))
    spec.loader.exec_module(module)
    return module


# The places the launcher patches, as they stand in RoboTwin c3ddfa8 ``script/eval_policy.py``.
FFMPEG_OUTPUT = '                    f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}.mp4",\n'
FFMPEG_ATTACH = "            TASK_ENV._set_eval_video_ffmpeg(ffmpeg)\n"
FFMPEG_CLOSE = (
    "        if TASK_ENV.eval_video_path is not None:\n"
    "            TASK_ENV._del_eval_video_ffmpeg()\n"
)
EVAL_POLICY = "\ndef eval_policy(task_name):\n    pass\n"


def test_launcher_encodes_into_the_workers_temporary_file(monkeypatch):
    launcher = _launcher()
    monkeypatch.delenv("ROBOTWIN_VIDEO_TEMP", raising=False)
    original = FFMPEG_OUTPUT + FFMPEG_ATTACH + FFMPEG_CLOSE + EVAL_POLICY
    assert launcher._inject_video_temp(original) == original
    monkeypatch.setenv("ROBOTWIN_VIDEO_TEMP", "/out/videos/.tmp-w0-7-")
    source = launcher._inject_video_temp(original)
    output = source[: source.index("            ffmpeg.stdin")]
    task_name, episode_start = "lift_pot", 30
    TASK_ENV = SimpleNamespace(test_num=2)  # noqa: N806 - the evaluator's own name.
    expression = " ".join(line.strip() for line in output.splitlines()).rstrip(",")
    assert eval(expression, {"os": __import__("os"), "TASK_ENV": TASK_ENV,  # noqa: S307
                             "task_name": task_name, "episode_start": episode_start}) == (
        "/out/videos/.tmp-w0-7-lift_pot-episode-0032.mp4"
    )
    with pytest.raises(RuntimeError, match="unexpected RoboTwin evaluator source"):
        launcher._inject_video_temp(FFMPEG_OUTPUT + FFMPEG_CLOSE + EVAL_POLICY)


@pytest.mark.parametrize(
    ("returncode", "broken", "finished"), [(0, False, True), (1, False, False), (0, True, False)],
)
def test_launcher_marks_only_a_cleanly_closed_video(monkeypatch, tmp_path, returncode, broken, finished):
    launcher = _launcher()
    monkeypatch.setenv("ROBOTWIN_VIDEO_TEMP", str(tmp_path / ".tmp-w0-7-"))
    source = launcher._inject_video_temp(FFMPEG_OUTPUT + FFMPEG_ATTACH + FFMPEG_CLOSE + EVAL_POLICY)
    # The pipe class sits ahead of eval_policy, which the script's main() calls before the module ends.
    assert source.index("class _RoboscopeVideoPipe") < source.index("def eval_policy(")
    close = source[source.index("        if TASK_ENV"):source.index("\nclass _RoboscopeVideoPipe")]
    video = tmp_path / ".tmp-w0-7-lift_pot-episode-0000.mp4"
    process = SimpleNamespace(
        args=["ffmpeg", "-y", str(video)], returncode=None, stdin=SimpleNamespace(broken=broken),
    )

    def finish():  # The evaluator's _del_eval_video_ffmpeg: close stdin and wait.
        process.returncode = returncode

    TASK_ENV = SimpleNamespace(  # noqa: N806 - the evaluator's own name.
        eval_video_path=str(tmp_path), eval_video_ffmpeg=process, _del_eval_video_ffmpeg=finish,
    )
    exec("def close():\n" + close, namespace := {"TASK_ENV": TASK_ENV})  # noqa: S102
    namespace["close"]()
    assert video.with_name(video.name + ".ok").exists() is finished


def test_launcher_pipe_drops_frames_once_ffmpeg_died(monkeypatch):
    launcher = _launcher()
    namespace: dict = {}
    exec(launcher._VIDEO_PIPE, namespace)  # noqa: S102 - the class the launcher appends to the evaluator.

    class DeadPipe:
        writes = 0

        def write(self, data):
            self.writes += 1
            raise BrokenPipeError

        def close(self):
            raise BrokenPipeError

    dead = DeadPipe()
    pipe = namespace["_RoboscopeVideoPipe"](dead)
    assert pipe.write(b"frame") == 0 and pipe.broken
    assert pipe.write(b"frame") == 0 and dead.writes == 1  # The episode goes on; later frames are dropped.
    pipe.close()


# ---------------------------------------------------------------------------------------------------------
# RoboCasa GR-1 Tabletop


def _robocasa_worker():
    from roboscope_kit.runtime.benchmarks.robocasa import worker

    return worker


class _NativeEnv:
    def __init__(self) -> None:
        self.renders: list[np.ndarray] = []

    def reset(self, **kwargs):
        return "obs", {}

    def step(self, action):
        return "obs", 0.0, False, False, {"success": False}

    def render(self):
        frame = np.full((2, 2, 3), len(self.renders), dtype=np.uint8)
        self.renders.append(frame)
        return frame


def test_frame_tap_hands_on_the_frames_the_starvla_wrapper_would_encode():
    worker = _robocasa_worker()
    tap = worker.FrameTap(_NativeEnv())
    tap.reset()
    for _ in range(5):  # Without a recorder nothing renders.
        tap.step(None)
    assert tap.env.renders == []
    tap.reset()
    tap.recorder = []
    for _ in range(5):
        tap.step(None)
    # StarVLA renders after native steps 1, 3 and 5 (step_count 2, 4, 6).
    assert len(tap.recorder) == 3
    assert all(kept is rendered for kept, rendered in zip(tap.recorder, tap.env.renders, strict=True))
    assert tap.reset() == ("obs", {}) and tap.step_count == 1
    assert tap.render() is tap.env.renders[-1]  # Everything else reaches the wrapped environment.


class _FakeAV(ModuleType):
    """Enough of PyAV for StreamingEncoder: records the frames it encodes, or fails on ``fail_at``."""

    def __init__(self, fail_at: int | None = None) -> None:
        super().__init__("av")
        self.encoded: list[np.ndarray] = []
        self.fail_at = fail_at
        av = self

        class Frame:
            @staticmethod
            def from_ndarray(array, format):  # noqa: A002 - PyAV's name.
                return array

        class Stream:
            codec_context = SimpleNamespace()

            def encode(self, frame=None):
                if frame is not None:
                    if av.fail_at is not None and len(av.encoded) == av.fail_at:
                        raise RuntimeError("encoder died")
                    av.encoded.append(frame)
                return []

        class Container:
            def __init__(self, path):
                self.path = path

            def __enter__(self):
                Path(self.path).write_bytes(b"mp4")
                return self

            def __exit__(self, *exc):
                return False

            def add_stream(self, codec, rate):
                return Stream()

            def mux(self, packet):
                pass

        self.VideoFrame = Frame
        self.open = lambda path, mode: Container(path)


def test_streaming_encoder_encodes_copies_and_marks_a_complete_video(monkeypatch, tmp_path):
    worker = _robocasa_worker()
    av = _FakeAV()
    monkeypatch.setitem(sys.modules, "av", av)
    encoder = worker.StreamingEncoder(tmp_path / "e.mp4")
    buffer = np.zeros((2, 2, 3), dtype=np.uint8)
    for value in range(20):  # More frames than the queue holds; the renderer reuses its buffer.
        buffer[:] = value
        encoder.append(buffer)
    assert encoder.finish() is True and (tmp_path / "e.mp4.ok").exists()
    assert [int(frame[0, 0, 0]) for frame in av.encoded] == list(range(20))


def test_streaming_encoder_failure_leaves_no_ok_and_never_blocks_the_episode(monkeypatch, tmp_path, capsys):
    worker = _robocasa_worker()
    monkeypatch.setitem(sys.modules, "av", _FakeAV(fail_at=3))
    encoder = worker.StreamingEncoder(tmp_path / "e.mp4")
    for _ in range(4 * worker.ENCODER_QUEUE_FRAMES):
        encoder.append(np.zeros((2, 2, 3), dtype=np.uint8))
    assert encoder.finish() is False and not (tmp_path / "e.mp4.ok").exists()
    assert "encoder died" in capsys.readouterr().err
    videos = EncodedVideos(tmp_path, mode="all", root=tmp_path)
    assert videos.keep("t-episode-0000", "", False, encoder.path) is None  # The partial file is deleted.
    assert not encoder.path.exists()


def test_robocasa_worker_arguments(monkeypatch, tmp_path):
    worker = _robocasa_worker()
    base = ["w", "--worker-id", "0", "--policy-socket", "s", "--benchmark-root", "r", "--queue-dir", "q",
            "--worker-state-dir", "d", "--output-dir", str(tmp_path)]

    def parse(*extra):
        monkeypatch.setattr(sys, "argv", [*base, *extra])
        return worker.parse_args()

    assert parse("--disable-video").video_mode == "none"
    assert worker.create_videos(parse("--disable-video")) is None
    args = parse("--video-mode", "all", "--video-dir", str(tmp_path / "videos"), "--max-videos", "2")
    assert (args.video_mode, args.max_videos) == ("all", 2)
    stale = _encoded(tmp_path / "videos", ".tmp-w0-999-PnPBottleToCabinetClose-episode-0000.mp4")
    videos = worker.create_videos(args)
    assert videos.quota.limit == 2 and not stale.exists()
    assert worker._video_temp(args, videos, "PnP", 3).name == f".tmp-w0-{os.getpid()}-PnP-episode-0003.mp4"
    with pytest.raises(SystemExit):
        parse("--video-mode", "all")


# ---------------------------------------------------------------------------------------------------------
# RoboCasa365


class _Writer:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.records = True
        self.submitted: list[tuple[str, bool, int]] = []

    def submit(self, record_id, task, success, frames):
        self.submitted.append((record_id, success, len(frames)))
        if self.mode == "successes" and not success:
            return None
        return f"videos/{record_id}--{'success' if success else 'failure'}.mp4"


def test_robocasa365_slots_keep_their_frames_and_records_name_videos(monkeypatch, tmp_path):
    from roboscope_kit.runtime.benchmarks.robocasa365 import worker
    from roboscope_kit.runtime.benchmarks.robocasa365.protocol import NATIVE_ENVS, TASKS

    for name in ("robocasa", "robocasa.utils", "robocasa.utils.env_utils"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setattr(sys.modules["robocasa.utils.env_utils"], "convert_action", lambda action: action,
                        raising=False)
    monkeypatch.setattr(worker, "build_observation",
                        lambda identifier, step, history, image_size: SimpleNamespace(episode_id=identifier))
    monkeypatch.setattr(worker, "reset_fingerprint", lambda environment, observation: {})
    monkeypatch.setattr(worker, "save_first_batch", lambda *args: None)
    horizon = 8

    class Environment:
        def __init__(self, slot: int) -> None:
            self.slot = slot
            self.steps = 0
            self.frames: list[np.ndarray] = []
            context = SimpleNamespace(_roboscope_owning_context_cleanup=2)
            self.unwrapped = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(
                _render_context_offscreen=context)))

        def reset(self):
            return {}, {}

        def step(self, action):
            self.steps += 1
            frame = np.full((2, 2, 3), self.steps, dtype=np.uint8)
            self.frames.append(frame)
            # Odd slots succeed on their last step; the group still runs to the horizon.
            success = self.slot % 2 == 1 and self.steps == horizon
            return {"video.robot0_agentview_right": frame}, 0.0, False, False, {"success": success}

        def close(self):
            pass

    class Client:
        def episode_group(self):
            return nullcontext()

        def reset(self, context):
            pass

        def act_batch(self, observations):
            return tuple(ActionChunk(np.zeros((8, 12), dtype=np.float32)) for _ in observations)

        def end_episode(self, identifier):
            pass

    environments = [Environment(slot) for slot in range(NATIVE_ENVS)]
    monkeypatch.setattr(worker, "create_environment", lambda task, slot, image_size: environments[slot])
    task = replace(TASKS[0], horizon=horizon)
    def slot_factory(task, index):
        return worker.NativeSlot(task, index, (256, 256))

    slots = worker.LocalSlots(task, NATIVE_ENVS, slot_factory)  # Recording steps the slots serially.
    writer = _Writer("successes")
    args = SimpleNamespace(output_dir=tmp_path, worker_id=0, image_size=(256, 256))
    try:
        records, _ = worker.run_group(args, task, slots, NATIVE_ENVS, 0, Client(), writer)
    finally:
        slots.close()
    # Every slot handed over the frames of its odd steps, as the old writer encoded them.
    assert [count for _, _, count in writer.submitted] == [horizon // 2] * NATIVE_ENVS
    for record in records:
        slot = record.metadata["slot"]
        if record.success:
            assert record.metadata["video"] == f"videos/{record.record_id}--success.mp4"
        else:
            assert "video" not in record.metadata
        assert record.success == (slot % 2 == 1)

    # Without videos the records keep exactly the keys they always had.
    environments[:] = [Environment(slot) for slot in range(NATIVE_ENVS)]
    slots = worker.LocalSlots(task, NATIVE_ENVS, slot_factory)
    try:
        plain, _ = worker.run_group(args, task, slots, NATIVE_ENVS, 0, Client())
    finally:
        slots.close()
    assert all("video" not in record.metadata for record in plain)
    assert [r.metadata.keys() for r in plain] == [
        {k: v for k, v in r.metadata.items() if k != "video"}.keys() for r in records
    ]


def test_robocasa365_worker_arguments(monkeypatch, tmp_path):
    from roboscope_kit.runtime.benchmarks.robocasa365 import worker

    base = ["w", "--worker-id", "0", "--policy-socket", "s", "--queue-dir", "q", "--worker-state-dir", "d",
            "--output-dir", str(tmp_path)]

    def parse(*extra):
        monkeypatch.setattr(sys, "argv", [*base, *extra])
        return worker.parse_args()

    assert parse().video_mode == "none" and worker.create_video_writer(parse()) is None
    args = parse("--video-mode", "failures", "--video-dir", str(tmp_path / "videos"))
    assert worker.create_video_writer(args).mode == "failures"
    with pytest.raises(SystemExit):
        parse("--video-mode", "all")
