# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roboscope_kit.runtime.benchmarks.libero import camera as libero_camera
from roboscope_kit.runtime.benchmarks.libero_pro.adapter import (
    LiberoProBenchmarkAdapter,
    LiberoProRuntimeConfig,
)


def _worker(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    # The worker saves videos with imageio, which only the LIBERO simulator environment installs.
    if importlib.util.find_spec("imageio") is None:
        monkeypatch.setitem(sys.modules, "imageio", types.ModuleType("imageio"))
    return importlib.import_module("roboscope_kit.runtime.benchmarks.libero.worker")


def _make_observable(initial_value: int = 0, **overrides: object) -> SimpleNamespace:
    calls = 0

    def sensor(_obs_cache: dict) -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.full((4, 4, 3), initial_value + calls, dtype=np.uint8)

    attrs = {
        "_active": True,
        "_sensor": sensor,
        "_corruptor": None,
        "_filter": None,
        "_delay": 0,
        "modality": "image",
    }
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


class _FakeEnv:
    """Records each step's action, delta mode, and simulated camera observable sampling."""

    def __init__(self, observables: dict[str, SimpleNamespace] | None = None) -> None:
        self.controller = SimpleNamespace(use_delta=True)
        obs_map = observables or {
            "agentview_image": _make_observable(10),
            "robot0_eye_in_hand_image": _make_observable(20),
            "robot0_eef_pos": SimpleNamespace(_active=True, modality="robot0_proprio-state"),
        }
        self.env = SimpleNamespace(
            robots=[SimpleNamespace(controller=self.controller)],
            done=False,
            _observables=obs_map,
        )
        self.steps: list[tuple[tuple[float, ...], bool]] = []

    def _sample_obs(self) -> dict[str, np.ndarray]:
        return {
            name: obs._sensor({})
            for name, obs in self.env._observables.items()
            if hasattr(obs, "_sensor")
        }

    def reset(self) -> None:
        pass

    def set_init_state(self, _state: np.ndarray) -> dict[str, np.ndarray]:
        return self._sample_obs()

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, dict]:
        self.steps.append((tuple(float(value) for value in action), self.controller.use_delta))
        return self._sample_obs(), 0.0, False, {}


class _FakePolicy:
    def __init__(self, chunk_size: int = 1) -> None:
        self.chunk_size = chunk_size
        self.actions = np.empty((0, 7), dtype=np.float32)
        self.observed_primary: list[int] = []

    def reset(self, _context: object) -> None:
        self.actions = np.empty((0, 7), dtype=np.float32)

    def step(self, observation: dict, _task_description: str, _step: int) -> np.ndarray:
        if not self.actions.size:
            if "agentview_image" in observation:
                self.observed_primary.append(int(observation["agentview_image"][0, 0, 0]))
            self.actions = np.ones((self.chunk_size, 7), dtype=np.float32)
        action = self.actions[0]
        self.actions = self.actions[1:]
        return action

    def end_episode(self) -> None:
        self.actions = np.empty((0, 7), dtype=np.float32)


@pytest.mark.parametrize("absolute_actions", (False, True))
def test_absolute_actions_switch_the_controller_after_settling(
    monkeypatch: pytest.MonkeyPatch,
    absolute_actions: bool,
) -> None:
    worker = _worker(monkeypatch)
    env = _FakeEnv()
    runtime = worker.TaskRuntime(task_id=0, task_description="task", initial_states=np.zeros((2, 1)), env=env)

    # Two consecutive episodes on one environment, as a worker runs them.
    for episode_index in range(2):
        success, steps, _elapsed_s, _frames = worker.run_episode(
            runtime,
            _FakePolicy(),
            episode_index,
            max_steps=4,
            settle_steps=3,
            save_frames=False,
            absolute_actions=absolute_actions,
        )
        assert (success, steps) == (False, 4)

    dummy = tuple(float(value) for value in worker.LIBERO_DUMMY_ACTION)
    episode = [(dummy, True)] * 3 + [((1.0,) * 7, not absolute_actions)] * 4
    assert env.steps == episode * 2


class _CountingEnv(_FakeEnv):
    """Numbers each environment it creates and logs every reset as (environment, reset number)."""

    created = 0

    def __init__(self, log: list[tuple[int, int]]) -> None:
        super().__init__()
        _CountingEnv.created += 1
        self.number = _CountingEnv.created
        self.resets = 0
        self.closed = False
        self.log = log

    def reset(self) -> None:
        self.resets += 1
        self.log.append((self.number, self.resets))

    def close(self) -> None:
        self.closed = True


def _counting_runtime(worker: types.ModuleType, log: list[tuple[int, int]]) -> object:
    _CountingEnv.created = 0
    return worker.TaskRuntime(
        task_id=0,
        task_description="task",
        initial_states=np.zeros((50, 1)),
        env=_CountingEnv(log),
        make_env=lambda: _CountingEnv(log),
    )


class _ChunkPolicy(_FakePolicy):
    inference_wait_s = 0.0
    encoding = None


def _episode_args(**overrides: object) -> SimpleNamespace:
    values = {
        "worker_id": 0,
        "suite": "libero_goal",
        "max_steps": 1,
        "settle_steps": 0,
        "action_representation": "libero.delta-eef-v1",
        "chunk_camera_rendering": False,
        "repeats": 1,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _item(start_episode: int, num_trials: int, repeats: int = 1) -> object:
    from roboscope_kit.runtime.benchmark import WorkItem

    return WorkItem(
        ordinal=0,
        item_id=f"task-0000-episodes-{start_episode:04d}-{start_episode + num_trials:04d}",
        group_id="task-0000",
        payload={"task_id": 0, "start_episode": start_episode, "num_trials": num_trials},
        expected_results=num_trials * repeats,
    )


def test_episode_starts_after_the_resets_native_serial_order_runs_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _worker(monkeypatch)
    log: list[tuple[int, int]] = []
    runtime = _counting_runtime(worker, log)

    # A Worker that joins the task at episode 3 replays 3 resets on its environment first.
    result = worker.run_chunk(_episode_args(), _item(3, 1), runtime, _ChunkPolicy())
    assert log == [(1, 1), (1, 2), (1, 3), (1, 4)]
    assert result.metadata["replayed_resets"] == 3
    assert result.records[0].metadata["replayed_resets"] == 3

    # The next episode in native order needs no replay and records none.
    log.clear()
    result = worker.run_chunk(_episode_args(), _item(4, 1), runtime, _ChunkPolicy())
    assert log == [(1, 5)]
    assert result.metadata["replayed_resets"] == 0
    assert result.records[0].metadata == {"task_id": 0, "episode_index": 4}

    # Skipping ahead replays only the episodes in between.
    log.clear()
    worker.run_chunk(_episode_args(), _item(7, 1), runtime, _ChunkPolicy())
    assert log == [(1, 6), (1, 7), (1, 8)]

    # Going back starts over from a new, seeded environment: a reseeded old one would draw
    # differently, because LIBERO's reset draws depend on that environment's reset count.
    log.clear()
    old_env = runtime.env
    result = worker.run_chunk(_episode_args(), _item(2, 1), runtime, _ChunkPolicy())
    assert old_env.closed and runtime.env is not old_env
    assert log == [(2, 1), (2, 2), (2, 3)]
    assert runtime.resets == 3
    assert result.records[0].metadata["replayed_resets"] == 2
    assert result.records[0].metadata["reset_replay_s"] > 0


def test_every_repeat_attempt_starts_from_the_native_reset_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _worker(monkeypatch)
    log: list[tuple[int, int]] = []
    runtime = _counting_runtime(worker, log)

    result = worker.run_chunk(_episode_args(repeats=2), _item(0, 2, repeats=2), runtime, _ChunkPolicy())

    # Episode e of every attempt is reset e + 1 of a freshly seeded environment.
    assert log == [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2)]
    assert [record.metadata.get("replayed_resets", 0) for record in result.records] == [0, 0, 0, 1]
    assert result.metadata["replayed_resets"] == 1


class _SamplingEnv:
    """A LIBERO-like task environment whose resets draw from the global NumPy RNG.

    Like LIBERO, every reset loads the model again and appends the task's property samplers to a list
    the environment keeps, then draws one number per listed sampler and one fixture pose. ``hidden``
    adds draws that depend on state the reset history does not capture.
    """

    def __init__(self, samplers: int = 1, hidden: bool = False) -> None:
        self.base = [object() for _ in range(samplers)]
        self.env = SimpleNamespace(object_property_initializers=list(self.base))
        self.sim = SimpleNamespace(
            model=SimpleNamespace(body_pos=np.zeros(3), body_quat=np.zeros(4)),
            data=SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2)),
        )
        self.hidden = hidden
        self.loads = 0
        self.closed = False

    def reset(self) -> None:
        self.loads += 1
        self.env.object_property_initializers.extend(self.base)
        hidden = self.loads if self.hidden else 0
        np.random.uniform(size=len(self.env.object_property_initializers) + hidden)
        self.sim.model.body_pos[:] = np.random.uniform(size=3)

    def close(self) -> None:
        self.closed = True


class _Process:
    """One Worker process: its own global NumPy RNG, swapped in around everything it does."""

    def __init__(self, worker: types.ModuleType, history_dir: Path, **env_options: object) -> None:
        from roboscope_kit.runtime.benchmarks.libero.reset_history import ResetHistory

        self.worker = worker

        def make_env() -> _SamplingEnv:
            env = _SamplingEnv(**env_options)
            np.random.seed(7)
            return env

        outer = np.random.get_state()
        env = make_env()
        self.runtime = worker.TaskRuntime(
            0, "task", np.zeros((50, 1)), env, make_env=make_env,
            history=ResetHistory(history_dir),
            samplers_per_load=len(env.env.object_property_initializers),
        )
        worker._record_reset_count(self.runtime)
        self.rng = np.random.get_state()
        self.checked_restore = False
        np.random.set_state(outer)

    def call(self, function, *args):
        outer = np.random.get_state()
        np.random.set_state(self.rng)
        self.worker._process_checked_restore = self.checked_restore
        try:
            return function(self.runtime, *args)
        finally:
            self.rng = np.random.get_state()
            self.checked_restore = self.worker._process_checked_restore
            np.random.set_state(outer)

    def align(self, episode: int) -> tuple[int, float, bool]:
        return self.call(self.worker.align_reset_history, episode)

    def run(self, episode: int) -> tuple[tuple[float, ...], bool]:
        _replayed, _seconds, restored = self.align(episode)
        self.call(self.worker._reset)
        return tuple(self.runtime.env.sim.model.body_pos), restored


def _native_scenes(episodes: int, **env_options: object) -> list[tuple[float, ...]]:
    env = _SamplingEnv(**env_options)
    np.random.seed(7)
    scenes = []
    for _ in range(episodes):
        env.reset()
        scenes.append(tuple(env.sim.model.body_pos))
    return scenes


@pytest.mark.parametrize("samplers", (0, 2))
def test_workers_sharing_the_reset_history_start_every_episode_from_the_native_scene(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, samplers: int,
) -> None:
    worker = _worker(monkeypatch)
    native = _native_scenes(12, samplers=samplers)
    first = _Process(worker, tmp_path, samplers=samplers)
    second = _Process(worker, tmp_path, samplers=samplers)

    # Two Workers alternate on one task; each needs the state the other's last reset recorded.
    for episode in range(6):
        process = first if episode % 2 == 0 else second
        scene, restored = process.run(episode)
        assert scene == native[episode]
        assert restored == (episode > 0)
    # Every reset ran once across both Workers, plus one checking reset on each Worker that restored.
    assert first.runtime.env.loads + second.runtime.env.loads == 6 + 2

    # A Worker joining at episode 9 restores episode 6's state and replays three resets.
    late = _Process(worker, tmp_path, samplers=samplers)
    assert late.align(9)[0] == 3
    late.call(worker._reset)
    assert tuple(late.runtime.env.sim.model.body_pos) == native[9]

    # Going back, as a repeated attempt does, restores the recorded state without replaying.
    replayed, _seconds, restored = late.align(4)
    assert (replayed, restored) == (0, True)
    late.call(worker._reset)
    assert tuple(late.runtime.env.sim.model.body_pos) == native[4]


def test_a_worker_waits_for_the_reset_another_worker_is_making(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    worker = _worker(monkeypatch)
    first = _Process(worker, tmp_path)
    second = _Process(worker, tmp_path)
    first.run(0)
    first.run(1)
    # The second Worker needs the state before episode 3 while the first is still resetting for
    # episode 2: it waits for that reset instead of replaying three resets.
    sleeps = []

    def first_finishes_its_reset(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 1:
            first.run(2)

    monkeypatch.setattr(worker.time, "sleep", first_finishes_its_reset)
    replayed, _seconds, restored = second.align(3)
    assert (replayed, restored, len(sleeps)) == (0, True, 1)
    second.call(worker._reset)
    assert tuple(second.runtime.env.sim.model.body_pos) == _native_scenes(4)[3]


def test_recording_a_different_rng_state_for_a_recorded_reset_count_fails(tmp_path: Path) -> None:
    from roboscope_kit.runtime.benchmarks.libero.reset_history import ResetHistory

    history = ResetHistory(tmp_path)
    first = np.random.RandomState(7).get_state()
    second = np.random.RandomState(8).get_state()
    history.record(3, first)
    history.record(3, first)  # The same state again is fine.
    with pytest.raises(RuntimeError, match="differs between Workers after 3 resets"):
        history.record(3, second)
    assert history.latest(5)[0] == 3


def test_restoring_refuses_a_reset_that_depends_on_unrecorded_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    worker = _worker(monkeypatch)
    first = _Process(worker, tmp_path, hidden=True)
    first.run(0)
    first.run(1)
    second = _Process(worker, tmp_path, hidden=True)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        second.run(2)


def test_a_reset_that_disagrees_with_another_workers_history_stops_the_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    worker = _worker(monkeypatch)
    _Process(worker, tmp_path, samplers=1).run(0)
    with pytest.raises(RuntimeError, match="differs between Workers"):
        _Process(worker, tmp_path, samplers=2).run(0)


def test_chunk_camera_gate_skips_intermediate_renders_and_restores_sensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _worker(monkeypatch)
    monkeypatch.setattr(libero_camera, "_verify_robosuite_version", lambda: None)
    env = _FakeEnv()
    originals = {
        name: env.env._observables[name]._sensor
        for name in libero_camera.CAMERA_OBSERVATIONS
    }
    runtime = worker.TaskRuntime(task_id=0, task_description="task", initial_states=np.zeros((1, 1)), env=env)
    policy = _FakePolicy(chunk_size=4)
    counters = {"camera_renders": 0, "camera_renders_skipped": 0}

    success, steps, _elapsed_s, _frames = worker.run_episode(
        runtime,
        policy,
        0,
        max_steps=8,
        settle_steps=2,
        save_frames=False,
        chunk_camera_rendering=True,
        camera_counters=counters,
    )
    assert (success, steps) == (False, 8)
    # 2 settle steps (1 skipped + 1 rendered) + two 4-step chunks (3 skipped + 1 rendered per chunk),
    # across 2 cameras -> (1 + 6) * 2 = 14 skipped, (1 + 2) * 2 = 6 rendered.
    assert counters == {"camera_renders": 6, "camera_renders_skipped": 14}
    # set_init_state (11) + final settle step (12) -> first chunk sees 12; boundary step renders 13.
    assert policy.observed_primary == [12, 13]
    for name, original in originals.items():
        assert env.env._observables[name]._sensor is original


def test_chunk_camera_gate_validates_robosuite_version_and_observable_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(libero_camera, "_VERSION_VERIFIED", False)
    monkeypatch.setattr(libero_camera, "version", lambda _pkg: "1.4.1")
    env = _FakeEnv()
    obs = env.set_init_state(np.zeros(1))
    gate = libero_camera.ChunkCameraGate()
    with pytest.raises(RuntimeError, match="robosuite 1.4.0"), gate.install(env, obs, enabled=True):
        pass

    monkeypatch.setattr(libero_camera, "version", lambda _pkg: "1.4.0")
    no_corr = lambda x: x  # noqa: E731
    no_flt = lambda x: x  # noqa: E731
    no_dly = lambda: 0.0  # noqa: E731
    fake_rs_obs = types.SimpleNamespace(NO_CORRUPTION=no_corr, NO_FILTER=no_flt, NO_DELAY=no_dly)
    monkeypatch.setitem(sys.modules, "robosuite.utils.observables", fake_rs_obs)
    default_rs_env = _FakeEnv(
        {
            "agentview_image": _make_observable(
                10, _corrupter=no_corr, _filter=no_flt, _delayer=no_dly
            ),
            "robot0_eye_in_hand_image": _make_observable(
                20, _corrupter=no_corr, _filter=no_flt, _delayer=no_dly
            ),
        }
    )
    with gate.install(default_rs_env, obs, enabled=True):
        pass

    corrupted_env = _FakeEnv(
        {
            "agentview_image": _make_observable(10, _corrupter=lambda x: x),
            "robot0_eye_in_hand_image": _make_observable(20),
        }
    )
    with (
        pytest.raises(RuntimeError, match="corruptor"),
        gate.install(corrupted_env, obs, enabled=True),
    ):
        pass

    extra_cam_env = _FakeEnv(
        {
            "agentview_image": _make_observable(10),
            "robot0_eye_in_hand_image": _make_observable(20),
            "frontview_image": _make_observable(30),
        }
    )
    with (
        pytest.raises(RuntimeError, match="unexpected active image observable"),
        gate.install(extra_cam_env, obs, enabled=True),
    ):
        pass


def test_libero_pro_manifest_keeps_autotune_default_and_enables_camera_gating(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from roboscope_kit.runtime.benchmark import WorkerContext, cli

    repo_root = Path(__file__).resolve().parents[3]
    repo_manifest = repo_root / "benchmarks" / "libero_pro" / "benchmark-manifest.json"
    manifest_data = json.loads(repo_manifest.read_text(encoding="utf-8"))
    assert "concurrency" not in manifest_data["defaults"]
    assert "replicas" not in manifest_data["defaults"]
    assert "cuda_mps" not in manifest_data["defaults"]
    manifest_data["runtime"] = {
        "python": sys.executable,
        "benchmark_root": str(tmp_path),
        "config_path": str(tmp_path / "config.yaml"),
    }
    manifest_path = tmp_path / "benchmark-manifest.json"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        json.dumps({"schema_version": 2, "command": [sys.executable], "cwd": str(tmp_path)}),
        encoding="utf-8",
    )

    monkeypatch.setattr(cli, "detect_gpu_devices", lambda: ("0",))
    captured: list[dict[str, object]] = []

    def fake_run_candidate(**kwargs: object) -> dict[str, object]:
        from roboscope_kit.policy import PolicyExecutionContract

        adapter = kwargs["factory"].create(kwargs["request"], kwargs["manifest"])  # type: ignore[attr-defined]
        worker_spec = adapter.worker_process(
            WorkerContext(
                worker_id=0,
                gpu_slot=0,
                gpu_device="0",
                replica_id=0,
                replica_port=0,
                replica_socket=tmp_path / "policy.sock",
                queue_dir=tmp_path / "queue",
                state_dir=tmp_path / "state",
                output_dir=tmp_path / "worker-out",
                execution_contract=PolicyExecutionContract(
                    benchmark="libero_pro",
                    action_representation="libero.delta-eef-v1",
                ),
            )
        )
        meta = adapter.metadata()
        captured.append(
            {
                "meta": meta,
                "command": worker_spec.command,
                "env": worker_spec.env,
            }
        )
        return {
            "result": {"successes": 1},
            "benchmark": meta,
            "inference": {"execution_contract": {"active_fast_optimizations": []}},
        }

    monkeypatch.setattr(cli, "run_candidate", fake_run_candidate)
    out = tmp_path / "fixed-run"
    assert (
        cli.main(
            [
                "--benchmark", "libero_pro",
                "--suite", "libero_goal_object",
                "--benchmark-manifest", str(manifest_path),
                "--policy-config", str(policy_path),
                "--checkpoint-source", str(tmp_path),
                "--concurrency", "16",
                "--replicas", "4",
                "--run-cache", "off",
                "--output-dir", str(out),
            ]
        )
        == 0
    )
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert result["benchmark"]["policy_encoding"] == "msgpack"
    assert result["benchmark"]["chunk_camera_rendering"] is True
    assert "--chunk-camera-rendering" in captured[-1]["command"]  # type: ignore[operator]
    assert captured[-1]["env"]["ROBOSCOPE_POLICY_ENCODING"] == "msgpack"  # type: ignore[index]


def test_libero_pro_adapter_validates_runtime_flags(tmp_path: Path) -> None:
    config = LiberoProRuntimeConfig(
        python=tmp_path / "python",
        libero_home=tmp_path / "libero",
        libero_config_path=tmp_path / "config.yaml",
        suite="libero_goal_object",
        num_tasks=10,
        num_trials=2,
        policy_encoding="msgpack",
        chunk_camera_rendering=True,
    )
    meta = LiberoProBenchmarkAdapter(config).metadata()
    assert meta["policy_encoding"] == "msgpack"
    assert meta["chunk_camera_rendering"] is True


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("chunk_size", (1, 2))
def test_policy_action_queue_preserves_action_dtype_through_env_step(
    monkeypatch: pytest.MonkeyPatch,
    dtype: type[np.floating],
    chunk_size: int,
) -> None:
    worker = _worker(monkeypatch)
    raw = np.array(
        [
            [0.1234567890123456, -0.9876543210987654, 0.3333333333333333, 0.1, -0.2, 0.3, -1.0],
            [-0.4567890123456789, 0.6543210987654321, -0.7777777777777777, -0.1, 0.2, -0.3, 1.0],
        ],
        dtype=dtype,
    )
    chunk_value = raw[0] if chunk_size == 1 else raw[:chunk_size]
    expected_actions = [raw[0], raw[0]] if chunk_size == 1 else [raw[0], raw[1]]

    class _FakeClient:
        def __init__(self, _socket_path: object) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def reset(self, _context: object) -> None:
            pass

        def act(self, _observation: object) -> SimpleNamespace:
            return SimpleNamespace(actions=chunk_value.copy())

        def end_episode(self, _episode_id: str) -> None:
            pass

    monkeypatch.setattr(worker, "PolicyClient", _FakeClient)

    received: list[np.ndarray] = []

    class _RecordingEnv:
        def __init__(self) -> None:
            self.env = SimpleNamespace(robots=[], done=False)

        def reset(self) -> None:
            pass

        def set_init_state(self, _state: np.ndarray) -> dict:
            return {
                "agentview_image": np.zeros((256, 256, 3), dtype=np.uint8),
                "robot0_eye_in_hand_image": np.zeros((256, 256, 3), dtype=np.uint8),
                "robot0_eef_pos": np.zeros(3, dtype=np.float64),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
                "robot0_gripper_qpos": np.zeros(2, dtype=np.float64),
                "robot0_joint_pos": np.zeros(7, dtype=np.float64),
            }

        def step(self, action: np.ndarray) -> tuple[dict, float, bool, dict]:
            received.append(action.copy())
            return self.set_init_state(np.zeros(1)), 0.0, False, {}

    env = _RecordingEnv()
    runtime = worker.TaskRuntime(task_id=0, task_description="task", initial_states=np.zeros((1, 1)), env=env)
    queue = worker.PolicyActionQueue(socket_path=worker.Path("/unused.sock"))

    success, steps, _elapsed_s, _frames = worker.run_episode(
        runtime,
        queue,
        0,
        max_steps=2,
        settle_steps=1,
        save_frames=False,
    )
    assert (success, steps) == (False, 2)
    policy_actions = received[1:]
    assert len(policy_actions) == 2
    for actual, expected in zip(policy_actions, expected_actions, strict=True):
        assert actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()
