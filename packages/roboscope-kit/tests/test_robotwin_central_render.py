# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Simulator-free checks for RoboTwin central rendering (``render_mode: central``)."""

from __future__ import annotations

import os
import signal
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import roboscope_kit
from roboscope_kit.runtime.benchmark import orchestrator
from roboscope_kit.runtime.benchmark.adapters import WorkerContext
from roboscope_kit.runtime.benchmark.orchestrator import ParallelBenchmarkRuntime, RuntimeConfig
from roboscope_kit.runtime.benchmark.schema import WorkItem
from roboscope_kit.runtime.benchmarks.robotwin import (
    ROBOTWIN_ALL_TASKS,
    RoboTwinBenchmarkAdapter,
    RoboTwinRuntimeConfig,
)
from roboscope_kit.runtime.benchmarks.robotwin.render_service import RoboTwinRenderServices
from roboscope_kit.runtime.benchmarks.robotwin.worker import (
    RENDER_SERVICE_LOST_PREFIX,
    _gpu_env,
    _run_task_single_process,
)

# Binds the socket like the real service, records its GPU visibility and removes the socket on SIGTERM.
FAKE_SERVICE = """
import argparse, os, signal, socket, sys, time
parser = argparse.ArgumentParser()
parser.add_argument("--socket")
parser.add_argument("--robotwin-root")
parser.add_argument("--parent-pid", type=int)
args = parser.parse_args()
print("CUDA_VISIBLE_DEVICES=" + os.environ["CUDA_VISIBLE_DEVICES"], flush=True)
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(args.socket)
server.listen(1)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
try:
    while True:
        time.sleep(0.05)
finally:
    os.unlink(args.socket)
"""


@pytest.fixture
def render_module(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    from benchmarks.robotwin import roboscope_robotwin_render

    return roboscope_robotwin_render


def _config(**overrides) -> RoboTwinRuntimeConfig:
    values = {
        "sdk_python": Path("/opt/kit/bin/python"),
        "benchmark_python": Path("/sim/robotwin/bin/python"),
        "robotwin_root": Path("/sim/robotwin"),
        "checkpoint_path": Path("/models/checkpoint"),
        "deploy_policy_path": Path("/sim/robotwin/deploy_policy.yml"),
        "launcher_path": Path("/sim/robotwin/launcher.py"),
        "suite": "demo_clean",
        "tasks": ROBOTWIN_ALL_TASKS[:1],
        "episodes_per_task": 1,
        "episode_shard_size": 1,
        "seed_cache_dir": Path("/sim/robotwin/seed-cache"),
        "render_mode": "central",
        "render_service_path": Path("/sim/robotwin/render.py"),
    }
    values.update(overrides)
    return RoboTwinRuntimeConfig(**values)


def _context(
    tmp_path: Path, *, representation: str = "robotwin.qpos-v1", image_sizes=None
) -> WorkerContext:
    return WorkerContext(
        worker_id=0,
        gpu_slot=0,
        gpu_device="0",
        replica_id=0,
        replica_port=16694,
        replica_socket=tmp_path / "replica.sock",
        queue_dir=tmp_path / "queue",
        state_dir=tmp_path / "state",
        output_dir=tmp_path / "out",
        execution_contract=roboscope_kit.PolicyExecutionContract(
            benchmark="robotwin",
            action_representation=representation,
            image_sizes=image_sizes or {},
        ),
    )


def _services(tmp_path: Path, services_per_gpu: int = 2) -> RoboTwinRenderServices:
    script = tmp_path / "fake_service.py"
    script.write_text(FAKE_SERVICE, encoding="utf-8")
    return RoboTwinRenderServices(
        python=Path(sys.executable),
        script=script,
        robotwin_root=tmp_path,
        services_per_gpu=services_per_gpu,
        log_dir=tmp_path / "logs",
        ready_timeout_s=30.0,
    )


def _wait_until(condition, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.05)


# --------------------------------------------------------------------------- configuration


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"render_mode": "remote"}, "native or central"),
        ({"render_services_per_gpu": 0}, "render_services_per_gpu"),
        ({"render_service_path": None}, "render_service_path"),
        ({"video_mode": "all"}, "no videos"),
        ({"seed_cache_dir": None}, "seed cache"),
    ),
)
def test_central_config_rejects_unsupported_settings(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**overrides)


def test_central_config_accepts_demo_randomized(tmp_path: Path) -> None:
    config = _config(suite="demo_randomized")
    assert config.suite == "demo_randomized"
    assert config.render_mode == "central"

    with pytest.raises(ValueError, match="seed cache"):
        _config(suite="demo_randomized", seed_cache_dir=None)
    with pytest.raises(ValueError, match="no videos"):
        _config(suite="demo_randomized", video_mode="all")

    adapter = RoboTwinBenchmarkAdapter(config)
    with pytest.raises(ValueError, match="qpos"):
        adapter.worker_process(_context(tmp_path, representation="robotwin.ee-compact-quat-v1"))
    assert adapter.render_services is None


def test_native_config_needs_none_of_the_central_settings() -> None:
    config = _config(
        render_mode="native",
        render_service_path=None,
        suite="demo_randomized",
        seed_cache_dir=None,
        video_mode="all",
    )

    assert config.render_mode == "native"


# --------------------------------------------------------------------------- Worker process


def test_central_worker_runs_without_a_gpu_and_with_its_service(tmp_path: Path) -> None:
    services = _services(tmp_path)
    adapter = RoboTwinBenchmarkAdapter(
        _config(
            benchmark_python=Path(sys.executable),
            robotwin_root=tmp_path,
            render_service_path=services.script,
        )
    )
    try:
        spec = adapter.worker_process(_context(tmp_path))
        socket = Path(spec.command[spec.command.index("--render-service") + 1])
        assert socket.exists()
        assert adapter.metadata()["render_mode"] == "central"
    finally:
        adapter.close()

    assert not socket.exists()
    assert _gpu_env(SimpleNamespace(gpu_id="0", render_service=socket)) == {
        "CUDA_VISIBLE_DEVICES": "",
        "ROBOTWIN_RENDER_SERVICE": str(socket),
    }
    assert _gpu_env(SimpleNamespace(gpu_id="3")) == {"CUDA_VISIBLE_DEVICES": "3"}


def test_central_worker_rejects_ee_actions(tmp_path: Path) -> None:
    adapter = RoboTwinBenchmarkAdapter(_config())

    with pytest.raises(ValueError, match="qpos"):
        adapter.worker_process(_context(tmp_path, representation="robotwin.ee-compact-quat-v1"))
    assert adapter.render_services is None


def test_native_worker_starts_no_service(tmp_path: Path) -> None:
    adapter = RoboTwinBenchmarkAdapter(_config(render_mode="native", render_service_path=None))

    spec = adapter.worker_process(_context(tmp_path))

    assert "--render-service" not in spec.command
    assert adapter.render_services is None
    adapter.close()


# --------------------------------------------------------------------------- render services


def test_services_spread_a_gpus_workers_and_keep_a_restarted_workers_service(tmp_path: Path) -> None:
    services = _services(tmp_path)
    gpu = "GPU-01234567-89ab-cdef-0123-456789abcdef/MIG-1"
    try:
        sockets = [services.socket_for(gpu, 0, worker_id) for worker_id in range(3)]
        other_gpu = services.socket_for("1", 1, 3)

        assert [socket.name for socket in sockets] == ["gpu0-0.sock", "gpu0-1.sock", "gpu0-0.sock"]
        assert other_gpu.name == "gpu1-0.sock"
        assert services.socket_for(gpu, 0, 1) == sockets[1]
        assert len(services.processes) == 3
        log = (tmp_path / "logs" / "gpu0-service-0-attempt-000.log").read_text(encoding="utf-8")
        assert f"CUDA_VISIBLE_DEVICES={gpu}" in log
    finally:
        services.close()

    assert services.processes == {}
    assert services.socket_dir is None
    assert not sockets[0].parent.exists()


def test_a_worker_restarted_after_its_service_exited_gets_a_new_service(tmp_path: Path) -> None:
    services = _services(tmp_path)
    try:
        socket = services.socket_for("0", 0, 0)
        first = services.processes[(0, 0)]
        os.kill(first.pid, signal.SIGKILL)
        first.wait(timeout=10)

        assert services.socket_for("0", 0, 0) == socket
        second = services.processes[(0, 0)]
        assert second.pid != first.pid and second.poll() is None
        assert (tmp_path / "logs" / "gpu0-service-0-attempt-001.log").exists()

        # A service that removed its socket is shutting down and is replaced as well.
        socket.unlink()
        services.socket_for("0", 0, 0)
        assert services.processes[(0, 0)].pid != second.pid
        assert second.poll() is not None
    finally:
        services.close()


def test_a_service_that_never_binds_fails_its_worker_start(tmp_path: Path) -> None:
    services = _services(tmp_path)
    services.script.write_text("print('no renderer')\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="did not start:\nno renderer"):
        services.socket_for("0", 0, 0)
    services.close()


# --------------------------------------------------------------------------- lost service


def _lost_service_item() -> WorkItem:
    return WorkItem(
        ordinal=0,
        item_id="demo_clean-adjust_bottle-episodes-0000-0002",
        group_id="demo_clean-adjust_bottle-episodes-0000-0002",
        payload={
            "task": "adjust_bottle",
            "suite": "demo_clean",
            "seed": 0,
            "episode_start": 0,
            "episodes": 2,
            "total_episodes": 2,
        },
        expected_results=2,
    )


def _launcher_args(tmp_path: Path, launcher_source: str) -> SimpleNamespace:
    launcher = tmp_path / "launcher.py"
    launcher.write_text(launcher_source, encoding="utf-8")
    deploy_policy = tmp_path / "deploy_policy.yml"
    deploy_policy.write_text("policy_name: model2robotwin_interface\n", encoding="utf-8")
    return SimpleNamespace(
        worker_id=0,
        gpu_id="0",
        policy_socket=tmp_path / "policy.sock",
        robotwin_dir=tmp_path,
        robotwin_python=Path(sys.executable),
        checkpoint_path=tmp_path / "checkpoint",
        deploy_policy=deploy_policy,
        launcher=launcher,
        queue_dir=tmp_path / "queue",
        output_dir=tmp_path / "out",
        disable_video=True,
        seed_cache_dir=None,
        render_service=tmp_path / "render.sock",
    )


def test_a_lost_render_service_ends_the_worker_instead_of_failing_episodes(
    tmp_path: Path, render_module
) -> None:
    args = _launcher_args(
        tmp_path,
        "import json\n"
        f"print({render_module.SERVICE_LOST_MARKER!r}, json.dumps({{'detail': 'connection closed'}}))\n"
        "raise SystemExit(1)\n",
    )

    with pytest.raises(RuntimeError, match="Render service lost:\n" + RENDER_SERVICE_LOST_PREFIX):
        _run_task_single_process(args, _lost_service_item())


def test_an_ordinary_evaluator_failure_still_records_failed_episodes(tmp_path: Path) -> None:
    args = _launcher_args(tmp_path, "raise SystemExit(1)\n")

    result = _run_task_single_process(args, _lost_service_item())

    assert [record.success for record in result.records] == [False, False]


def test_the_client_reports_a_missing_service_on_stdout(tmp_path: Path, render_module, capsys) -> None:
    with pytest.raises(render_module.RenderServiceLost, match="cannot connect"):
        render_module.RenderClient(str(tmp_path / "missing.sock"), timeout_s=0.2)

    assert capsys.readouterr().out.startswith(RENDER_SERVICE_LOST_PREFIX + " ")


# --------------------------------------------------------------------------- runtime close hook


class _ClosingBenchmark:
    def __init__(self) -> None:
        self.closed = 0

    @staticmethod
    def work_items():
        return [WorkItem(ordinal=0, item_id="item", group_id="item", payload={}, expected_results=1)]

    @staticmethod
    def metadata():
        return {}

    def close(self) -> None:
        self.closed += 1


def test_the_runtime_closes_the_benchmark_when_a_pass_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Sampler:
        def __init__(self, **_kwargs) -> None:
            pass

        def start(self) -> None:
            pass

        @staticmethod
        def stop() -> list:
            return []

    monkeypatch.setattr(orchestrator, "GpuSampler", Sampler)
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.config = RuntimeConfig(output_dir=tmp_path, gpu_devices=("0",), replicas=1, concurrency=1)
    runtime.benchmark = _ClosingBenchmark()
    runtime.state_dir = tmp_path / "state"
    runtime.queue = SimpleNamespace(initialize=lambda items: None, request_stop=lambda: None)
    runtime.server_pool = SimpleNamespace(
        contexts={},
        scale=lambda replicas, ready_timeout_s=None: None,
        ensure_healthy=lambda ready_timeout_s=None: [],
        maximum_workers_per_replica=lambda: None,
    )
    contract = SimpleNamespace(to_dict=lambda: {})
    runtime.inference = SimpleNamespace(execution_contract=lambda: contract, metadata=lambda: {})
    runtime._select_shard = lambda items: None
    runtime._clear_worker_state = lambda: None
    runtime._inference_metric_offsets = lambda: {}
    runtime._stop_workers = lambda: None
    runtime._stop_owned_server_pool = lambda: None

    def fail_to_start(count: int) -> None:
        raise RuntimeError("worker start failed")

    runtime._start_workers = fail_to_start

    with pytest.raises(RuntimeError, match="worker start failed"):
        runtime.run_workers()
    assert runtime.benchmark.closed == 1


# --------------------------------------------------------------------------- recorded scene data


def test_recorders_keep_construction_writes_and_calls_in_order(render_module) -> None:
    material = render_module.Recorder(base_color=[1, 0, 0, 1])
    material.roughness = 0.5
    material.set_metallic(0.1)
    body = render_module.Recorder()
    body.attach(material)

    assert material._ops == [
        ("init", [], {"base_color": [1, 0, 0, 1]}),
        ("set", "roughness", 0.5),
        ("call", "set_metallic", [0.1], {}),
    ]
    assert material.roughness == 0.5
    assert material.get_metallic() == 0.1
    assert body.render_shapes == [material]


def test_recorded_values_round_trip_through_the_service_decoder(
    render_module, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Pose:
        def __init__(self, p=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0)) -> None:
            self.p, self.q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)

    built = []

    class RenderMaterial:
        def __init__(self, **kwargs) -> None:
            self.kwargs, self.calls = kwargs, []
            built.append(self)

        def set_metallic(self, value) -> None:
            self.calls.append(value)

    sapien = types.ModuleType("sapien")
    sapien.Pose = Pose
    sapien.render = SimpleNamespace(RenderMaterial=RenderMaterial)
    monkeypatch.setitem(sys.modules, "sapien", sapien)
    value = {
        "pose": Pose((1, 2, 3), (0, 1, 0, 0)),
        "array": np.arange(3, dtype=np.int32),
        "tuple": (1, "a"),
        "list": [np.float32(0.5), None, True],
    }
    realizer = render_module.Realizer()

    decoded = realizer.decode(render_module.encode(value))

    assert decoded["pose"].p.tolist() == [1, 2, 3] and decoded["pose"].q.tolist() == [0, 1, 0, 0]
    assert decoded["array"].dtype == np.int32 and decoded["array"].tolist() == [0, 1, 2]
    assert decoded["tuple"] == (1, "a") and decoded["list"] == [0.5, None, True]

    # Workers record with subclasses named after the sapien.render classes they replace.
    material = type("RenderMaterial", (render_module.Recorder,), {})(base_color=[1, 0, 0, 1])
    material.set_metallic(0.1)
    node = render_module.encode(material)
    first = realizer.decode(node)
    assert first.kwargs == {"base_color": [1, 0, 0, 1]} and first.calls == [0.1]
    assert realizer.decode(node) is first  # identical materials are built once
    realizer.cache.clear()
    assert realizer.decode(node) is not first
    with pytest.raises(TypeError, match="cannot record"):
        render_module.encode(object())


def test_state_digest_covers_entity_and_camera_poses(render_module) -> None:
    bodies = np.zeros((2, 7), dtype=np.float32)
    cameras = np.ones((3, 7), dtype=np.float32)
    digest = render_module.state_digest(bodies, cameras)

    assert render_module.state_digest(bodies.copy(), cameras.copy()) == digest
    moved = bodies.copy()
    moved[1, 2] = 1e-3
    assert render_module.state_digest(moved, cameras) != digest
    assert render_module.state_digest(bodies, cameras[:2]) != digest


def test_state_digest_covers_light_state(render_module) -> None:
    bodies = np.zeros((2, 7), dtype=np.float32)
    cameras = np.ones((3, 7), dtype=np.float32)
    ambient = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    lights = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32)
    base_no_lights = render_module.state_digest(bodies, cameras)
    digest = render_module.state_digest(bodies, cameras, ambient, lights)

    assert digest != base_no_lights
    assert render_module.state_digest(bodies, cameras, ambient.copy(), lights.copy()) == digest
    assert render_module.state_digest(bodies, cameras, ambient + np.float32(1e-3), lights) != digest
    moved_lights = lights.copy()
    moved_lights[1, 0] = np.float32(0.41)
    assert render_module.state_digest(bodies, cameras, ambient, moved_lights) != digest
    assert render_module.state_digest(bodies, cameras, ambient, lights[:1]) != digest


def _fake_sapien_for_recorders():
    class Pose:
        def __init__(self, p=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0)) -> None:
            self.p, self.q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)

    class Entity:
        def add_component(self, component):
            return self

    class Scene:
        def add_entity(self, entity):
            return entity

        def remove_entity(self, entity):
            return None

        def set_ambient_light(self, color):
            return None

        def add_directional_light(self, direction, color, shadow=False):
            return None

        def add_point_light(self, position, color, shadow=False):
            return None

        def add_spot_light(self, position, direction, inner_fov, outer_fov, color, shadow=False):
            return None

        def add_area_light_for_ray_tracing(self, pose, color, half_width, half_height):
            return None

        def update_render(self):
            return None

    sapien = types.ModuleType("sapien")
    sapien.Pose = Pose
    sapien.Entity = Entity
    sapien.Scene = Scene
    sapien.render = types.SimpleNamespace()
    sapien.pysapien = types.SimpleNamespace(render=types.SimpleNamespace())
    return sapien


def test_recorded_lights_and_ambient_light_track_float32_updates(
    render_module, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sapien = _fake_sapien_for_recorders()
    monkeypatch.setitem(sys.modules, "sapien", sapien)
    render_module.install_recorders()

    scene = sapien.Scene()
    initial_ambient, initial_colors = render_module.light_state(scene)
    assert initial_ambient.dtype == np.float32 and initial_ambient.tolist() == [0.0, 0.0, 0.0]
    assert initial_colors.shape == (0, 3) and initial_colors.dtype == np.float32

    scene.set_ambient_light([0.5, 0.25, 0.75])
    dl = scene.add_directional_light([0, 0.5, -1], [0.1, 0.2, 0.3], shadow=True)
    pl = scene.add_point_light([1, 0, 1.8], color=[0.4, 0.5, 0.6], shadow=True)
    sl = scene.add_spot_light([0, 0, 1], [0, 0, -1], 0.3, 0.6, [0.7, 0.8, 0.9])
    al = scene.add_area_light_for_ray_tracing(sapien.Pose(), [0.2, 0.4, 0.6], 0.5, 0.5)

    # Reading ambient_light returns a defensive float32 copy.
    ambient_copy = scene.ambient_light
    assert ambient_copy.dtype == np.float32
    np.testing.assert_array_equal(ambient_copy, np.array([0.5, 0.25, 0.75], dtype=np.float32))
    ambient_copy[0] = 0.0
    assert scene.ambient_light[0] == np.float32(0.5)

    # Setup events are frozen on send; subsequent light color updates stay local.
    spec = render_module.scene_events(scene)
    assert len(spec["events"]) == 5

    dl.set_color([0.123456789, 0.2, 0.3])
    pl.color = [0.987654321, 0.5, 0.6]
    sl.set_color([0.0, 1.0, 0.0])
    al.set_color([1.0, 0.0, 1.0])
    scene.ambient_light = np.array([0.2, 0.3, 0.4], dtype=np.float64)
    assert len(spec["events"]) == 5  # no extra setup events recorded after send

    ambient, colors = render_module.light_state(scene)
    np.testing.assert_array_equal(ambient, np.array([0.2, 0.3, 0.4], dtype=np.float32))
    np.testing.assert_array_equal(dl.get_color(), np.array([0.123456789, 0.2, 0.3], dtype=np.float32))
    np.testing.assert_array_equal(pl.color, np.array([0.987654321, 0.5, 0.6], dtype=np.float32))
    assert colors.shape == (4, 3) and colors.dtype == np.float32
    np.testing.assert_array_equal(colors[2], np.array([0.0, 1.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(colors[3], np.array([1.0, 0.0, 1.0], dtype=np.float32))

    # Unsupported post-setup mutations and creating lights after send remain rejected.
    with pytest.raises(RuntimeError, match="does not support changing a add_point_light"):
        pl.set_pose(sapien.Pose())
    with pytest.raises(RuntimeError, match="does not support add_point_light after scene setup"):
        scene.add_point_light([0, 0, 1], [1, 1, 1])


def test_crazy_random_light_update_matches_native_rng_and_ambient_walk(
    render_module, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sapien = _fake_sapien_for_recorders()
    monkeypatch.setitem(sys.modules, "sapien", sapien)
    render_module.install_recorders()

    class NativeLight:
        def __init__(self, color) -> None:
            self.color = np.asarray(color, dtype=np.float32).reshape(3)

        def set_color(self, color) -> None:
            self.color = np.asarray(color, dtype=np.float32).reshape(3)

    class NativeScene:
        def __init__(self) -> None:
            self._ambient = np.zeros(3, dtype=np.float32)

        @property
        def ambient_light(self):
            return self._ambient.copy()

        def set_ambient_light(self, color) -> None:
            self._ambient = np.asarray(color, dtype=np.float32).reshape(3)

    def run_update_loop(scene, point_lights, direction_lights, seed):
        np.random.seed(seed)
        for _ in range(100):
            for light in point_lights:
                light.set_color([np.random.rand(), np.random.rand(), np.random.rand()])
            for light in direction_lights:
                light.set_color([np.random.rand(), np.random.rand(), np.random.rand()])
            now_ambient_light = scene.ambient_light
            now_ambient_light = np.clip(np.array(now_ambient_light) + np.random.rand(3) * 0.2 - 0.1, 0, 1)
            scene.set_ambient_light(now_ambient_light)
        return np.random.rand(4)

    native_scene = NativeScene()
    native_scene.set_ambient_light([0.5, 0.5, 0.5])
    native_dir = [NativeLight([0.5, 0.5, 0.5])]
    native_pts = [NativeLight([1, 1, 1]), NativeLight([1, 1, 1])]
    native_tail = run_update_loop(native_scene, native_pts, native_dir, seed=100019)

    cpu_scene = sapien.Scene()
    cpu_scene.set_ambient_light([0.5, 0.5, 0.5])
    cpu_dir = [cpu_scene.add_directional_light([0, 0.5, -1], [0.5, 0.5, 0.5], shadow=True)]
    cpu_pts = [
        cpu_scene.add_point_light([1, 0, 1.8], [1, 1, 1], shadow=True),
        cpu_scene.add_point_light([-1, 0, 1.8], [1, 1, 1], shadow=True),
    ]
    render_module.scene_events(cpu_scene)
    cpu_tail = run_update_loop(cpu_scene, cpu_pts, cpu_dir, seed=100019)

    ambient, colors = render_module.light_state(cpu_scene)
    np.testing.assert_array_equal(cpu_tail, native_tail)
    np.testing.assert_array_equal(ambient, native_scene.ambient_light)
    expected_colors = np.stack([native_dir[0].color, native_pts[0].color, native_pts[1].color])
    np.testing.assert_array_equal(colors, expected_colors)


def test_episode_scene_replays_per_frame_light_updates(
    render_module, monkeypatch: pytest.MonkeyPatch,
) -> None:
    events_log = []

    class FakeLight:
        def __init__(self, kind, color) -> None:
            self.kind = kind
            self.color = np.asarray(color, dtype=np.float32).reshape(3)
            self.calls = []

        def set_color(self, color) -> None:
            arr = np.asarray(color, dtype=np.float32).reshape(3)
            self.color = arr
            self.calls.append(arr.copy())
            events_log.append(("set_color", self.kind, arr.tolist()))

    class FakeScene:
        def __init__(self, systems) -> None:
            self.ambient_calls = []
            self.lights = []

        def set_ambient_light(self, color) -> None:
            arr = np.asarray(color, dtype=np.float32).reshape(3)
            self.ambient_calls.append(arr.copy())
            events_log.append(("set_ambient_light", arr.tolist()))

        def add_directional_light(self, direction, color, shadow=False):
            light = FakeLight("directional", color)
            self.lights.append(light)
            return light

        def add_point_light(self, position, color, shadow=False):
            light = FakeLight("point", color)
            self.lights.append(light)
            return light

        def add_camera(self, name, **kwargs):
            return SimpleNamespace(entity=SimpleNamespace(pose=None), **kwargs)

        def update_render(self) -> None:
            events_log.append(("update_render",))

    class FakeCamera:
        collect_wrist_camera = True

        def __init__(self, **kwargs) -> None:
            pass

        def load_camera(self, scene) -> None:
            self.left_camera = scene.add_camera("left_camera", width=320, height=240)
            self.right_camera = scene.add_camera("right_camera", width=320, height=240)
            self.static_camera_name = ["head_camera"]
            self.static_camera_list = [scene.add_camera("head_camera", width=320, height=240)]

        def update_picture(self) -> None:
            events_log.append(("update_picture",))

        def get_rgb(self):
            img = np.zeros((240, 320, 3), dtype=np.uint8)
            return {name: {"rgb": img} for name in ("head_camera", "left_camera", "right_camera")}

        def get_config(self):
            return dict.fromkeys(("head_camera", "left_camera", "right_camera"), {})

    class Pose:
        def __init__(self, p=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0)) -> None:
            self.p, self.q = p, q

    sapien = types.ModuleType("sapien")
    sapien.Scene = FakeScene
    sapien.Pose = Pose
    sapien.render = SimpleNamespace(RenderSystem=object)
    monkeypatch.setitem(sys.modules, "sapien", sapien)
    camera_module = types.ModuleType("envs.camera.camera")
    camera_module.Camera = FakeCamera
    monkeypatch.setitem(sys.modules, "envs.camera.camera", camera_module)

    spec = {
        "events": [
            {"kind": "set_ambient_light", "args": [[0.5, 0.5, 0.5]], "kwargs": {"__dict__": []}},
            {"kind": "add_directional_light", "args": [[0, 0.5, -1], [0.2, 0.3, 0.4]],
             "kwargs": {"__dict__": [["shadow", True]]}},
            {"kind": "add_point_light", "args": [[1, 0, 1.8], [0.8, 0.9, 1.0]],
             "kwargs": {"__dict__": [["shadow", True]]}},
            {"kind": "cameras", "kwargs": {"__dict__": []}},
        ]
    }
    ep_scene = render_module.EpisodeScene(spec, render_module.Realizer())
    assert len(ep_scene.lights) == 2
    events_log.clear()

    empty_bodies = np.empty((0, 7), dtype=np.float32)
    cam_poses = np.zeros((3, 7), dtype=np.float32)
    init_ambient = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    init_colors = np.array([[0.2, 0.3, 0.4], [0.8, 0.9, 1.0]], dtype=np.float32)

    # Unchanged colors issue zero redundant set_ambient_light / set_color calls.
    ep_scene.render(empty_bodies, cam_poses, ambient_light=init_ambient, light_colors=init_colors)
    assert events_log == [("update_render",), ("update_picture",)]

    # Changed colors are applied before scene.update_render().
    events_log.clear()
    new_ambient = np.array([0.4, 0.5, 0.6], dtype=np.float32)
    new_colors = np.array([[0.9, 0.8, 0.7], [0.8, 0.9, 1.0]], dtype=np.float32)
    ep_scene.render(empty_bodies, cam_poses, ambient_light=new_ambient, light_colors=new_colors)
    assert events_log == [
        ("set_ambient_light", new_ambient.tolist()),
        ("set_color", "directional", new_colors[0].tolist()),
        ("update_render",),
        ("update_picture",),
    ]

    with pytest.raises(RuntimeError, match="does not match the episode scene"):
        ep_scene.render(empty_bodies, cam_poses, ambient_light=new_ambient, light_colors=new_colors[:1])

    ep_scene.close()
    assert ep_scene.lights == []


# --------------------------------------------------------------------------- negotiated camera sizes

CENTRAL_SIZES = {
    "render_mode": "central",
    "negotiated_camera_sizes": True,
    "negotiated_central_camera_sizes": True,
}
CAMERA_FEATURES = ("images.head", "images.left_wrist", "images.right_wrist")


def _negotiate_sizes(preferences, server_features=None):
    from roboscope_kit.benchmark_specs import benchmark_camera_support
    from roboscope_kit.image_sizes import camera_support_for_server

    spec = roboscope_kit.get_benchmark_spec("robotwin", "demo_clean")
    support = benchmark_camera_support(spec, CENTRAL_SIZES)
    if server_features is not None:
        support = camera_support_for_server(spec, support, server_features)
    capabilities = roboscope_kit.PolicyCapabilities(
        supported_benchmarks=("robotwin",), required_features=(), image_sizes=preferences,
    )
    return roboscope_kit.negotiate_policy_action_contract(
        spec, capabilities, camera_support=support,
    ).image_sizes


@pytest.mark.parametrize(("preferences", "expected"), [
    (None, {}),
    ([(240, 320)], {}),
    ([(224, 224)], dict.fromkeys(CAMERA_FEATURES, (224, 224))),
    ([(128, 160), "any"], dict.fromkeys(CAMERA_FEATURES, (128, 160))),
    ({"images.head": [(224, 224), "any"]}, {}),
    ({"images.head": [(224, 224), "any"], "images.left_wrist": [(128, 160), "any"],
      "images.right_wrist": [(224, 224), "any"]}, {}),
    ({"images.head": [(224, 224)], "images.left_wrist": [(128, 160), (224, 224)],
      "images.right_wrist": [(224, 224)]}, dict.fromkeys(CAMERA_FEATURES, (224, 224))),
    ([(2048, 2048), "any"], {}),
])
def test_central_cameras_negotiate_one_shared_size(preferences, expected) -> None:
    assert _negotiate_sizes(preferences) == expected


def test_central_incompatible_sizes_are_refused_during_negotiation() -> None:
    with pytest.raises(ValueError, match=r"size group 'robotwin.cameras'.*images.left_wrist not listed"):
        _negotiate_sizes({"images.head": [(224, 224)]})
    with pytest.raises(ValueError, match="no size is accepted by every camera"):
        _negotiate_sizes({"images.head": [(128, 160)], "images.left_wrist": [(224, 224)],
                          "images.right_wrist": [(224, 224)]})


def test_central_camera_ranges_need_shared_sizes_support_in_the_policy_server() -> None:
    from roboscope_kit.image_sizes import IMAGE_SIZE_FEATURES

    old_server = frozenset(IMAGE_SIZE_FEATURES) - {"shared_sizes"}
    assert _negotiate_sizes([(224, 224), "any"], old_server) == {}
    with pytest.raises(ValueError, match="renders only 240x320"):
        _negotiate_sizes([(224, 224)], old_server)


def test_central_worker_forwards_all_negotiated_camera_sizes(tmp_path: Path) -> None:
    services = _services(tmp_path)
    adapter = RoboTwinBenchmarkAdapter(_config(
        benchmark_python=Path(sys.executable), robotwin_root=tmp_path,
        render_service_path=services.script,
    ))
    try:
        spec = adapter.worker_process(_context(
            tmp_path, image_sizes=dict.fromkeys(CAMERA_FEATURES, (128, 160)),
        ))
        for flag in ("--head-size", "--left-wrist-size", "--right-wrist-size"):
            assert spec.command[spec.command.index(flag) + 1] == "128x160"
        assert "--render-service" in spec.command
    finally:
        adapter.close()


def test_central_worker_refuses_inconsistent_contract_before_starting_service(tmp_path: Path) -> None:
    adapter = RoboTwinBenchmarkAdapter(_config())
    with pytest.raises(ValueError, match="one image size for all three cameras"):
        adapter.worker_process(_context(tmp_path, image_sizes={"images.head": (224, 224)}))
    assert adapter.render_services is None


def test_episode_scene_uses_its_camera_event_sizes_and_resizes_shared_memory(
    render_module, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class Scene:
        def __init__(self, systems):
            pass

        def add_camera(self, name, **kwargs):
            calls.append((name, kwargs))
            return SimpleNamespace(entity=object(), **kwargs)

    class Camera:
        collect_wrist_camera = True

        def __init__(self, **kwargs):
            pass

        def load_camera(self, scene):
            self.left_camera = scene.add_camera(
                "left_camera", width=320, height=240, fovy=0.6, near=0.1, far=100,
            )
            self.right_camera = scene.add_camera(
                "right_camera", width=320, height=240, fovy=0.6, near=0.1, far=100,
            )
            self.static_camera_name = ["head_camera", "front_camera"]
            self.static_camera_list = [
                scene.add_camera(name, width=320, height=240, fovy=0.6, near=0.1, far=100)
                for name in self.static_camera_name
            ]

        def get_config(self):
            return dict.fromkeys([*self.static_camera_name, "left_camera", "right_camera"], {})

    sapien = types.ModuleType("sapien")
    sapien.Scene = Scene
    sapien.render = SimpleNamespace(RenderSystem=object)
    monkeypatch.setitem(sys.modules, "sapien", sapien)
    camera_module = types.ModuleType("envs.camera.camera")
    camera_module.Camera = Camera
    monkeypatch.setitem(sys.modules, "envs.camera.camera", camera_module)
    state = render_module._ClientState()
    realizer = render_module.Realizer()
    try:
        # Consecutive episodes may belong to different contracts; no service-global size is reused.
        for size in ((128, 160), (480, 640), (240, 320)):
            calls.clear()
            event = {"kind": "cameras", "kwargs": {"__dict__": []}}
            if size != (240, 320):
                event["sizes"] = dict.fromkeys(("head_camera", "left_camera", "right_camera"), size)
            scene = render_module.EpisodeScene({"events": [event]}, realizer)
            assert scene.image_shape == (3, *size, 3)
            state.allocate(scene.image_shape)
            assert state.images.shape == scene.image_shape
            for name, kwargs in calls:
                expected = (240, 320) if name == "front_camera" else size
                assert (kwargs.pop("height"), kwargs.pop("width")) == expected
                assert kwargs == {"fovy": 0.6, "near": 0.1, "far": 100}
            scene.close()
    finally:
        state.release()
