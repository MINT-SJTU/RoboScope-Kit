# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Simulator-free checks for Evo-DexBench central rendering (``render_mode: central``)."""

from __future__ import annotations

import os
import signal
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import roboscope_kit
from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import WorkerContext
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmarks.evo_dexbench import central_render
from roboscope_kit.runtime.benchmarks.evo_dexbench.adapter import (
    EvoDexBenchBenchmarkAdapter,
    EvoDexBenchRuntimeConfig,
)
from roboscope_kit.runtime.benchmarks.evo_dexbench.factory import EvoDexBenchBenchmarkFactory
from roboscope_kit.runtime.benchmarks.evo_dexbench.protocol import (
    ACTION_BOUNDS_POLICY,
    ACTION_REPRESENTATION,
    CONTROL_FREQ_HZ,
    EPISODES_PER_TASK,
    EVO_DEXBENCH_REVISION,
    NATIVE_ENVS,
    OBS_MODE,
    OBSERVATION_STEPS,
    PROTOCOL_VERSION,
    SIM_FREQ_HZ,
    TASKS_BY_ID,
)

FAKE_SERVICE_MODULE = """
import argparse, os, signal, socket, sys, time
parser = argparse.ArgumentParser()
parser.add_argument("--socket", required=True)
parser.add_argument("--parent-pid", type=int, default=0)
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
    if os.path.exists(args.socket):
        os.unlink(args.socket)
"""


def _config(tmp_path: Path, **overrides) -> EvoDexBenchRuntimeConfig:
    values = {
        "python": Path(sys.executable),
        "benchmark_root": tmp_path,
        "asset_root": tmp_path / "assets",
        "suite": "single_hand",
        "tasks": ("m04_v1",),
        "episodes_per_task": NATIVE_ENVS,
        "render_mode": "central",
        "render_services_per_gpu": 1,
    }
    values.update(overrides)
    return EvoDexBenchRuntimeConfig(**values)


def _context(tmp_path: Path, worker_id: int = 0, gpu_slot: int = 0, gpu_device: str = "0") -> WorkerContext:
    return WorkerContext(
        worker_id=worker_id,
        gpu_slot=gpu_slot,
        gpu_device=gpu_device,
        replica_id=0,
        replica_port=16694,
        replica_socket=tmp_path / "policy.sock",
        queue_dir=tmp_path / "queue",
        state_dir=tmp_path / "state",
        output_dir=tmp_path / "out",
        execution_contract=roboscope_kit.PolicyExecutionContract(
            benchmark="evo_dexbench",
            action_representation=ACTION_REPRESENTATION,
        ),
    )


def _manifest(tmp_path: Path, **defaults_overrides) -> BenchmarkManifest:
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    evaluator = tmp_path / "Evo-DexBench" / "dex_benchmark" / "evaluation" / "protocol_parallel.py"
    evaluator.parent.mkdir(parents=True, exist_ok=True)
    evaluator.write_text("", encoding="utf-8")
    assets = tmp_path / "assets"
    assets.mkdir(exist_ok=True)
    defaults = {"episodes": EPISODES_PER_TASK, "client_cpu_threads": 1, **defaults_overrides}
    return BenchmarkManifest(
        path=tmp_path / "benchmark-manifest.json",
        supported_benchmarks=(BenchmarkName.EVO_DEXBENCH,),
        protocol_versions={BenchmarkName.EVO_DEXBENCH: PROTOCOL_VERSION},
        supported_suites={BenchmarkName.EVO_DEXBENCH: ("single_hand", "bimanual")},
        runtime={
            "python": "env/bin/python",
            "benchmark_root": "Evo-DexBench",
            "asset_root": "assets",
        },
        defaults=defaults,
        benchmark_protocols={
            BenchmarkName.EVO_DEXBENCH: {
                "evo_dexbench_revision": EVO_DEXBENCH_REVISION,
                "native_envs": NATIVE_ENVS,
                "sim_freq_hz": SIM_FREQ_HZ,
                "control_freq_hz": CONTROL_FREQ_HZ,
                "obs_mode": OBS_MODE,
                "action_bounds_policy": ACTION_BOUNDS_POLICY,
                "observation_steps": OBSERVATION_STEPS,
                "action_representation": ACTION_REPRESENTATION,
                "episodes_per_task": EPISODES_PER_TASK,
                "task_horizons": {task_id: task.horizon for task_id, task in TASKS_BY_ID.items()},
            },
        },
    )


# --------------------------------------------------------------------------- configuration


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"render_mode": "remote"}, "native or central"),
        ({"render_services_per_gpu": 0}, "render_services_per_gpu"),
    ),
)
def test_central_config_rejects_invalid_render_settings(
    tmp_path: Path, overrides: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _config(tmp_path, **overrides)


def test_factory_reads_render_mode_from_manifest_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest

    monkeypatch.delenv("EVO_DEXBENCH_RENDER_MODE", raising=False)
    monkeypatch.delenv("EVO_DEXBENCH_RENDER_SERVICES_PER_GPU", raising=False)
    req = BenchmarkRunRequest(
        benchmark=BenchmarkName.EVO_DEXBENCH,
        suite="single_hand",
        checkpoint_path=tmp_path / "ckpt",
        output_dir=tmp_path / "out",
        quick_test=False,
        episodes=NATIVE_ENVS,
    )
    adapter = EvoDexBenchBenchmarkFactory().create(
        req, _manifest(tmp_path, render_mode="central", render_services_per_gpu=2)
    )
    assert adapter.config.render_mode == "central"
    assert adapter.config.render_services_per_gpu == 2
    assert adapter.metadata()["render_mode"] == "central"
    assert adapter.metadata()["render_services_per_gpu"] == 2

    monkeypatch.setenv("EVO_DEXBENCH_RENDER_MODE", "central")
    monkeypatch.setenv("EVO_DEXBENCH_RENDER_SERVICES_PER_GPU", "3")
    adapter_env = EvoDexBenchBenchmarkFactory().create(req, _manifest(tmp_path))
    assert adapter_env.config.render_mode == "central"
    assert adapter_env.config.render_services_per_gpu == 3


def test_native_worker_starts_no_render_service(tmp_path: Path) -> None:
    adapter = EvoDexBenchBenchmarkAdapter(_config(tmp_path, render_mode="native"))
    spec = adapter.worker_process(_context(tmp_path))
    assert "--render-service" not in spec.command
    assert spec.env["CUDA_VISIBLE_DEVICES"] == "0"
    assert adapter.render_services is None
    adapter.close()


# ---------------------------------------------------------------------- service lifecycle (POSIX AF_UNIX)


@pytest.mark.skipif(not hasattr(__import__("socket"), "AF_UNIX"), reason="AF_UNIX required")
def test_central_worker_and_service_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = tmp_path / "fake_pkg" / "roboscope_kit" / "runtime" / "benchmarks" / "evo_dexbench"
    pkg.mkdir(parents=True)
    for parent in (
        tmp_path / "fake_pkg" / "roboscope_kit",
        tmp_path / "fake_pkg" / "roboscope_kit" / "runtime",
        tmp_path / "fake_pkg" / "roboscope_kit" / "runtime" / "benchmarks",
        pkg,
    ):
        (parent / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "central_render.py").write_text(FAKE_SERVICE_MODULE, encoding="utf-8")

    monkeypatch.setattr(
        "roboscope_kit.runtime.benchmarks.evo_dexbench.render_service.kit_import_root",
        lambda: tmp_path / "fake_pkg",
    )

    adapter = EvoDexBenchBenchmarkAdapter(_config(tmp_path, render_mode="central", render_services_per_gpu=2))
    try:
        spec0 = adapter.worker_process(_context(tmp_path, worker_id=0, gpu_slot=0, gpu_device="0"))
        spec1 = adapter.worker_process(_context(tmp_path, worker_id=1, gpu_slot=0, gpu_device="0"))
        spec2 = adapter.worker_process(_context(tmp_path, worker_id=2, gpu_slot=0, gpu_device="0"))
        sock0 = Path(spec0.command[spec0.command.index("--render-service") + 1])
        sock1 = Path(spec1.command[spec1.command.index("--render-service") + 1])
        sock2 = Path(spec2.command[spec2.command.index("--render-service") + 1])
        assert sock0.exists() and sock1.exists()
        assert sock0 != sock1
        assert sock2 == sock0
        assert spec0.env["CUDA_VISIBLE_DEVICES"] == ""
        assert spec0.env["EVO_DEXBENCH_RENDER_SERVICE"] == str(sock0)
        assert adapter.render_services is not None
        first_proc = adapter.render_services.processes[(0, 0)]
        os.kill(first_proc.pid, signal.SIGKILL)
        first_proc.wait(timeout=10)
        # Next worker start transparently replaces the crashed service
        spec0_retry = adapter.worker_process(_context(tmp_path, worker_id=0, gpu_slot=0, gpu_device="0"))
        assert Path(spec0_retry.command[spec0_retry.command.index("--render-service") + 1]) == sock0
        assert adapter.render_services.processes[(0, 0)].pid != first_proc.pid
    finally:
        adapter.close()

    assert not sock0.exists()
    assert not sock1.exists()


# --------------------------------------------------------------------------- recorders, digest & realizer


def test_recorder_part_material_and_realizer_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    class Pose:
        def __init__(self, p=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0)) -> None:
            self.p = np.asarray(p, dtype=np.float64)
            self.q = np.asarray(q, dtype=np.float64)

    class Material:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.calls = []
            self.roughness = 0.5
            self.metallic = 0.0

        def set_base_color(self, color) -> None:
            self.calls.append(("color", list(color)))

        def set_base_color_texture(self, tex) -> None:
            self.calls.append(("tex", tex))

    class Part:
        def __init__(self) -> None:
            self.material = Material()

    class MeshShape:
        def __init__(self, *args, **kwargs) -> None:
            self.args = args
            self.kwargs = kwargs
            self.parts = [Part(), Part()]

    fake_sapien = types.ModuleType("sapien")
    fake_sapien.Pose = Pose  # type: ignore[attr-defined]
    fake_sapien.render = types.SimpleNamespace(  # type: ignore[attr-defined]
        RenderMaterial=Material,
        RenderShapeTriangleMesh=MeshShape,
    )
    monkeypatch.setitem(sys.modules, "sapien", fake_sapien)

    MeshRec = type("RenderShapeTriangleMesh", (central_render.Recorder,), {})
    MatRec = type("RenderMaterial", (central_render.Recorder,), {})

    verts = np.zeros((3, 3), dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.uint32)
    mat = MatRec(base_color=[0.5, 0.5, 0.5, 1.0])
    shape = MeshRec(vertices=verts, triangles=tris, material=mat)
    for part in shape.parts:
        part.material.set_base_color([0.12, 0.12, 0.12, 1.0])
        part.material.set_base_color_texture(None)
        part.material.roughness = 0.65

    encoded = central_render.encode(shape)
    digest1 = central_render.canonical_digest(encoded)
    assert digest1 == central_render.canonical_digest(central_render.encode(shape))

    realizer = central_render.Realizer()
    built = realizer.decode(encoded)
    assert isinstance(built, MeshShape)
    assert np.array_equal(built.kwargs["vertices"], verts)
    assert np.array_equal(built.kwargs["triangles"], tris)
    assert all(p.material.calls == [("color", [0.12, 0.12, 0.12, 1.0]), ("tex", None)] for p in built.parts)
    assert all(p.material.roughness == 0.65 for p in built.parts)
    # Identical materials are deduplicated in Realizer cache
    m_enc = central_render.encode(mat)
    assert realizer.decode(m_enc) is realizer.decode(m_enc)


def test_recorded_light_and_camera_dynamic_state(monkeypatch: pytest.MonkeyPatch) -> None:
    class Pose:
        def __init__(self, p=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0)) -> None:
            self.p = np.asarray(p, dtype=np.float32)
            self.q = np.asarray(q, dtype=np.float32)

        def __mul__(self, other):
            return Pose(self.p + other.p, self.q)

    fake_sapien = types.ModuleType("sapien")
    fake_sapien.Pose = Pose  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sapien", fake_sapien)

    light = central_render._RecordedSpotLight()
    light.inner_fov = 0.4
    light.outer_fov = 0.9
    light.color = [1.0, 0.5, 0.25]
    light.disable()
    static = light.encode_static()
    assert static["kind"] == "spot" and static["inner_fov"] == 0.4 and static["outer_fov"] == 0.9
    enabled, color, pose_arr = light.dynamic_state()
    assert enabled is False and color == (1.0, 0.5, 0.25) and pose_arr.shape == (7,)

    cam = central_render._RecordedCameraComponent(224, 224)
    cam.name = "scene-0_context_camera"
    cam.set_fovy(1.2, compute_x=True)
    cam.set_local_pose(Pose((1.0, 2.0, 3.0), (1.0, 0.0, 0.0, 0.0)))
    assert cam.get_intrinsic_matrix().shape == (3, 3)
    dstate = cam.dynamic_state()
    assert np.allclose(dstate[0][:3], [1.0, 2.0, 3.0]) and dstate[2] == pytest.approx(1.2)


def test_dp_policy_act_batch_groups_mixed_checkpoints_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    policy_dir = Path(__file__).parents[3] / "examples" / "evo_dexbench_dp"
    if not policy_dir.is_dir():
        pytest.skip("examples/evo_dexbench_dp not available in package-only test run")
    monkeypatch.syspath_prepend(str(policy_dir))
    import policy as dp_policy_mod

    monkeypatch.setattr(
        dp_policy_mod,
        "model_inputs",
        lambda obs, _meta: {"state": np.full((2, 4), float(obs.step), dtype=np.float32)},
    )

    class _FakeModel:
        def __init__(self, tag: float) -> None:
            self.tag = tag
            self.seen_batches: list[int] = []

        def predict_action(self, inputs: dict) -> dict:
            state = inputs["state"]
            b = state.shape[0]
            self.seen_batches.append(b)
            # Encode tag * 100 + step so we can assert exact order restoration
            vals = state[:, 0, 0] + self.tag * 100.0
            out = vals[:, None, None].expand(b, 8, 30).clone()
            return {"action": out}

    m_s1 = _FakeModel(1.0)
    m_s2 = _FakeModel(2.0)
    meta = {"observation_keys": ("state",), "available_action_steps": 8, "action_dim": 30}

    pol = dp_policy_mod.EvoDexBenchDiffusionPolicy()
    pol.device = torch.device("cpu")
    pol.execute_steps = 8
    pol.models = {"single1_core": (m_s1, meta), "single2_core": (m_s2, meta)}
    pol.tasks = {"ep-a": "m01_v1", "ep-b": "m06_v1", "ep-c": "m04_v1"}

    obs = (
        roboscope_kit.Observation("ep-a", 1, {}, 0.0),
        roboscope_kit.Observation("ep-b", 2, {}, 0.0),
        roboscope_kit.Observation("ep-c", 3, {}, 0.0),
    )
    chunks = pol.act_batch(obs)
    assert len(chunks) == 3
    assert m_s1.seen_batches == [2] and m_s2.seen_batches == [1]
    assert float(chunks[0].actions[0, 0]) == pytest.approx(101.0)
    assert float(chunks[1].actions[0, 0]) == pytest.approx(202.0)
    assert float(chunks[2].actions[0, 0]) == pytest.approx(103.0)
