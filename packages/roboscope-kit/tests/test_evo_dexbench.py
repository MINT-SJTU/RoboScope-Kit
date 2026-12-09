# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import subprocess
import sys
import types
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import roboscope_kit
from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import WorkerContext
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.vulkan import nvidia_vulkan_icd_env
from roboscope_kit.runtime.benchmarks.evo_dexbench.adapter import (
    EvoDexBenchBenchmarkAdapter,
    EvoDexBenchRuntimeConfig,
    asset_environment,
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
from roboscope_kit.runtime.benchmarks.evo_dexbench.worker import KitWaveSession, TaskEnvironment


def _manifest(tmp_path: Path) -> BenchmarkManifest:
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    evaluator = tmp_path / "Evo-DexBench" / "dex_benchmark" / "evaluation" / "protocol_parallel.py"
    evaluator.parent.mkdir(parents=True)
    evaluator.write_text("", encoding="utf-8")
    assets = tmp_path / "assets"
    assets.mkdir()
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
        defaults={"episodes": EPISODES_PER_TASK, "client_cpu_threads": 1},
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


def test_worker_process_leaves_upstream_defaults_alone(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Upstream CPUParallelEnv caps malloc arenas in its env workers itself, as in `dexbench evaluate`.
    monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    adapter = EvoDexBenchBenchmarkAdapter(
        EvoDexBenchRuntimeConfig(
            python=tmp_path / "python",
            benchmark_root=tmp_path / "Evo-DexBench",
            asset_root=tmp_path / "assets",
            suite="single_hand",
            tasks=("m01_v1",),
            episodes_per_task=NATIVE_ENVS,
        ),
    )
    context = WorkerContext(
        worker_id=0,
        gpu_slot=0,
        gpu_device="3",
        replica_id=0,
        replica_port=16694,
        replica_socket=tmp_path / "policy.sock",
        queue_dir=tmp_path / "queue",
        state_dir=tmp_path / "worker-state",
        output_dir=tmp_path / "output",
        execution_contract=roboscope_kit.PolicyExecutionContract(
            benchmark="evo_dexbench",
            action_representation=ACTION_REPRESENTATION,
        ),
    )
    spec = adapter.worker_process(context)
    assert spec.command[1:3] == ("-m", "roboscope_kit.runtime.benchmarks.evo_dexbench.worker")
    assert spec.command[spec.command.index("--worker-state-dir") + 1] == str(tmp_path / "worker-state")
    assets = asset_environment(tmp_path / "assets")
    assert spec.env["CUDA_VISIBLE_DEVICES"] == "3"
    assert spec.env.items() >= assets.items()
    assert spec.env["OMP_NUM_THREADS"] == "1"
    # Nothing else: no allocator or throughput switches of the Kit's own.
    assert set(spec.env) == {
        "PYTHONPATH", "CUDA_VISIBLE_DEVICES", *nvidia_vulkan_icd_env(benchmark="Evo-DexBench"), *assets,
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        "PYTHONDONTWRITEBYTECODE",
    }
    assert "render_mode" not in adapter.metadata()


@pytest.mark.parametrize("arena_max", [None, "2"])
def test_self_test_passes_the_asset_roots_and_the_callers_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arena_max: str | None,
) -> None:
    if arena_max is None:
        monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    else:
        monkeypatch.setenv("MALLOC_ARENA_MAX", arena_max)

    captured: dict[str, Any] = {}

    def _fake_run(cmd: tuple[str, ...], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    manifest = _manifest(tmp_path)
    result = EvoDexBenchBenchmarkFactory().self_test(manifest, tmp_path / "self-test-out")

    assert result["simulator_reset_render_tested"] is True
    assert captured["env"].items() >= asset_environment(tmp_path / "assets").items()
    # An explicit MALLOC_ARENA_MAX reaches upstream unchanged; otherwise upstream applies its own cap.
    assert captured["env"].get("MALLOC_ARENA_MAX") == arena_max


def test_task_environment_shares_build_lock_dir_across_workers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []
    closed: list[str] = []

    class _FakeCPUParallelEnv:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            calls.append(kwargs)

        def close(self) -> None:
            closed.append(self.kwargs["task_id"])

    fake_pkg = types.ModuleType("dex_benchmark")
    fake_eval = types.ModuleType("dex_benchmark.evaluation")
    fake_mod = types.ModuleType("dex_benchmark.evaluation.cpu_parallel")
    fake_mod.CPUParallelEnv = _FakeCPUParallelEnv  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dex_benchmark", fake_pkg)
    monkeypatch.setitem(sys.modules, "dex_benchmark.evaluation", fake_eval)
    monkeypatch.setitem(sys.modules, "dex_benchmark.evaluation.cpu_parallel", fake_mod)

    shared_state_dir = tmp_path / "worker-state"
    env_w0 = TaskEnvironment(
        argparse.Namespace(worker_id=0, worker_state_dir=shared_state_dir, worker_timeout=300.0),
    )
    env_w1 = TaskEnvironment(
        argparse.Namespace(worker_id=1, worker_state_dir=shared_state_dir, worker_timeout=300.0),
    )

    first, _ = env_w0.get(TASKS_BY_ID["m01_v1"], {"obs_mode": "rgb"})
    cached, elapsed = env_w0.get(TASKS_BY_ID["m01_v1"], {"obs_mode": "rgb"})
    assert cached is first
    assert elapsed == 0.0

    env_w1.get(TASKS_BY_ID["m04_v1"], {"obs_mode": "rgb"})
    env_w0.get(TASKS_BY_ID["m02_v1"], {"obs_mode": "rgb"})
    env_w0.close()
    env_w1.close()

    expected_lock_dir = shared_state_dir / "evodex-build-locks"
    assert [call["task_id"] for call in calls] == ["m01_v1", "m04_v1", "m02_v1"]
    # Only the lock directory differs from `dexbench evaluate`; upstream's other defaults apply.
    assert all(
        call == {
            "task_id": call["task_id"], "env_kwargs": {"obs_mode": "rgb"}, "num_envs": NATIVE_ENVS,
            "action_bounds_policy": ACTION_BOUNDS_POLICY, "worker_timeout": 300.0,
            "build_lock_dir": expected_lock_dir,
        }
        for call in calls
    )
    assert closed == ["m01_v1", "m02_v1", "m04_v1"]


class _FakeClient:
    def __init__(self, chunk_len: int = 2) -> None:
        self.chunk_len = chunk_len
        self.batches: list[tuple[Any, ...]] = []
        self.reset_ids: list[str] = []
        self.ended: list[str] = []

    def reset(self, context: Any) -> None:
        self.reset_ids.append(context.episode_id)

    def end_episode(self, episode_id: str) -> None:
        self.ended.append(episode_id)

    def act_batch(self, observations: tuple[Any, ...]) -> tuple[Any, ...]:
        self.batches.append(observations)
        return tuple(
            roboscope_kit.ActionChunk(np.full((self.chunk_len, 30), slot + 1, dtype=np.float32))
            for slot in range(len(observations))
        )


@pytest.fixture
def wave_session(monkeypatch: pytest.MonkeyPatch):
    fake_policy_api = types.ModuleType("dex_benchmark.policy_api")
    fake_features = types.ModuleType("dex_benchmark.policy_api.policy_features")
    fake_features.decode_semantic_action = (  # type: ignore[attr-defined]
        lambda arr, emb: {"right": {"arr": arr.copy()}}
    )
    monkeypatch.setitem(sys.modules, "dex_benchmark", types.ModuleType("dex_benchmark"))
    monkeypatch.setitem(sys.modules, "dex_benchmark.policy_api", fake_policy_api)
    monkeypatch.setitem(sys.modules, "dex_benchmark.policy_api.policy_features", fake_features)
    frames: list[str] = []

    def _fake_frame(model_input: Any, embodiment: str) -> dict[str, Any]:
        frames.append(model_input["slot"])
        return {"state": np.full((7,), model_input["value"], dtype=np.float32)}

    monkeypatch.setattr("roboscope_kit.runtime.benchmarks.evo_dexbench.worker.frame", _fake_frame)

    def make(chunk_len: int = 2) -> tuple[KitWaveSession, _FakeClient, list[str]]:
        task = TASKS_BY_ID["m04_v1"]
        client = _FakeClient(chunk_len)
        session = KitWaveSession(client, task)  # type: ignore[arg-type]
        session.begin([
            roboscope_kit.EpisodeContext(f"ep-{i}", task.task_id, {}) for i in range(NATIVE_ENVS)
        ])
        session.reset()
        return session, client, frames

    return make


def _inputs(value: float) -> list[dict[str, Any]]:
    return [{"slot": f"s{i}", "value": value, "instruction": "press slider"} for i in range(NATIVE_ENVS)]


def test_kit_wave_session_requests_every_slot_like_upstream_dp_session(wave_session) -> None:
    session, client, frames = wave_session(chunk_len=2)
    assert client.reset_ids == ["ep-0", "ep-1", "ep-2", "ep-3"]

    out0 = session.act_batch(_inputs(0.0))
    # Step 0: the first frame stands in for the missing previous one, for every slot.
    assert frames == ["s0", "s1", "s2", "s3"]
    assert [obs.episode_id for obs in client.batches[0]] == ["ep-0", "ep-1", "ep-2", "ep-3"]
    assert [obs.step for obs in client.batches[0]] == [0] * NATIVE_ENVS
    assert np.all(client.batches[0][0].features["state"] == 0.0)
    assert client.batches[0][0].features["state"].shape == (2, 7)
    assert client.batches[0][0].features["language.instruction"] == "press slider"
    assert [float(action["right"]["arr"][0]) for action in out0] == [1.0, 2.0, 3.0, 4.0]
    # One action left, fewer than the two frames the next request reads: render the next frame.
    assert session.capture_visual_observation_after_action() is True

    frames.clear()
    session.act_batch(_inputs(1.0))
    assert frames == ["s0", "s1", "s2", "s3"] and len(client.batches) == 1

    # Buffers empty: every slot is asked again, whether or not its episode has finished.
    frames.clear()
    out2 = session.act_batch(_inputs(2.0))
    assert frames == ["s0", "s1", "s2", "s3"]
    assert [obs.episode_id for obs in client.batches[1]] == ["ep-0", "ep-1", "ep-2", "ep-3"]
    assert [obs.step for obs in client.batches[1]] == [2] * NATIVE_ENVS
    assert client.batches[1][2].features["state"][:, 0].tolist() == [1.0, 2.0]
    assert [float(action["right"]["arr"][0]) for action in out2] == [1.0, 2.0, 3.0, 4.0]
    assert session.requests == 2

    session.end()
    assert client.ended == ["ep-0", "ep-1", "ep-2", "ep-3"]
    assert session.requires_control_period_tactile() is False


def test_kit_wave_session_skips_frames_the_next_request_does_not_read(wave_session) -> None:
    session, client, frames = wave_session(chunk_len=5)
    session.act_batch(_inputs(0.0))
    assert session.capture_visual_observation_after_action() is False
    assert session.capture_lowdim_observation_after_action() is False
    frames.clear()
    for value in (1.0, 2.0, 3.0):
        session.act_batch(_inputs(value))
    assert frames == []
    # One action left: the next two frames are the ones the next request reads.
    assert session.capture_observation_after_action() is True
    session.act_batch(_inputs(4.0))
    assert frames == ["s0", "s1", "s2", "s3"] and len(client.batches) == 1


def test_kit_wave_session_rejects_misaligned_chunks(wave_session) -> None:
    session, client, _ = wave_session(chunk_len=2)
    session.act_batch(_inputs(0.0))
    session.actions[1].append(np.zeros(30, dtype=np.float32))
    with pytest.raises(RuntimeError, match="misaligned"):
        session.act_batch(_inputs(1.0))
    with pytest.raises(RuntimeError, match="does not match the wave"):
        session.act_batch(_inputs(1.0)[:3])
    session.actions = [deque() for _ in range(NATIVE_ENVS)]

    def uneven(observations: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(
            roboscope_kit.ActionChunk(np.ones((2 + (slot == 0), 30), dtype=np.float32))
            for slot in range(len(observations))
        )

    client.act_batch = uneven  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="different lengths"):
        session.act_batch(_inputs(2.0))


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

        def predict_action(self, inputs: dict[str, Any]) -> dict[str, Any]:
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
