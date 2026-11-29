# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

import roboscope_kit
from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import WorkerContext
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmarks.evo_dexbench.adapter import (
    DEFAULT_MALLOC_ARENA_MAX,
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
from roboscope_kit.runtime.benchmarks.evo_dexbench.worker import TaskEnvironment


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


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        (None, DEFAULT_MALLOC_ARENA_MAX),
        ("", DEFAULT_MALLOC_ARENA_MAX),
        ("2", "2"),
    ],
)
def test_worker_process_sets_malloc_arena_max_and_respects_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env_value: str | None,
    expected: str,
) -> None:
    if env_value is None:
        monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    else:
        monkeypatch.setenv("MALLOC_ARENA_MAX", env_value)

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
        gpu_device="0",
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
    assert spec.env["MALLOC_ARENA_MAX"] == expected


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        (None, DEFAULT_MALLOC_ARENA_MAX),
        ("", DEFAULT_MALLOC_ARENA_MAX),
        ("2", "2"),
    ],
)
def test_self_test_sets_malloc_arena_max_and_respects_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env_value: str | None,
    expected: str,
) -> None:
    if env_value is None:
        monkeypatch.delenv("MALLOC_ARENA_MAX", raising=False)
    else:
        monkeypatch.setenv("MALLOC_ARENA_MAX", env_value)

    captured: dict[str, Any] = {}

    def _fake_run(cmd: tuple[str, ...], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    manifest = _manifest(tmp_path)
    result = EvoDexBenchBenchmarkFactory().self_test(manifest, tmp_path / "self-test-out")

    assert result["simulator_reset_render_tested"] is True
    assert captured["env"]["MALLOC_ARENA_MAX"] == expected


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
    assert all(call["build_lock_dir"] == expected_lock_dir for call in calls)
    assert closed == ["m01_v1", "m02_v1", "m04_v1"]
