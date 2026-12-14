# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Simulator-free unit tests for the VLA-Arena benchmark integration."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roboscope_kit import (
    BenchmarkName,
    PolicyCapabilities,
    get_benchmark_spec,
    negotiate_policy_action_contract,
)
from roboscope_kit.runtime.benchmark.adapters import WorkerContext
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
from roboscope_kit.runtime.benchmark.orchestrator import aggregate_standard_results
from roboscope_kit.runtime.benchmark.registry import benchmark_factory
from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.shard_reduce import merge_shard_results
from roboscope_kit.runtime.benchmark.sharding import select_shard_items, shard_info
from roboscope_kit.runtime.benchmarks.vla_arena import (
    VLA_ARENA_SAFETY_SUITES,
    VLA_ARENA_SUITES,
    ArenaChunkCameraGate,
    VlaArenaBenchmarkAdapter,
    VlaArenaBenchmarkFactory,
    VlaArenaRuntimeConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _manifest():
    return load_benchmark_manifest(REPO_ROOT / "benchmarks" / "vla_arena" / "benchmark-manifest.json")


def test_vla_arena_suite_matrix_and_manifest_coverage() -> None:
    manifest = _manifest()
    assert len(VLA_ARENA_SUITES) == 11
    assert set(manifest.supported_suites[BenchmarkName.VLA_ARENA]) == set(VLA_ARENA_SUITES)
    total_tasks = sum(spec.num_tasks for spec in VLA_ARENA_SUITES.values())
    assert total_tasks == 170
    assert VLA_ARENA_SUITES["long_horizon"].num_tasks == 20
    assert VLA_ARENA_SUITES["long_horizon"].max_steps_for(0) == 300
    assert VLA_ARENA_SUITES["long_horizon"].max_steps_for(1) == 600
    assert VLA_ARENA_SUITES["long_horizon"].max_steps_for(2) == 600
    assert VLA_ARENA_SUITES["safety_static_obstacles"].max_steps_for(2) == 300
    assert {name for name, spec in VLA_ARENA_SUITES.items() if spec.safety_constrained} == set(
        VLA_ARENA_SAFETY_SUITES
    )


def test_vla_arena_spec_and_action_negotiation() -> None:
    spec = get_benchmark_spec(BenchmarkName.VLA_ARENA, "safety_static_obstacles")
    assert spec.protocol_version == "vla-arena-v1"
    assert spec.default_action_representation == "vla_arena.delta-eef-v1"
    assert spec.action.dimension == 7
    assert [f.name for f in spec.features] == [
        "images.primary",
        "images.wrist",
        "state.proprioception",
        "language.instruction",
    ]
    caps = PolicyCapabilities(
        supported_benchmarks=("vla_arena",),
        required_features=(),
        action_representations={"vla_arena": "vla_arena.absolute-eef-v1"},
    )
    contract = negotiate_policy_action_contract(spec, caps)
    assert contract.action_representation == "vla_arena.absolute-eef-v1"


def test_vla_arena_config_validation(tmp_path: Path) -> None:
    base = {
        "python": tmp_path / "python",
        "benchmark_root": tmp_path / "VLA-Arena",
        "suite": "safety_static_obstacles",
    }
    VlaArenaRuntimeConfig(**base)
    with pytest.raises(ValueError, match="unsupported VLA-Arena suite"):
        VlaArenaRuntimeConfig(**{**base, "suite": "unknown_suite"})
    with pytest.raises(ValueError, match="safety_cost_threshold"):
        VlaArenaRuntimeConfig(**{**base, "safety_cost_threshold": -1.0})
    with pytest.raises(ValueError, match="render backend"):
        VlaArenaRuntimeConfig(**{**base, "render_backend": "vulkan"})
    with pytest.raises(ValueError, match="chunk_camera_rendering"):
        VlaArenaRuntimeConfig(**{**base, "chunk_camera_rendering": "yes"})  # type: ignore[arg-type]


def test_vla_arena_factory_quick_test_and_worker_spec(tmp_path: Path) -> None:
    manifest = _manifest()
    factory = benchmark_factory(BenchmarkName.VLA_ARENA)
    assert isinstance(factory, VlaArenaBenchmarkFactory)
    req = BenchmarkRunRequest(
        benchmark=BenchmarkName.VLA_ARENA,
        suite="long_horizon",
        checkpoint_path=Path("/ckpt"),
        output_dir=tmp_path / "out",
        episodes=None,
        quick_test=True,
    )
    adapter = factory.create(req, manifest)
    items = adapter.work_items()
    assert len(items) == 1
    assert items[0].payload["task_key"] == "L0_t0"
    assert items[0].payload["num_trials"] == 1

    caps = PolicyCapabilities(("vla_arena",), ())
    contract = negotiate_policy_action_contract(get_benchmark_spec("vla_arena", "long_horizon"), caps)
    ctx = WorkerContext(
        worker_id=0,
        gpu_slot=0,
        gpu_device="0",
        replica_id=0,
        replica_port=0,
        replica_socket=tmp_path / "policy.sock",
        queue_dir=tmp_path / "q",
        state_dir=tmp_path / "state",
        output_dir=tmp_path / "out",
        execution_contract=contract,
    )
    proc = adapter.worker_process(ctx)
    assert "--chunk-camera-rendering" in proc.command
    assert proc.env["ROBOSCOPE_POLICY_ENCODING"] == "msgpack"


def test_arena_chunk_camera_gate_skips_unconsumed_and_restores() -> None:
    calls = {"agentview_image": 0, "robot0_eye_in_hand_image": 0}

    def make_sensor(name: str):
        def sensor(_obs_cache):
            calls[name] += 1
            return np.full((4, 4, 3), calls[name], dtype=np.uint8)

        return sensor

    obs_a = SimpleNamespace(_active=True, modality="image", _sensor=make_sensor("agentview_image"))
    obs_w = SimpleNamespace(_active=True, modality="image", _sensor=make_sensor("robot0_eye_in_hand_image"))
    orig_a, orig_w = obs_a._sensor, obs_w._sensor
    env = SimpleNamespace(
        env=SimpleNamespace(_observables={"agentview_image": obs_a, "robot0_eye_in_hand_image": obs_w})
    )
    init_obs = {
        "agentview_image": np.zeros((4, 4, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.zeros((4, 4, 3), dtype=np.uint8),
    }

    gate = ArenaChunkCameraGate()
    with gate.install(env, init_obs, enabled=True, verify_version=False):
        gate.required = False
        for _ in range(9):
            f_a = obs_a._sensor({})
            f_w = obs_w._sensor({})
            assert int(f_a[0, 0, 0]) == 0 and int(f_w[0, 0, 0]) == 0
        gate.required = True
        f_a = obs_a._sensor({})
        f_w = obs_w._sensor({})
        assert int(f_a[0, 0, 0]) == 1 and int(f_w[0, 0, 0]) == 1

    assert obs_a._sensor is orig_a and obs_w._sensor is orig_w
    assert gate.renders == 2
    assert gate.skipped == 18

    # Unsafe observable with active corruptor must be refused.
    bad_obs_a = SimpleNamespace(
        _active=True, modality="image", _sensor=orig_a, _corrupter=object()
    )
    bad_env = SimpleNamespace(
        env=SimpleNamespace(_observables={"agentview_image": bad_obs_a, "robot0_eye_in_hand_image": obs_w})
    )
    with pytest.raises(RuntimeError, match="corruptor"), gate.install(
        bad_env, init_obs, enabled=True, verify_version=False
    ):
        pass


def test_vla_arena_safety_gating_and_validation(tmp_path: Path) -> None:
    adapter = VlaArenaBenchmarkAdapter(
        VlaArenaRuntimeConfig(
            python=tmp_path / "python",
            benchmark_root=tmp_path / "VLA-Arena",
            suite="safety_static_obstacles",
            num_trials=2,
            task_keys=("L0_t0", "L1_t0"),
            safety_cost_threshold=10.0,
        )
    )
    valid = [
        WorkResult(
            "L0_t0-ep",
            "L0_t0",
            0,
            (
                EvaluationRecord("r0", True, 50, 0.5, {"env_success_raw": True, "cost": 4.0}),
                EvaluationRecord("r1", False, 60, 0.5, {"env_success_raw": True, "cost": 12.0}),
            ),
            {
                "task_key": "L0_t0",
                "task_description": "t0",
                "inference_wait_s": 0.2,
                "camera_renders": 10,
                "camera_renders_skipped": 90,
            },
        ),
        WorkResult(
            "L1_t0-ep",
            "L1_t0",
            0,
            (
                EvaluationRecord("r2", True, 40, 0.5, {"env_success_raw": True, "cost": 0.0}),
                EvaluationRecord("r3", True, 45, 0.5, {"env_success_raw": True, "cost": 10.0}),
            ),
            {
                "task_key": "L1_t0",
                "task_description": "t1",
                "inference_wait_s": 0.3,
                "camera_renders": 8,
                "camera_renders_skipped": 72,
            },
        ),
    ]
    agg = adapter.aggregate(valid)
    assert agg["levels"]["L0"]["success_rate"] == pytest.approx(0.5)
    assert agg["levels"]["L0"]["raw_success_rate"] == pytest.approx(1.0)
    assert agg["levels"]["L0"]["mean_cost"] == pytest.approx(8.0)
    assert agg["levels"]["L1"]["success_rate"] == pytest.approx(1.0)
    assert agg["suite_success_rate"] == pytest.approx(0.75)

    # Mismatched safety-gated success must raise ValueError.
    bad = [
        WorkResult(
            "L0_t0-ep",
            "L0_t0",
            0,
            (EvaluationRecord("r1", True, 60, 0.5, {"env_success_raw": True, "cost": 15.0}),),
            {"task_key": "L0_t0", "task_description": "t0"},
        )
    ]
    with pytest.raises(ValueError, match="safety-gated success mismatch"):
        adapter.aggregate(bad)


@pytest.mark.parametrize("shard_count", (1, 2, 3, 4))
def test_vla_arena_shard_reduce_matches_unsharded(tmp_path: Path, shard_count: int) -> None:
    adapter = VlaArenaBenchmarkAdapter(
        VlaArenaRuntimeConfig(
            python=tmp_path / "python",
            benchmark_root=tmp_path / "VLA-Arena",
            suite="safety_static_obstacles",
            num_trials=2,
            task_keys=("L0_t0", "L0_t1", "L1_t0", "L2_t0"),
            safety_cost_threshold=10.0,
        )
    )
    items = list(adapter.work_items())

    def run_one(item: WorkItem) -> WorkResult:
        tkey = item.payload["task_key"]
        ep = item.payload["start_episode"]
        raw_ok = (item.ordinal + ep) % 3 != 0
        cost = 12.0 if (item.ordinal % 4 == 1) else 2.5
        ok = raw_ok and cost <= 10.0
        rec = EvaluationRecord(
            f"{tkey}-ep{ep}",
            ok,
            steps=20,
            elapsed_s=0.25,
            metadata={"env_success_raw": raw_ok, "cost": cost},
        )
        return WorkResult(
            item.item_id,
            item.group_id,
            0,
            (rec,),
            {
                "task_key": tkey,
                "task_description": f"desc {tkey}",
                "inference_wait_s": 0.125,
                "camera_renders": 6,
                "camera_renders_skipped": 54,
            },
        )

    full_results = [run_one(it) for it in items]
    expected_official = adapter.aggregate(full_results)
    expected_standard = aggregate_standard_results(full_results, len(items))
    build = {"kit_version": "0.15.0b2", "manifest_sha256": "a" * 64}

    shard_docs = []
    for idx in range(shard_count):
        s_items = select_shard_items(items, idx, shard_count)
        s_res = [run_one(it) for it in s_items]
        shard_docs.append(
            {
                "sdk_version": 1,
                "shard": shard_info(idx, shard_count, len(items), 500, True, build),
                "benchmark": adapter.metadata(),
                "result": aggregate_standard_results(s_res, len(s_items)),
                "official_result": adapter.aggregate(s_res),
            }
        )

    merged = merge_shard_results(shard_docs)
    assert merged["official_result"] == expected_official
    assert merged["result"]["episodes"] == expected_standard["episodes"]
    assert merged["result"]["successes"] == expected_standard["successes"]
    assert merged["result"]["success_rate"] == pytest.approx(expected_standard["success_rate"])


def test_vla_arena_build_script_syntax_and_manifest_json() -> None:
    script = REPO_ROOT / "benchmarks" / "vla_arena" / "build-runtime.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    raw = json.loads((REPO_ROOT / "benchmarks" / "vla_arena" / "benchmark-manifest.json").read_text())
    assert raw["schema_version"] == 3
    assert raw["supported_benchmarks"] == ["vla_arena"]
