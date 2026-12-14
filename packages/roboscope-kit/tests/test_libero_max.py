# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Simulator-free unit tests for the LIBERO-Max paired dynamic robustness integration."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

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
from roboscope_kit.runtime.benchmarks.libero_max import (
    LIBERO_MAX_BASE_SUITES,
    LIBERO_MAX_EVENTS,
    LIBERO_MAX_TRACKS,
    LiberoMaxBenchmarkAdapter,
    LiberoMaxBenchmarkFactory,
    LiberoMaxRuntimeConfig,
    case_source,
    load_track,
)
from roboscope_kit.runtime.benchmarks.libero_max import factory as libero_max_factory
from roboscope_kit.runtime.benchmarks.libero_max import protocol as libero_max_protocol

REPO_ROOT = Path(__file__).resolve().parents[3]


def _manifest():
    return load_benchmark_manifest(REPO_ROOT / "benchmarks" / "libero_max" / "benchmark-manifest.json")


def _synthetic_cases(n_per_event: int = 2) -> list[dict]:
    cases = []
    idx = 0
    for e_i, event in enumerate(LIBERO_MAX_EVENTS):
        for k in range(n_per_event):
            suite = LIBERO_MAX_BASE_SUITES[(e_i + k) % len(LIBERO_MAX_BASE_SUITES)]
            is_pro = (idx % 10) < 3
            cases.append(
                {
                    "case_id": f"{'pro' if is_pro else 'plus'}-{suite}-{event}-{idx:04d}",
                    "task_suite_name": suite,
                    "scenario": {"change_type": event, "scenario_id": f"sc-{idx}", "seed": idx},
                    "substrate_variant": (
                        {"benchmark": "LIBERO-PRO", "category": "object"} if is_pro else None
                    ),
                }
            )
            idx += 1
    return cases


def test_libero_max_spec_and_action_negotiation() -> None:
    spec = get_benchmark_spec(BenchmarkName.LIBERO_MAX, "max8000")
    assert spec.protocol_version == "libero-max-v1"
    assert spec.default_action_representation == "libero.delta-eef-v1"
    assert spec.action.dimension == 7
    caps = PolicyCapabilities(
        supported_benchmarks=("libero_max",),
        required_features=(),
        action_representations={"libero_max": "libero.absolute-eef-v1"},
    )
    contract = negotiate_policy_action_contract(spec, caps)
    assert contract.action_representation == "libero.absolute-eef-v1"


def test_libero_max_config_and_source_classification(tmp_path: Path) -> None:
    base = {
        "upstream_root": tmp_path / "LIBERO-MAX",
        "plus_python": tmp_path / "plus_py",
        "pro_python": tmp_path / "pro_py",
        "libero_plus_root": tmp_path / "LIBERO-plus",
        "libero_pro_root": tmp_path / "LIBERO-PRO",
        "suite": "max8000",
    }
    LiberoMaxRuntimeConfig(**base)
    with pytest.raises(ValueError, match="unsupported LIBERO-Max track"):
        LiberoMaxRuntimeConfig(**{**base, "suite": "unknown"})
    with pytest.raises(ValueError, match="render backend"):
        LiberoMaxRuntimeConfig(**{**base, "render_backend": "vulkan"})

    assert case_source({"substrate_variant": None}) == "plus"
    assert case_source({"substrate_variant": {"benchmark": "LIBERO-PRO"}}) == "pro"
    with pytest.raises(ValueError, match="unknown LIBERO-Max substrate_variant"):
        case_source({"substrate_variant": {"benchmark": "OTHER"}})


def test_libero_max_load_track_sha256_and_quota_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a miniature valid track of 80 cases (10 per event, 24 pro = 30%).
    cases = _synthetic_cases(n_per_event=10)
    assert len(cases) == 80
    rel = Path("benchmark/mini/mini.json")
    manifest_path = tmp_path / rel
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"cases": cases}).encode("utf-8")
    manifest_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()

    monkeypatch.setitem(
        libero_max_protocol.LIBERO_MAX_TRACKS,
        "mini",
        libero_max_protocol.LiberoMaxTrackSpec("mini", str(rel), 80, sha),
    )
    loaded = load_track(tmp_path, "mini")
    assert len(loaded) == 80

    # Tampered byte must fail SHA-256 check.
    manifest_path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_track(tmp_path, "mini")


def test_libero_max_factory_selection_and_worker_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = _synthetic_cases(n_per_event=2)
    monkeypatch.setattr(libero_max_factory, "load_cases", lambda _m, _s: list(cases))
    manifest = _manifest()
    factory = benchmark_factory(BenchmarkName.LIBERO_MAX)
    assert isinstance(factory, LiberoMaxBenchmarkFactory)

    req = BenchmarkRunRequest(
        benchmark=BenchmarkName.LIBERO_MAX,
        suite="lite",
        checkpoint_path=Path("/ckpt"),
        output_dir=tmp_path / "out",
        episodes=None,
        quick_test=True,
    )
    adapter = factory.create(req, manifest)
    assert len(adapter.work_items()) == 1
    assert adapter.metadata()["formal"] is False

    caps = PolicyCapabilities(("libero_max",), ())
    contract = negotiate_policy_action_contract(get_benchmark_spec("libero_max", "lite"), caps)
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
    assert "--plus-python" in proc.command and "--pro-python" in proc.command
    assert proc.env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"


def test_libero_max_paired_aggregation_and_strict_audit_rejection(tmp_path: Path) -> None:
    cases = _synthetic_cases(n_per_event=1)[:4]
    cfg = LiberoMaxRuntimeConfig(
        upstream_root=tmp_path / "LIBERO-MAX",
        plus_python=tmp_path / "plus_py",
        pro_python=tmp_path / "pro_py",
        libero_plus_root=tmp_path / "LIBERO-plus",
        libero_pro_root=tmp_path / "LIBERO-PRO",
        suite="lite",
    )
    adapter = LiberoMaxBenchmarkAdapter(cfg, cases)

    def mk_res(
        case: dict,
        base_ok: bool,
        dyn_ok: bool,
        *,
        audit_ok: bool = True,
        trig: bool = True,
    ) -> WorkResult:
        cid = case["case_id"]
        rec = EvaluationRecord(
            cid,
            dyn_ok,
            steps=100,
            elapsed_s=1.0,
            metadata={
                "case_id": cid,
                "source": case_source(case),
                "task_suite_name": case["task_suite_name"],
                "change_type": case["scenario"]["change_type"],
                "control_success": base_ok,
                "intervention_success": dyn_ok,
                "trigger_reached": trig,
                "response_query_reached": trig,
                "paired_audit_passed": audit_ok,
            },
        )
        return WorkResult(cid, case["scenario"]["change_type"], 0, (rec,), {})

    results = [
        mk_res(cases[0], True, True),
        mk_res(cases[1], True, False),
        mk_res(cases[2], False, False),
        mk_res(cases[3], True, False, trig=False),
    ]
    agg = adapter.aggregate(results)
    assert agg["cases"] == 4
    assert agg["base_success"] == 3
    assert agg["dynamic_success"] == 1
    assert agg["regressed"] == 2
    assert agg["base_sr"] == pytest.approx(0.75)
    assert agg["dynamic_sr"] == pytest.approx(0.25)
    assert agg["sr_drop_pp"] == pytest.approx(-50.0)
    assert agg["conditional_regression_rate"] == pytest.approx(2 / 3)
    assert agg["trigger_rate"] == pytest.approx(0.75)
    assert agg["formal"] is False

    # Failed paired audit must be rejected.
    bad = [mk_res(cases[0], True, True, audit_ok=False), *results[1:]]
    with pytest.raises(ValueError, match="paired audit"):
        adapter.aggregate(bad)

    # Incomplete coverage must be rejected.
    with pytest.raises(ValueError, match="incomplete LIBERO-Max workload"):
        adapter.aggregate(results[:-1])


@pytest.mark.parametrize("shard_count", (1, 2, 3, 4))
def test_libero_max_shard_reduce_matches_unsharded(tmp_path: Path, shard_count: int) -> None:
    cases = _synthetic_cases(n_per_event=2)
    cfg = LiberoMaxRuntimeConfig(
        upstream_root=tmp_path / "LIBERO-MAX",
        plus_python=tmp_path / "plus_py",
        pro_python=tmp_path / "pro_py",
        libero_plus_root=tmp_path / "LIBERO-plus",
        libero_pro_root=tmp_path / "LIBERO-PRO",
        suite="lite",
    )
    adapter = LiberoMaxBenchmarkAdapter(cfg, cases)
    items = list(adapter.work_items())

    def run_one(item: WorkItem) -> WorkResult:
        p = item.payload
        base_ok = item.ordinal % 3 != 0
        dyn_ok = base_ok and (item.ordinal % 2 == 0)
        trig = item.ordinal % 5 != 0
        resp = trig and (item.ordinal % 4 != 1)
        rec = EvaluationRecord(
            p["case_id"],
            dyn_ok,
            steps=40,
            elapsed_s=0.5,
            metadata={
                "case_id": p["case_id"],
                "source": p["source"],
                "task_suite_name": p["task_suite_name"],
                "change_type": p["change_type"],
                "control_success": base_ok,
                "intervention_success": dyn_ok,
                "trigger_reached": trig,
                "response_query_reached": resp,
                "paired_audit_passed": True,
            },
        )
        return WorkResult(item.item_id, item.group_id, 0, (rec,), {})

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
                "official_result": adapter.aggregate_partial(s_res),
            }
        )

    merged = merge_shard_results(shard_docs)
    assert merged["official_result"] == expected_official
    assert merged["result"]["episodes"] == expected_standard["episodes"]
    assert merged["result"]["successes"] == expected_standard["successes"]


def test_libero_max_build_script_syntax_and_manifest_json() -> None:
    script = REPO_ROOT / "benchmarks" / "libero_max" / "build-runtime.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    raw = json.loads((REPO_ROOT / "benchmarks" / "libero_max" / "benchmark-manifest.json").read_text())
    assert raw["schema_version"] == 3
    assert raw["supported_benchmarks"] == ["libero_max"]
    assert set(raw["supported_suites"]["libero_max"]) == set(LIBERO_MAX_TRACKS)
