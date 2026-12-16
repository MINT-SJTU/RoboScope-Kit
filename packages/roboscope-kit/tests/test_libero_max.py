# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Simulator-free unit tests for the LIBERO-Max paired dynamic robustness integration."""

from __future__ import annotations

import ast
import hashlib
import json
import re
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
from roboscope_kit.runtime.benchmarks.libero_max import adapter as libero_max_adapter
from roboscope_kit.runtime.benchmarks.libero_max import factory as libero_max_factory
from roboscope_kit.runtime.benchmarks.libero_max import protocol as libero_max_protocol
from roboscope_kit.runtime.benchmarks.libero_max import worker as libero_max_worker

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = REPO_ROOT / "benchmarks" / "libero_max"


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
        "upstream_checksums": tmp_path / "upstream-files.sha256",
        "plus_python": tmp_path / "plus_py",
        "pro_python": tmp_path / "pro_py",
        "libero_plus_root": tmp_path / "LIBERO-plus",
        "libero_pro_root": tmp_path / "LIBERO-PRO",
        "plus_config_dir": tmp_path / "config/libero-plus",
        "pro_config_dir": tmp_path / "config/libero-pro",
        "pro_data_root": tmp_path / "libero-pro-data",
        "pro_checksums": tmp_path / "pro-files.sha256",
        "suite": "max8000",
    }
    LiberoMaxRuntimeConfig(**base)
    with pytest.raises(ValueError, match="unsupported LIBERO-Max track"):
        LiberoMaxRuntimeConfig(**{**base, "suite": "unknown"})
    with pytest.raises(ValueError, match="render backend"):
        LiberoMaxRuntimeConfig(**{**base, "render_backend": "vulkan"})
    with pytest.raises(ValueError, match="query_interval"):
        LiberoMaxRuntimeConfig(**{**base, "query_interval": 0})
    with pytest.raises(ValueError, match="warmup"):
        LiberoMaxRuntimeConfig(**{**base, "settle_steps": 5})
    assert libero_max_adapter.env_resolution({}) == 256
    assert (
        libero_max_adapter.env_resolution({"images.primary": (360, 360), "images.wrist": (360, 360)}) == 360
    )
    with pytest.raises(ValueError, match="square"):
        libero_max_adapter.env_resolution({"images.primary": (224, 224)})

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

    caps = PolicyCapabilities(("libero_max",), (), supported_action_chunk_sizes=(16,))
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
    command = list(proc.command)
    for flag in (
        "--plus-python",
        "--pro-python",
        "--pro-data-root",
        "--pro-checksums",
        "--upstream-checksums",
    ):
        assert flag in command
    assert command[command.index("--query-interval") + 1] == "16"
    assert command[command.index("--settle-steps") + 1] == "10"
    assert command[command.index("--resolution") + 1] == "256"
    assert adapter.metadata()["query_interval"] == 16

    # Policies declaring a single native chunk length (e.g. X-VLA's 30) negotiate query_interval directly.
    adapter_xvla = factory.create(req, manifest)
    caps_xvla = PolicyCapabilities(("libero_max",), (), supported_action_chunk_sizes=(30,))
    contract_xvla = negotiate_policy_action_contract(get_benchmark_spec("libero_max", "lite"), caps_xvla)
    ctx_xvla = WorkerContext(
        worker_id=0,
        gpu_slot=0,
        gpu_device="0",
        replica_id=0,
        replica_port=0,
        replica_socket=tmp_path / "policy.sock",
        queue_dir=tmp_path / "q",
        state_dir=tmp_path / "state",
        output_dir=tmp_path / "out",
        execution_contract=contract_xvla,
    )
    proc_xvla = adapter_xvla.worker_process(ctx_xvla)
    cmd_xvla = list(proc_xvla.command)
    assert cmd_xvla[cmd_xvla.index("--query-interval") + 1] == "30"
    assert adapter_xvla.metadata()["query_interval"] == 30

    # Multi-length Policies prefer the manifest default when supported, otherwise the longest declared chunk.
    adapter_multi = factory.create(req, manifest)
    caps_multi = PolicyCapabilities(("libero_max",), (), supported_action_chunk_sizes=(8, 16, 32))
    contract_multi = negotiate_policy_action_contract(get_benchmark_spec("libero_max", "lite"), caps_multi)
    ctx_multi = WorkerContext(
        worker_id=0,
        gpu_slot=0,
        gpu_device="0",
        replica_id=0,
        replica_port=0,
        replica_socket=tmp_path / "policy.sock",
        queue_dir=tmp_path / "q",
        state_dir=tmp_path / "state",
        output_dir=tmp_path / "out",
        execution_contract=contract_multi,
    )
    cmd_multi = list(adapter_multi.worker_process(ctx_multi).command)
    assert cmd_multi[cmd_multi.index("--query-interval") + 1] == "16"

    env = libero_max_worker.substrate_environment(
        upstream_root=tmp_path / "LIBERO-MAX",
        source_root=tmp_path / "LIBERO-PRO",
        config_dir=tmp_path / "config/libero-pro",
        kit_root=tmp_path / "kit",
        base={"PYTHONPATH": "/elsewhere", "MUJOCO_GL": "egl"},
    )
    assert env["PYTHONPATH"].split(":")[:2] == [
        str(tmp_path / "LIBERO-MAX/scripts/libero_source_overlay"),
        str(tmp_path / "LIBERO-MAX/src"),
    ]
    assert "/elsewhere" not in env["PYTHONPATH"]
    assert env["LIBERO_SOURCE_PACKAGE_ROOT"] == str(tmp_path / "LIBERO-PRO/libero")
    assert env["LIBERO_CONFIG_PATH"] == str(tmp_path / "config/libero-pro")
    assert env["MUJOCO_GL"] == "egl"


def test_libero_max_paired_aggregation_and_strict_audit_rejection(tmp_path: Path) -> None:
    cases = _synthetic_cases(n_per_event=1)[:4]
    cfg = LiberoMaxRuntimeConfig(
        upstream_root=tmp_path / "LIBERO-MAX",
        upstream_checksums=tmp_path / "upstream-files.sha256",
        plus_python=tmp_path / "plus_py",
        pro_python=tmp_path / "pro_py",
        libero_plus_root=tmp_path / "LIBERO-plus",
        libero_pro_root=tmp_path / "LIBERO-PRO",
        plus_config_dir=tmp_path / "config/libero-plus",
        pro_config_dir=tmp_path / "config/libero-pro",
        pro_data_root=tmp_path / "libero-pro-data",
        pro_checksums=tmp_path / "pro-files.sha256",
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
                "query_interval": 16,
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
        upstream_checksums=tmp_path / "upstream-files.sha256",
        plus_python=tmp_path / "plus_py",
        pro_python=tmp_path / "pro_py",
        libero_plus_root=tmp_path / "LIBERO-plus",
        libero_pro_root=tmp_path / "LIBERO-PRO",
        plus_config_dir=tmp_path / "config/libero-plus",
        pro_config_dir=tmp_path / "config/libero-pro",
        pro_data_root=tmp_path / "libero-pro-data",
        pro_checksums=tmp_path / "pro-files.sha256",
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
                "query_interval": 16,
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


# ---------------------------------------------------------------------------------------------------------
# Consistency and drift gates: protocol.py is the source of every pinned value; the manifest, build script,
# documents and the committed checksum list must repeat it exactly.


def _script() -> str:
    return (BENCH_DIR / "build-runtime.sh").read_text()


def _script_var(name: str) -> str:
    match = re.search(rf'^{name}="?([^"\n]+)"?$', _script(), re.M)
    assert match is not None, name
    return match.group(1)


def _checksums() -> dict[str, str]:
    return libero_max_protocol.parse_upstream_checksums((BENCH_DIR / "upstream-files.sha256").read_text())


def test_libero_max_pins_agree_across_code_manifest_script_and_docs() -> None:
    raw = json.loads((BENCH_DIR / "benchmark-manifest.json").read_text())
    proto = raw["benchmark_protocols"]["libero_max"]
    commit = libero_max_protocol.LIBERO_MAX_UPSTREAM_COMMIT
    assert proto["upstream_commit"] == commit == _script_var("SOURCE_REF")
    assert proto["upstream_repo"] == libero_max_protocol.LIBERO_MAX_UPSTREAM_REPO
    assert proto["upstream_checksums_sha256"] == libero_max_protocol.LIBERO_MAX_UPSTREAM_CHECKSUMS_SHA256
    assert _script_var("UPSTREAM_SUMS_SHA256") == libero_max_protocol.LIBERO_MAX_UPSTREAM_CHECKSUMS_SHA256
    assert proto["upstream_checksums_files"] == libero_max_protocol.LIBERO_MAX_UPSTREAM_CHECKSUMS_FILES
    assert int(_script_var("UPSTREAM_SUMS_FILES")) == libero_max_protocol.LIBERO_MAX_UPSTREAM_CHECKSUMS_FILES
    assert raw["runtime"]["upstream_checksums"] == libero_max_protocol.LIBERO_MAX_UPSTREAM_CHECKSUMS
    assert proto["substrate_revisions"] == libero_max_protocol.LIBERO_MAX_SUBSTRATE_REVISIONS
    assert raw["supported_suites"]["libero_max"] == list(LIBERO_MAX_TRACKS)
    assert proto["events"] == list(LIBERO_MAX_EVENTS)
    assert proto["default_query_interval"] == libero_max_protocol.LIBERO_MAX_DEFAULT_QUERY_INTERVAL
    assert raw["defaults"]["query_interval"] == libero_max_protocol.LIBERO_MAX_DEFAULT_QUERY_INTERVAL
    assert (
        proto["warmup_steps"]
        == raw["defaults"]["settle_steps"]
        == libero_max_protocol.LIBERO_MAX_WARMUP_STEPS
    )
    assert proto["pro_dataset"] == {
        "repo": libero_max_protocol.LIBERO_MAX_PRO_DATASET,
        "revision": libero_max_protocol.LIBERO_MAX_PRO_DATASET_REVISION,
        "checksums_sha256": libero_max_protocol.LIBERO_MAX_PRO_CHECKSUMS_SHA256,
        "files": libero_max_protocol.LIBERO_MAX_PRO_CHECKSUMS_FILES,
    }
    assert raw["runtime"]["pro_checksums"] == libero_max_protocol.LIBERO_MAX_PRO_CHECKSUMS
    assert set(raw["runtime"]) == set(libero_max_factory.RUNTIME_PATHS)
    assert _script_var("PRO_SUMS_SHA256") == libero_max_protocol.LIBERO_MAX_PRO_CHECKSUMS_SHA256
    assert int(_script_var("PRO_SUMS_FILES")) == libero_max_protocol.LIBERO_MAX_PRO_CHECKSUMS_FILES
    assert _script_var("PRO_FILES_REVISION") == libero_max_protocol.LIBERO_MAX_PRO_DATASET_REVISION
    assert _script_var("PRO_REF") == libero_max_protocol.LIBERO_MAX_SUBSTRATE_REVISIONS["pro"]
    assert _script_var("PLUS_REF") == libero_max_protocol.LIBERO_MAX_SUBSTRATE_REVISIONS["plus"]
    plus_script = (REPO_ROOT / "benchmarks/libero_plus/build-runtime.sh").read_text()
    assert f'SOURCE_REF="{libero_max_protocol.LIBERO_MAX_SUBSTRATE_REVISIONS["plus"]}"' in plus_script
    assert proto["max_steps"] == libero_max_protocol.LIBERO_MAX_MAX_STEPS
    script_sha = {"max8000": _script_var("MAX8000_SHA256"), "lite": _script_var("LITE_SHA256")}
    checksums = _checksums()
    from roboscope_kit.runtime.benchmark.suite_sizes import SUITE_SIZES

    for name, spec in LIBERO_MAX_TRACKS.items():
        assert proto["tracks"][name] == {
            "manifest": spec.relative_path,
            "cases": spec.expected_cases,
            "sha256": spec.sha256,
        }
        assert script_sha[name] == spec.sha256
        assert checksums[spec.relative_path] == spec.sha256
        assert SUITE_SIZES[("libero_max", name)].fixed_total_records == spec.expected_cases
    for doc in (
        BENCH_DIR / "README.md",
        REPO_ROOT / "packages" / "roboscope-kit" / "LIBERO_MAX_EVALUATION_PROTOCOL.md",
    ):
        text = doc.read_text()
        assert commit in text, doc
        assert set(re.findall(r"\b[0-9a-f]{40}\b", text)) <= {
            commit,
            *libero_max_protocol.LIBERO_MAX_SUBSTRATE_REVISIONS.values(),
            libero_max_protocol.LIBERO_MAX_PRO_DATASET_REVISION,
        }, doc
        pinned = {spec.sha256 for spec in LIBERO_MAX_TRACKS.values()}
        pinned.add(libero_max_protocol.LIBERO_MAX_UPSTREAM_CHECKSUMS_SHA256)
        pinned.add(libero_max_protocol.LIBERO_MAX_PRO_CHECKSUMS_SHA256)
        assert set(re.findall(r"\b[0-9a-f]{64}\b", text)) <= pinned, doc
    protocol_doc = (
        REPO_ROOT / "packages" / "roboscope-kit" / "LIBERO_MAX_EVALUATION_PROTOCOL.md"
    ).read_text()
    assert libero_max_protocol.LIBERO_MAX_UPSTREAM_CHECKSUMS_SHA256 in protocol_doc
    for spec in LIBERO_MAX_TRACKS.values():
        assert spec.sha256 in protocol_doc
    for revision in libero_max_protocol.LIBERO_MAX_SUBSTRATE_REVISIONS.values():
        assert revision in protocol_doc
    assert libero_max_protocol.LIBERO_MAX_PRO_CHECKSUMS_SHA256 in protocol_doc
    assert libero_max_protocol.LIBERO_MAX_PRO_DATASET_REVISION in protocol_doc
    assert f"{libero_max_protocol.LIBERO_MAX_UPSTREAM_CHECKSUMS_FILES} upstream" in protocol_doc
    assert f"{libero_max_protocol.LIBERO_MAX_PRO_CHECKSUMS_FILES} BDDL" in protocol_doc
    assert f"query_interval = {libero_max_protocol.LIBERO_MAX_DEFAULT_QUERY_INTERVAL}" in protocol_doc


def test_libero_max_checksum_list_is_pinned_and_covers_the_protocol() -> None:
    raw = (BENCH_DIR / "upstream-files.sha256").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == libero_max_protocol.LIBERO_MAX_UPSTREAM_CHECKSUMS_SHA256
    entries = _checksums()
    assert len(entries) == libero_max_protocol.LIBERO_MAX_UPSTREAM_CHECKSUMS_FILES
    for required in (
        "benchmark/max8000/pro_source_lock.json",
        "scripts/setup_libero_pro_substrate.py",
        "src/libero_max/runtime.py",
        "src/libero_max/pro_runtime.py",
    ):
        assert required in entries


def test_libero_max_pro_dataset_list_is_pinned() -> None:
    raw = (BENCH_DIR / "pro-files.sha256").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == libero_max_protocol.LIBERO_MAX_PRO_CHECKSUMS_SHA256
    entries = libero_max_protocol.parse_upstream_checksums(raw.decode())
    assert len(entries) == libero_max_protocol.LIBERO_MAX_PRO_CHECKSUMS_FILES
    assert {path.split("/")[0] for path in entries} == set(libero_max_protocol.LIBERO_MAX_PRO_CHECKED_TREES)
    for path in entries:
        assert path.endswith((".bddl", ".init", ".pruned_init")), path


def test_libero_max_worker_imports_only_pinned_upstream_modules() -> None:
    """Every ``libero_max`` module the Worker imports must exist at the pinned upstream commit."""

    source = (
        REPO_ROOT / "packages/roboscope-kit/src/roboscope_kit/runtime/benchmarks/libero_max/worker.py"
    ).read_text()
    imported = {
        node.module
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "libero_max"
    }
    assert imported, "the Worker must run upstream LIBERO-MAX code"
    entries = _checksums()
    missing = sorted(
        module
        for module in imported
        if f"src/{module.replace('.', '/')}.py" not in entries
        and f"src/{module.replace('.', '/')}/__init__.py" not in entries
    )
    assert not missing, (
        f"modules absent from LIBERO-MAX {libero_max_protocol.LIBERO_MAX_UPSTREAM_COMMIT}: {missing}"
    )


def test_libero_max_upstream_tree_verification_rejects_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "LIBERO-MAX"
    files = {
        "benchmark/lite/x.json": b"{}",
        "src/libero_max/runtime.py": b"x = 1\n",
        "pyproject.toml": b"[p]",
    }
    for relative, data in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(data)
    listing = "".join(f"{hashlib.sha256(data).hexdigest()}  {rel}\n" for rel, data in sorted(files.items()))
    sums = tmp_path / "upstream-files.sha256"
    sums.write_text(listing)
    monkeypatch.setattr(
        libero_max_protocol,
        "LIBERO_MAX_UPSTREAM_CHECKSUMS_SHA256",
        hashlib.sha256(listing.encode()).hexdigest(),
    )
    monkeypatch.setattr(libero_max_protocol, "LIBERO_MAX_UPSTREAM_CHECKSUMS_FILES", len(files))
    monkeypatch.setattr(libero_max_protocol, "LIBERO_MAX_CHECKED_TREES", ("benchmark", "src/libero_max"))
    verify = libero_max_protocol.verify_upstream_tree
    assert verify(root, sums) == 3

    (root / "src/libero_max/events.py").write_text("def build_event_controller(): ...\n")
    with pytest.raises(RuntimeError, match="events.py \\(not in the pinned list\\)"):
        verify(root, sums)
    (root / "src/libero_max/events.py").unlink()

    (root / "src/libero_max/runtime.py").write_bytes(b"x = 2\n")
    with pytest.raises(RuntimeError, match="runtime.py"):
        verify(root, sums)
    (root / "src/libero_max/runtime.py").write_bytes(b"x = 1\n")

    sums.write_text(listing.replace("pyproject", "pyproject2"))
    with pytest.raises(RuntimeError, match="has SHA-256"):
        verify(root, sums)


def test_libero_max_substrate_revision_gate(tmp_path: Path) -> None:
    roots = {}
    for source in ("plus", "pro"):
        root = tmp_path / source
        root.mkdir()
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "x",
            ],
            check=True,
        )
        roots[source] = root
    with pytest.raises(RuntimeError, match="plus substrate"):
        libero_max_protocol.verify_substrate_revisions(roots)
    with pytest.raises(RuntimeError, match="unknown revision"):
        libero_max_protocol.verify_substrate_revisions({"pro": tmp_path / "missing"})


def test_libero_max_build_script_enforces_the_checksum_list() -> None:
    script = _script()
    assert 'sha256sum --check --quiet --strict "${UPSTREAM_SUMS}"' in script
    assert 'cp -- "${UPSTREAM_SUMS}" "${INSTALL_DIR}/upstream-files.sha256"' in script
    assert "--porcelain --untracked-files=no" in script


def test_libero_max_worker_hands_policies_upright_frames() -> None:
    import numpy as np

    from roboscope_kit.runtime.benchmarks.libero_max.worker import _policy_observation

    agent = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    wrist = agent[:, :, ::-1].copy()
    raw = {
        "agentview_image": agent,
        "robot0_eye_in_hand_image": wrist,
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.zeros(4),
        "robot0_gripper_qpos": np.zeros(2),
        "robot0_joint_pos": np.zeros(7),
    }
    features = _policy_observation("e", 0, raw, "pick").features
    # Same orientation as the shared LIBERO worker, so LIBERO Policies run unchanged.
    assert np.array_equal(features["images.primary"], agent[::-1, ::-1])
    assert np.array_equal(features["images.wrist"], wrist[::-1, ::-1])


def test_libero_max_camera_support_shares_square_size_group() -> None:
    from roboscope_kit.benchmark_specs import benchmark_camera_support

    spec = get_benchmark_spec(BenchmarkName.LIBERO_MAX, "lite")
    for backend in ("egl", "osmesa"):
        support = benchmark_camera_support(spec, {"render_backend": backend})
        assert support["images.primary"] == support["images.wrist"]
        assert support["images.primary"].square is True
        assert support["images.primary"].max_size == (256, 256)
        assert support["images.primary"].size_group == "libero_max"

    support = benchmark_camera_support(spec, {"render_backend": "egl"})
    caps_ok = PolicyCapabilities(("libero_max",), (), image_sizes=[(224, 224)])
    contract = negotiate_policy_action_contract(spec, caps_ok, camera_support=support)
    assert contract.image_sizes == {"images.primary": (224, 224), "images.wrist": (224, 224)}
    assert libero_max_adapter.env_resolution(contract.image_sizes) == 224

    for bad_sizes in (
        {"images.primary": [(224, 224)], "images.wrist": [(128, 128)]},
        [(240, 320)],
        [(360, 360)],
    ):
        caps_bad = PolicyCapabilities(("libero_max",), (), image_sizes=bad_sizes)
        with pytest.raises(ValueError):
            negotiate_policy_action_contract(spec, caps_bad, camera_support=support)


def test_libero_max_paired_counts_and_shard_reduce_reject_impossible_cells() -> None:
    # Exact 2x2 contingency table bounds: max(0, base - dyn) <= reg <= min(base, cases - dyn).
    with pytest.raises(ValueError, match="inconsistent LIBERO-Max cell counts"):
        libero_max_protocol.aggregate_paired_cells(
            {("plus", "libero_spatial", "camera_shift"): (1, 1, 1, 1, 1, 1)}, formal_target=800
        )
    with pytest.raises(ValueError, match="inconsistent LIBERO-Max cell counts"):
        libero_max_protocol.aggregate_paired_cells(
            {("plus", "libero_spatial", "camera_shift"): (1, 1, 0, 0, 1, 1)}, formal_target=800
        )
    with pytest.raises(ValueError, match="out-of-protocol"):
        libero_max_protocol.aggregate_paired_cells(
            {("unknown", "libero_spatial", "camera_shift"): (1, 1, 1, 0, 1, 1)}, formal_target=800
        )

    build = {"kit_version": "0.15.0b2", "manifest_sha256": "a" * 64}

    def make_shard(cell: dict, *, track: str = "lite", formal_target: int = 800, key: str | None = None):
        cell_key = key or f"{cell['source']}|{cell['task_suite_name']}|{cell['change_type']}"
        rec = EvaluationRecord("c0", bool(cell["dynamic_success"]), steps=10, elapsed_s=0.1, metadata={})
        res = WorkResult("c0", cell["change_type"], 0, (rec,), {})
        return {
            "sdk_version": 1,
            "shard": shard_info(0, 1, 1, 1, True, build),
            "benchmark": {"benchmark": "libero_max", "suite": track},
            "result": aggregate_standard_results([res], 1),
            "official_result": {
                "partial": True,
                "formal": False,
                "track": track,
                "expected_cases": 1,
                "formal_target": formal_target,
                "cells": {cell_key: cell},
            },
        }

    base_cell = {
        "source": "plus",
        "task_suite_name": "libero_spatial",
        "change_type": "camera_shift",
        "cases": 1,
        "base_success": 1,
        "dynamic_success": 1,
        "regressed": 1,
        "triggered": 1,
        "response_reached": 1,
    }
    with pytest.raises(ValueError, match="partial counts are inconsistent"):
        merge_shard_results([make_shard(base_cell)])

    valid_cell = {**base_cell, "regressed": 0}
    with pytest.raises(ValueError, match="formal_target"):
        merge_shard_results([make_shard(valid_cell, formal_target=1)])
    with pytest.raises(ValueError, match="cell key mismatch"):
        merge_shard_results([make_shard(valid_cell, key="wrong|key|here")])


def test_libero_max_substrate_child_cleanup_and_worker_revision_check() -> None:
    import io
    import sys

    # Non-JSON startup output must kill and reap the child process cleanly.
    child = libero_max_worker._SubstrateChild([sys.executable, "-c", "print('not-json')"], {})
    with pytest.raises(RuntimeError, match="failed to start"):
        child._start()

    # Timeout during close() must escalate to terminate -> kill -> wait and clear process handle.
    events: list[str] = []

    class FakeProc:
        def __init__(self) -> None:
            self.stdin = io.StringIO()
            self.waits = 0

        def poll(self):
            return None

        def wait(self, timeout=None):
            events.append(f"wait({timeout})")
            self.waits += 1
            if self.waits <= 2:
                raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0)
            return 0

        def terminate(self) -> None:
            events.append("terminate")

        def kill(self) -> None:
            events.append("kill")

    hanging = libero_max_worker._SubstrateChild(["fake"], {})
    hanging.process = FakeProc()  # type: ignore[assignment]
    hanging.close()
    assert hanging.process is None
    assert events == ["wait(60)", "terminate", "wait(10)", "kill", "wait(None)"]

    # Worker main() must enforce substrate revisions at startup alongside checksum lists.
    source = (
        REPO_ROOT / "packages/roboscope-kit/src/roboscope_kit/runtime/benchmarks/libero_max/worker.py"
    ).read_text()
    assert "verify_substrate_revisions(" in source


def test_libero_max_worker_main_runs_worker_loop_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from roboscope_kit.runtime.benchmark.queue import WorkQueue

    cases = _synthetic_cases(n_per_event=1)[:1]
    case = cases[0]
    cid = str(case["case_id"])
    source = case_source(case)
    queue_dir = tmp_path / "queue"
    state_dir = tmp_path / "state"
    queue = WorkQueue(queue_dir)
    item = WorkItem(
        item_id=cid,
        group_id=case["scenario"]["change_type"],
        ordinal=0,
        expected_results=1,
        payload={"case_id": cid},
    )
    queue.initialize([item])
    (queue_dir / "start").write_text("", encoding="utf-8")
    (queue_dir / "stop").write_text("", encoding="utf-8")

    closed: list[str] = []

    class FakeChild:
        def __init__(self, command: list[str], _env: dict[str, str]) -> None:
            self.command = command

        def run(self, run_case: dict, _case_dir: Path) -> dict:
            assert run_case["case_id"] == cid
            return {
                "case_id": cid,
                "source": source,
                "task_suite_name": run_case["task_suite_name"],
                "change_type": run_case["scenario"]["change_type"],
                "control_success": True,
                "intervention_success": False,
                "trigger_reached": True,
                "response_query_reached": True,
                "paired_audit_passed": True,
                "terminal_status": "ok",
                "query_interval": 16,
                "policy_seed": 7,
                "init_state_sha256": "a" * 64,
                "steps": 42,
                "elapsed_s": 0.25,
            }

        def close(self) -> None:
            closed.append(self.command[0])

    monkeypatch.setattr(libero_max_worker, "verify_upstream_tree", lambda *_a: 29)
    monkeypatch.setattr(libero_max_worker, "verify_pro_dataset", lambda *_a: 670)
    monkeypatch.setattr(libero_max_worker, "verify_substrate_revisions", lambda *_a: None)
    monkeypatch.setattr(libero_max_worker, "load_track", lambda *_a: cases)
    monkeypatch.setattr(libero_max_worker, "_SubstrateChild", FakeChild)

    rc = libero_max_worker.main(
        [
            "--worker-id",
            "0",
            "--policy-socket",
            str(tmp_path / "policy.sock"),
            "--track",
            "lite",
            "--upstream-root",
            str(tmp_path / "LIBERO-MAX"),
            "--upstream-checksums",
            str(tmp_path / "upstream-files.sha256"),
            "--plus-python",
            str(tmp_path / "plus_py"),
            "--pro-python",
            str(tmp_path / "pro_py"),
            "--libero-plus-root",
            str(tmp_path / "LIBERO-plus"),
            "--libero-pro-root",
            str(tmp_path / "LIBERO-PRO"),
            "--plus-config-dir",
            str(tmp_path / "config/libero-plus"),
            "--pro-config-dir",
            str(tmp_path / "config/libero-pro"),
            "--pro-data-root",
            str(tmp_path / "libero-pro-data"),
            "--pro-checksums",
            str(tmp_path / "pro-files.sha256"),
            "--settle-steps",
            "10",
            "--query-interval",
            "16",
            "--resolution",
            "256",
            "--queue-dir",
            str(queue_dir),
            "--worker-state-dir",
            str(state_dir),
            "--poll-interval",
            "0.01",
        ]
    )
    assert rc == 0
    assert len(closed) == 2
    assert (state_dir / "worker-000.json").is_file()
    completed = list(queue.completed_dir.glob("item-*.json"))
    assert len(completed) == 1
    payload = json.loads(completed[0].read_text(encoding="utf-8"))
    rec = payload["records"][0]
    assert rec["record_id"] == cid
    assert rec["success"] is False
    assert rec["metadata"]["control_success"] is True
    assert rec["metadata"]["paired_audit_passed"] is True
