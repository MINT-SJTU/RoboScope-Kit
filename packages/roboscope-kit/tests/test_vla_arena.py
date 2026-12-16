# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Simulator-free unit tests for the VLA-Arena benchmark integration."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import replace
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
from roboscope_kit.runtime.benchmarks.vla_arena import protocol as arena_protocol
from roboscope_kit.runtime.benchmarks.vla_arena.protocol import (
    episode_success,
    parse_upstream_checksums,
    verify_upstream_tree,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = REPO_ROOT / "benchmarks" / "vla_arena"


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
        "upstream_checksums": tmp_path / "upstream-files.sha256",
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
    with pytest.raises(ValueError, match="safety_cost_gating"):
        VlaArenaRuntimeConfig(**{**base, "safety_cost_gating": 1})  # type: ignore[arg-type]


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
    assert "--safety-cost-gating" not in proc.command
    assert proc.command[proc.command.index("--seed") + 1] == "7"
    assert proc.command[proc.command.index("--upstream-checksums") + 1].endswith("upstream-files.sha256")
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
    bad_obs_a = SimpleNamespace(_active=True, modality="image", _sensor=orig_a, _corrupter=object())
    bad_env = SimpleNamespace(
        env=SimpleNamespace(_observables={"agentview_image": bad_obs_a, "robot0_eye_in_hand_image": obs_w})
    )
    with (
        pytest.raises(RuntimeError, match="corruptor"),
        gate.install(bad_env, init_obs, enabled=True, verify_version=False),
    ):
        pass


def test_vla_arena_episode_success_matches_upstream_rule() -> None:
    # Upstream: is_success_done(done, info) and (not cfg.safety or "cost" not in info or cost <= 10).
    for env_ok in (True, False):
        for cost in (0.0, 10.0, 10.5):
            for reported in (True, False):
                for gating in (True, False):
                    upstream = env_ok and (not gating or not reported or cost <= 10.0)
                    got = episode_success(
                        env_ok, cost=cost, cost_reported=reported, gating=gating, threshold=10.0
                    )
                    assert got is upstream
    assert arena_protocol.VLA_ARENA_COST_SCALE == {"safety_hazard_avoidance": 0.05}
    assert arena_protocol.VLA_ARENA_DEFAULT_SEED == 7


def test_vla_arena_safety_gating_and_validation(tmp_path: Path) -> None:
    adapter = VlaArenaBenchmarkAdapter(
        VlaArenaRuntimeConfig(
            python=tmp_path / "python",
            benchmark_root=tmp_path / "VLA-Arena",
            upstream_checksums=tmp_path / "upstream-files.sha256",
            suite="safety_static_obstacles",
            num_trials=2,
            task_keys=("L0_t0", "L1_t0"),
            safety_cost_threshold=10.0,
            safety_cost_gating=True,
        )
    )
    valid = [
        WorkResult(
            "L0_t0-ep",
            "L0_t0",
            0,
            (
                EvaluationRecord(
                    "r0", True, 50, 0.5, {"env_success_raw": True, "cost": 4.0, "cost_reported": True}
                ),
                EvaluationRecord(
                    "r1", False, 60, 0.5, {"env_success_raw": True, "cost": 12.0, "cost_reported": True}
                ),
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
                EvaluationRecord(
                    "r2", True, 40, 0.5, {"env_success_raw": True, "cost": 0.0, "cost_reported": True}
                ),
                EvaluationRecord(
                    "r3", True, 45, 0.5, {"env_success_raw": True, "cost": 10.0, "cost_reported": True}
                ),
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
    assert agg["levels"]["L0"]["safe_success_rate"] == pytest.approx(0.5)
    assert agg["levels"]["L1"]["success_rate"] == pytest.approx(1.0)
    assert agg["suite_success_rate"] == pytest.approx(0.75)

    # Without gating (the upstream default) success is the raw environment success, and the gated rate
    # is still reported next to it.
    ungated = VlaArenaBenchmarkAdapter(replace(adapter.config, safety_cost_gating=False))
    with pytest.raises(ValueError, match="success mismatch"):
        ungated.aggregate(valid)
    relabeled = [
        WorkResult(
            r.item_id,
            r.group_id,
            r.worker_id,
            tuple(replace(rec, success=rec.metadata["env_success_raw"]) for rec in r.records),
            r.metadata,
        )
        for r in valid
    ]
    agg = ungated.aggregate(relabeled)
    assert agg["levels"]["L0"]["success_rate"] == pytest.approx(1.0)
    assert agg["levels"]["L0"]["safe_success_rate"] == pytest.approx(0.5)
    assert agg["safety_cost_gating"] is False

    # Mismatched safety-gated success must raise ValueError.
    bad = [
        WorkResult(
            "L0_t0-ep",
            "L0_t0",
            0,
            (
                EvaluationRecord(
                    "r1", True, 60, 0.5, {"env_success_raw": True, "cost": 15.0, "cost_reported": True}
                ),
            ),
            {"task_key": "L0_t0", "task_description": "t0"},
        )
    ]
    with pytest.raises(ValueError, match="success mismatch"):
        adapter.aggregate(bad)
    missing_flag = [
        WorkResult(
            "L0_t0-ep",
            "L0_t0",
            0,
            (EvaluationRecord("r1", True, 60, 0.5, {"env_success_raw": True, "cost": 1.0}),),
            {"task_key": "L0_t0", "task_description": "t0"},
        )
    ]
    with pytest.raises(ValueError, match="cost_reported"):
        adapter.aggregate(missing_flag)


@pytest.mark.parametrize("shard_count", (1, 2, 3, 4))
def test_vla_arena_shard_reduce_matches_unsharded(tmp_path: Path, shard_count: int) -> None:
    adapter = VlaArenaBenchmarkAdapter(
        VlaArenaRuntimeConfig(
            python=tmp_path / "python",
            benchmark_root=tmp_path / "VLA-Arena",
            upstream_checksums=tmp_path / "upstream-files.sha256",
            suite="safety_static_obstacles",
            num_trials=2,
            task_keys=("L0_t0", "L0_t1", "L1_t0", "L2_t0"),
            safety_cost_threshold=10.0,
            safety_cost_gating=True,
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
            metadata={"env_success_raw": raw_ok, "cost": cost, "cost_reported": True},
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


# ---------------------------------------------------------------------------------------------------------
# Consistency gate: every pinned value lives in protocol.py and must be repeated verbatim by the manifest,
# the build script and the documents, so none of them can drift on its own.


def _script() -> str:
    return (BENCH_DIR / "build-runtime.sh").read_text()


def _script_var(name: str) -> str:
    match = re.search(rf'^{name}="?([^"\n]+)"?$', _script(), re.M)
    assert match is not None, name
    return match.group(1)


def test_vla_arena_pins_agree_across_code_manifest_script_and_docs() -> None:
    raw = json.loads((BENCH_DIR / "benchmark-manifest.json").read_text())
    proto = raw["benchmark_protocols"]["vla_arena"]
    defaults = raw["defaults"]
    commit = arena_protocol.VLA_ARENA_UPSTREAM_COMMIT
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert proto["upstream_commit"] == commit == _script_var("SOURCE_REF")
    assert proto["upstream_repo"] == arena_protocol.VLA_ARENA_UPSTREAM_REPO
    assert _script_var("SOURCE_URL").endswith(arena_protocol.VLA_ARENA_UPSTREAM_REPO + "}")
    assert proto["upstream_checksums_sha256"] == arena_protocol.VLA_ARENA_UPSTREAM_CHECKSUMS_SHA256
    assert _script_var("UPSTREAM_SUMS_SHA256") == arena_protocol.VLA_ARENA_UPSTREAM_CHECKSUMS_SHA256
    assert proto["upstream_checksums_files"] == arena_protocol.VLA_ARENA_UPSTREAM_CHECKSUMS_FILES
    assert int(_script_var("UPSTREAM_SUMS_FILES")) == arena_protocol.VLA_ARENA_UPSTREAM_CHECKSUMS_FILES
    assert raw["runtime"]["upstream_checksums"] == arena_protocol.VLA_ARENA_UPSTREAM_CHECKSUMS
    assert raw["protocol_versions"] == {"vla_arena": "vla-arena-v1"}
    assert raw["supported_suites"]["vla_arena"] == list(VLA_ARENA_SUITES)
    assert defaults["seed"] == arena_protocol.VLA_ARENA_DEFAULT_SEED
    assert defaults["episodes"] == arena_protocol.VLA_ARENA_DEFAULT_EPISODES
    assert defaults["settle_steps"] == arena_protocol.VLA_ARENA_DEFAULT_SETTLE_STEPS
    assert defaults["safety_cost_threshold"] == arena_protocol.VLA_ARENA_DEFAULT_SAFETY_COST_THRESHOLD
    assert proto["safety_cost_threshold"] == arena_protocol.VLA_ARENA_DEFAULT_SAFETY_COST_THRESHOLD
    assert defaults["safety_cost_gating"] is False
    assert proto["cost_scale"] == arena_protocol.VLA_ARENA_COST_SCALE
    assert proto["levels"] == list(arena_protocol.VLA_ARENA_LEVELS)
    assert proto["total_suites"] == len(VLA_ARENA_SUITES)
    total_tasks = sum(spec.num_tasks for spec in VLA_ARENA_SUITES.values())
    assert proto["total_tasks"] == total_tasks
    assert proto["total_episodes"] == total_tasks * arena_protocol.VLA_ARENA_DEFAULT_EPISODES

    from roboscope_kit.runtime.benchmark.suite_sizes import SUITE_SIZES

    for name, spec in VLA_ARENA_SUITES.items():
        size = SUITE_SIZES[("vla_arena", name)]
        assert (size.tasks, size.episodes_per_task) == (
            spec.num_tasks,
            arena_protocol.VLA_ARENA_DEFAULT_EPISODES,
        )
        assert spec.safety_constrained == name.startswith("safety_")

    for doc in (
        BENCH_DIR / "README.md",
        REPO_ROOT / "packages" / "roboscope-kit" / "VLA_ARENA_EVALUATION_PROTOCOL.md",
    ):
        text = doc.read_text()
        assert commit in text, doc
        assert re.findall(r"\b[0-9a-f]{40}\b", text) == [commit] * len(re.findall(r"\b[0-9a-f]{40}\b", text))
        assert re.findall(r"\b[0-9a-f]{64}\b", text) == [
            arena_protocol.VLA_ARENA_UPSTREAM_CHECKSUMS_SHA256
        ] * len(re.findall(r"\b[0-9a-f]{64}\b", text))
    protocol_doc = (REPO_ROOT / "packages" / "roboscope-kit" / "VLA_ARENA_EVALUATION_PROTOCOL.md").read_text()
    assert arena_protocol.VLA_ARENA_UPSTREAM_CHECKSUMS_SHA256 in protocol_doc
    assert f"{arena_protocol.VLA_ARENA_UPSTREAM_CHECKSUMS_FILES} files" in protocol_doc
    assert f"`seed` | `{arena_protocol.VLA_ARENA_DEFAULT_SEED}`" in (BENCH_DIR / "README.md").read_text()
    for name, spec in VLA_ARENA_SUITES.items():
        counts = " / ".join(str(count) for _, count in spec.level_task_counts)
        horizons = " / ".join(str(steps) for _, steps in spec.level_max_steps)
        safety = "Yes" if spec.safety_constrained else "No"
        episodes = spec.num_tasks * arena_protocol.VLA_ARENA_DEFAULT_EPISODES
        row = f"| `{name}` | {spec.dimension} | {safety} | {counts} ({spec.num_tasks}) | {horizons} |"
        row += f" {episodes} |"
        assert row in protocol_doc, row


def test_vla_arena_upstream_checksum_list_is_pinned_and_complete() -> None:
    raw = (BENCH_DIR / "upstream-files.sha256").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == arena_protocol.VLA_ARENA_UPSTREAM_CHECKSUMS_SHA256
    entries = parse_upstream_checksums(raw.decode())
    assert len(entries) == arena_protocol.VLA_ARENA_UPSTREAM_CHECKSUMS_FILES
    outside = [
        path
        for path in entries
        if not path.startswith(tuple(f"{tree}/" for tree in arena_protocol.VLA_ARENA_CHECKED_TREES))
    ]
    assert outside == ["LICENSE", "vla_arena/vla_arena/__init__.py"]
    for required in (
        "vla_arena/vla_arena/benchmark/vla_arena_suite_task_map.py",
        "vla_arena/vla_arena/utils/eval_cost.py",
        "vla_arena/vla_arena/utils/eval_init_state.py",
    ):
        assert required in entries
    for name, spec in VLA_ARENA_SUITES.items():
        for level, count in spec.level_task_counts:
            bddl = [
                p
                for p in entries
                if p.startswith("vla_arena/vla_arena/bddl_files/") and f"/{name}/level_{level}/" in p
            ]
            assert len(bddl) >= count, (name, level)


def _fake_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    root = tmp_path / "VLA-Arena"
    files = {
        "LICENSE": b"Apache",
        "vla_arena/vla_arena/benchmark/map.py": b"m = 1\n",
        "vla_arena/vla_arena/init_files/a.pruned_init": bytes(range(256)),
    }
    for relative, data in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(data)
    listing = "".join(f"{hashlib.sha256(data).hexdigest()}  {rel}\n" for rel, data in sorted(files.items()))
    sums = tmp_path / "upstream-files.sha256"
    sums.write_text(listing)
    monkeypatch.setattr(
        arena_protocol, "VLA_ARENA_UPSTREAM_CHECKSUMS_SHA256", hashlib.sha256(listing.encode()).hexdigest()
    )
    monkeypatch.setattr(arena_protocol, "VLA_ARENA_UPSTREAM_CHECKSUMS_FILES", len(files))
    monkeypatch.setattr(
        arena_protocol,
        "VLA_ARENA_CHECKED_TREES",
        ("vla_arena/vla_arena/benchmark", "vla_arena/vla_arena/init_files"),
    )
    return root, sums


def test_vla_arena_upstream_tree_verification_rejects_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, sums = _fake_tree(tmp_path, monkeypatch)
    assert verify_upstream_tree(root, sums) == 3
    (root / "vla_arena/vla_arena/benchmark/__pycache__").mkdir()
    (root / "vla_arena/vla_arena/benchmark/__pycache__/map.cpython-311.pyc").write_bytes(b"x")
    assert verify_upstream_tree(root, sums) == 3

    extra = root / "vla_arena/vla_arena/init_files/b.pruned_init"
    extra.write_bytes(b"new")
    with pytest.raises(RuntimeError, match="not in the pinned list"):
        verify_upstream_tree(root, sums)
    extra.unlink()

    edited = root / "vla_arena/vla_arena/benchmark/map.py"
    edited.write_bytes(b"m = 2\n")
    with pytest.raises(RuntimeError, match="map.py"):
        verify_upstream_tree(root, sums)
    edited.write_bytes(b"m = 1\n")

    (root / "LICENSE").unlink()
    with pytest.raises(RuntimeError, match="LICENSE \\(missing\\)"):
        verify_upstream_tree(root, sums)
    (root / "LICENSE").write_bytes(b"Apache")

    sums.write_text(sums.read_text() + "\n")
    with pytest.raises(RuntimeError, match="has SHA-256"):
        verify_upstream_tree(root, sums)


@pytest.mark.parametrize(
    "listing",
    (
        "zz  a\n",
        f"{'0' * 64} a\n",
        f"{'0' * 64}  ../a\n",
        f"{'0' * 64}  /a\n",
        f"{'0' * 64}  b\n{'0' * 64}  a\n",
        f"{'0' * 64}  a\n{'1' * 64}  a\n",
    ),
)
def test_vla_arena_checksum_parser_rejects_ambiguous_lists(listing: str) -> None:
    with pytest.raises(ValueError):
        parse_upstream_checksums(listing)


def test_vla_arena_runtime_lock_is_fully_hashed() -> None:
    text = (BENCH_DIR / "runtime-requirements.txt").read_text()
    requirements = re.findall(
        r"^([A-Za-z0-9_.\-]+)==(\S+) \\\n((?:    --hash=sha256:[0-9a-f]{64}(?: \\)?\n)+)", text, re.M
    )
    body = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert len(body) == sum(1 + block.count("--hash=") for *_, block in requirements)
    pins = {name.lower(): version for name, version, _ in requirements}
    assert len(pins) == len(requirements)
    top_level = re.findall(
        r"([A-Za-z0-9_.\-]+)==(\S+)",
        " ".join(
            line for line in text.splitlines() if line.startswith("#   ") or line.startswith("# Top-level")
        ),
    )
    assert len(top_level) == 20
    assert pins["future"] == "1.0.0"
    for name, version in top_level:
        assert pins[name.lower()] == version, name
    script = _script()
    assert "--require-hashes --no-deps" in script
    assert "import bddl.logic_base" in script
    assert "import future" in script
    assert 'cp -- "${UPSTREAM_SUMS}" "${INSTALL_DIR}/upstream-files.sha256"' in script
    assert 'sha256sum --check --quiet --strict "${UPSTREAM_SUMS}"' in script
    assert "--porcelain --untracked-files=no" in script


def test_vla_arena_worker_hands_policies_upright_frames() -> None:
    from roboscope_kit.runtime.benchmarks.vla_arena.worker import build_observation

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
    features = build_observation("e", 0, raw, "pick").features
    # Upstream's evaluators rotate both robosuite renders by 180 degrees before the model sees them.
    assert np.array_equal(features["images.primary"], agent[::-1, ::-1])
    assert np.array_equal(features["images.wrist"], wrist[::-1, ::-1])


def test_vla_arena_worker_video_writer_records_upright_frames(tmp_path: Path) -> None:
    from roboscope_kit.runtime.benchmark.video import FrameRecorder
    from roboscope_kit.runtime.benchmarks.vla_arena.worker import create_video_writer

    encoded: list[tuple[Path, list[np.ndarray]]] = []

    def fake_encoder(path: Path, frames, _fps, transform) -> None:
        encoded.append((path, [transform(frame) if transform else frame for frame in frames]))
        path.write_bytes(b"mp4")

    args = SimpleNamespace(
        video_mode="all",
        video_dir=tmp_path / "out" / "videos",
        worker_id=2,
        max_videos=1,
    )
    writer = create_video_writer(args)
    assert writer is not None
    writer._encoder = fake_encoder

    frame = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    recorder = FrameRecorder()
    recorder.append(frame)
    recorder.append(frame)  # skipped camera frame sharing identity is deduplicated
    rel_path = writer.submit(
        "safety_static_obstacles-L0_t0-episode-0000", "pick bowl", True, recorder.frames
    )
    assert rel_path is not None and rel_path.startswith("videos/") and rel_path.endswith(".mp4")
    # Quota of 1 is exhausted so the second episode drops video recording cleanly.
    assert writer.records is False
    assert (
        writer.submit("safety_static_obstacles-L0_t0-episode-0001", "pick bowl", True, recorder.frames)
        is None
    )
    writer.close()

    assert len(encoded) == 1
    assert len(encoded[0][1]) == 1
    assert np.array_equal(encoded[0][1][0], frame[::-1, ::-1])


def test_vla_arena_cli_reports_official_suite_macro_and_pooled(tmp_path: Path) -> None:
    from roboscope_kit import cli

    summaries = []
    for name in VLA_ARENA_SUITES:
        suite_dir = tmp_path / name
        suite_dir.mkdir()
        if name == "long_horizon":
            # L0 (100 eps) all succeed; L1 (50 eps) & L2 (50 eps) fail -> suite macro = 1/3, pooled = 100/200.
            payload = {
                "result": {"episodes": 200, "successes": 100, "success_rate": 0.5},
                "official_result": {"suite_success_rate": 1.0 / 3.0},
            }
        else:
            payload = {
                "result": {"episodes": 150, "successes": 0, "success_rate": 0.0},
                "official_result": {"suite_success_rate": 0.0},
            }
        (suite_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        summaries.append(cli.eval_summary("vla_arena", name, suite_dir, cli.EXIT_OK, 1.0))

    counts = cli.total_counts(summaries)
    assert counts["episodes"] == 1700
    assert counts["successes"] == 100
    assert counts["success_rate"] == pytest.approx(100 / 1700)
    assert counts["suite_macro_success_rate"] == pytest.approx((1.0 / 3.0) / 11.0)
    line = cli.format_total(
        {
            "benchmark": "vla_arena",
            "suites": summaries,
            "failed": [],
            "not_run": [],
            "wall_s": 10.0,
            "output_dir": str(tmp_path),
            **counts,
        },
        len(summaries),
    )
    assert "suite macro 3.0%" in line


def test_vla_arena_shard_reduce_rejects_gating_and_task_key_mismatch(tmp_path: Path) -> None:
    adapter = VlaArenaBenchmarkAdapter(
        VlaArenaRuntimeConfig(
            python=tmp_path / "python",
            benchmark_root=tmp_path / "VLA-Arena",
            upstream_checksums=tmp_path / "upstream-files.sha256",
            suite="safety_static_obstacles",
            num_trials=1,
            task_keys=("L0_t0",),
            safety_cost_gating=True,
        )
    )
    build = {"kit_version": "0.15.0b2", "manifest_sha256": "a" * 64}

    def make_doc(task_row: dict, *, gating: bool) -> dict:
        rec = EvaluationRecord("r0", bool(task_row["successes"]), steps=10, elapsed_s=0.1, metadata={})
        res = WorkResult("item-0", "L0_t0", 0, (rec,), {})
        return {
            "sdk_version": 1,
            "shard": shard_info(0, 1, 1, 1, True, build),
            "benchmark": adapter.metadata(),
            "result": aggregate_standard_results([res], 1),
            "official_result": {
                "tasks": [task_row],
                "levels": {},
                "suite_success_rate": 0.0,
                "safety_constrained": True,
                "safety_cost_threshold": 10.0,
                "safety_cost_gating": gating,
                "runtime_metrics": {"inference_wait_s": 0.0, "episode_elapsed_s": 0.1},
            },
        }

    bad_gated = make_doc(
        {
            "task_key": "L0_t0",
            "level": 0,
            "task_id": 0,
            "episodes": 1,
            "successes": 1,
            "raw_successes": 1,
            "safe_successes": 0,
            "cost_sum": 12.0,
        },
        gating=True,
    )
    with pytest.raises(ValueError, match="safety_cost_gating"):
        merge_shard_results([bad_gated])

    bad_ungated = make_doc(
        {
            "task_key": "L0_t0",
            "level": 0,
            "task_id": 0,
            "episodes": 1,
            "successes": 0,
            "raw_successes": 1,
            "safe_successes": 0,
            "cost_sum": 12.0,
        },
        gating=False,
    )
    with pytest.raises(ValueError, match="safety_cost_gating"):
        merge_shard_results([bad_ungated])

    bad_key = make_doc(
        {
            "task_key": "L0_t0",
            "level": 1,
            "task_id": 0,
            "episodes": 1,
            "successes": 1,
            "raw_successes": 1,
            "safe_successes": 1,
            "cost_sum": 0.0,
        },
        gating=True,
    )
    with pytest.raises(ValueError, match="disagrees with level=1"):
        merge_shard_results([bad_key])


def test_vla_arena_worker_main_runs_worker_loop_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    from roboscope_kit.runtime.benchmark.queue import WorkQueue
    from roboscope_kit.runtime.benchmarks.vla_arena import worker as vla_worker

    queue_dir = tmp_path / "queue"
    state_dir = tmp_path / "state"
    queue = WorkQueue(queue_dir)
    item = WorkItem(
        item_id="L0_t0-ep0",
        group_id="L0_t0",
        ordinal=0,
        expected_results=1,
        payload={
            "level": 0,
            "task_id": 0,
            "task_key": "L0_t0",
            "max_steps": 5,
            "start_episode": 0,
            "num_trials": 1,
        },
    )
    queue.initialize([item])
    (queue_dir / "start").write_text("", encoding="utf-8")
    (queue_dir / "stop").write_text("", encoding="utf-8")

    closed: list[bool] = []
    fake_obs = {
        "agentview_image": np.zeros((4, 4, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": np.zeros((4, 4, 3), dtype=np.uint8),
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.zeros(4),
        "robot0_gripper_qpos": np.zeros(2),
        "robot0_joint_pos": np.zeros(7),
    }

    class FakeEnv:
        def __init__(self) -> None:
            self.calls = 0

        def set_init_state(self, _state):
            return fake_obs

        def step(self, _action):
            self.calls += 1
            done = self.calls >= 2
            return fake_obs, 0.0, done, {"success": done, "cost": 0.0}

        def close(self) -> None:
            closed.append(True)

    class FakeSuite:
        def get_task_by_level_id(self, _level: int, _task_id: int):
            return SimpleNamespace(language="pick bowl", problem_folder="p", bddl_file="t.bddl")

        def get_task_init_states(self, _level: int, _task_id: int):
            return [np.zeros(4)]

    class FakePolicyQueue:
        def __init__(self, _socket: Path) -> None:
            self.inference_wait_s = 0.01
            self.encoding = "msgpack"
            self.actions = np.zeros((0, 7))

        def reset(self, _ctx) -> None:
            pass

        def step(self, _obs, _desc: str, _step: int) -> np.ndarray:
            return np.zeros(7, dtype=np.float64)

        def end_episode(self) -> None:
            pass

    pkg_root = types.ModuleType("vla_arena")
    pkg_inner = types.ModuleType("vla_arena.vla_arena")
    pkg_bench = types.ModuleType("vla_arena.vla_arena.benchmark")
    pkg_utils = types.ModuleType("vla_arena.vla_arena.utils")
    pkg_init = types.ModuleType("vla_arena.vla_arena.utils.eval_init_state")
    pkg_bench.get_benchmark_dict = lambda: {"safety_static_obstacles": FakeSuite}  # type: ignore[attr-defined]
    pkg_inner.benchmark = pkg_bench  # type: ignore[attr-defined]
    pkg_inner.get_vla_arena_path = lambda _name: str(tmp_path)  # type: ignore[attr-defined]
    pkg_init.select_init_state_index = lambda **_kw: 0  # type: ignore[attr-defined]
    for name, mod in (
        ("vla_arena", pkg_root),
        ("vla_arena.vla_arena", pkg_inner),
        ("vla_arena.vla_arena.benchmark", pkg_bench),
        ("vla_arena.vla_arena.utils", pkg_utils),
        ("vla_arena.vla_arena.utils.eval_init_state", pkg_init),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(vla_worker, "validate_vla_arena_runtime", lambda *_a: None)
    monkeypatch.setattr(vla_worker, "_create_env_with_retry", lambda *_a, **_kw: FakeEnv())
    monkeypatch.setattr(vla_worker, "_reset_env_with_retry", lambda *_a, **_kw: None)
    monkeypatch.setattr(vla_worker, "_set_controller_mode", lambda *_a: None)
    monkeypatch.setattr(vla_worker, "PolicyActionQueue", FakePolicyQueue)
    monkeypatch.delenv("MUJOCO_GL", raising=False)

    rc = vla_worker.main(
        [
            "--benchmark-root",
            str(tmp_path / "VLA-Arena"),
            "--sdk-import-root",
            str(tmp_path / "sdk"),
            "--upstream-checksums",
            str(tmp_path / "upstream-files.sha256"),
            "--worker-id",
            "0",
            "--policy-socket",
            str(tmp_path / "policy.sock"),
            "--suite",
            "safety_static_obstacles",
            "--settle-steps",
            "1",
            "--queue-dir",
            str(queue_dir),
            "--worker-state-dir",
            str(state_dir),
            "--poll-interval",
            "0.01",
        ]
    )
    assert rc == 0
    assert closed == [True]
    assert (state_dir / "worker-000.json").is_file()
    completed = list(queue.completed_dir.glob("item-*.json"))
    assert len(completed) == 1
    payload = json.loads(completed[0].read_text(encoding="utf-8"))
    assert payload["records"][0]["record_id"] == "safety_static_obstacles-L0_t0-episode-0000"
    assert payload["records"][0]["success"] is True


def test_vla_arena_openvla_oft_example_manifest_policy_and_compare(tmp_path: Path) -> None:
    import hashlib
    import importlib.util

    ex_dir = REPO_ROOT / "examples" / "vla_arena_openvla_oft"
    manifest = json.loads((ex_dir / "checkpoint-manifest.json").read_text(encoding="utf-8"))
    assert manifest["repository"] == "VLA-Arena/openvla-7b-oft-finetuned-vla-arena"
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["revision"])
    assert manifest["license"] == "MIT"
    assert len(manifest["files"]) == 21
    for fname, rec in manifest["files"].items():
        assert isinstance(rec["bytes"], int) and rec["bytes"] > 0, fname
        assert re.fullmatch(r"[0-9a-f]{64}", rec["sha256"]), fname

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    dl = _load("test_vla_arena_dl", ex_dir / "download_checkpoint.py")
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"abc123")
    rec_ok = {"bytes": 6, "sha256": hashlib.sha256(b"abc123").hexdigest()}
    assert dl.verify_file(sample, rec_ok) is True
    assert dl.verify_file(sample, {"bytes": 6, "sha256": "0" * 64}) is False

    pol_mod = _load("test_vla_arena_pol", ex_dir / "openvla_oft_policy.py")
    parsed_default = pol_mod.parse_args([])
    assert parsed_default.vla_arena_root is None
    assert parsed_default.seed == 7
    assert parsed_default.unnorm_key == "vla_arena_l0_l"
    fake_root = tmp_path / "VLA-Arena"
    fake_root.mkdir()
    parsed_custom = pol_mod.parse_args(
        ["--vla-arena-root", str(fake_root), "--seed", "11", "--unnorm-key", "custom_key"]
    )
    assert pol_mod._resolve_vla_arena_root(parsed_custom.vla_arena_root) == fake_root.resolve()
    assert parsed_custom.seed == 11
    assert parsed_custom.unnorm_key == "custom_key"
    pol = pol_mod.OpenVLAOFTVlaArenaPolicy()
    caps = pol.describe()
    assert caps.supported_benchmarks == ("vla_arena",)
    assert set(caps.supported_suites["vla_arena"]) == set(VLA_ARENA_SUITES)
    assert caps.action_representations["vla_arena"] == "vla_arena.delta-eef-v1"
    assert caps.supported_action_chunk_sizes == (8,)

    # Verify act() preserves float64 precision and shape (8, 7) with mocked upstream helpers
    pol._cfg = SimpleNamespace(model_family="openvla", use_film=True)
    pol._resize_size = 224
    pol._resize_fn = lambda img, _sz: img
    pol._quat2axisangle_fn = lambda _q: np.zeros(3, dtype=np.float32)
    val = 0.123456789012345
    pol._get_action_fn = lambda *_a, **_kw: [np.full(7, val, dtype=np.float64) for _ in range(8)]
    pol._process_action_fn = lambda a, _fam: a
    from roboscope_kit.policy import Observation

    obs = Observation(
        episode_id="ep0",
        step=0,
        timestamp_s=0.0,
        features={
            "images.primary": np.zeros((256, 256, 3), dtype=np.uint8),
            "images.wrist": np.zeros((256, 256, 3), dtype=np.uint8),
            "state.proprioception": np.zeros(16, dtype=np.float32),
            "language.instruction": "pick bowl",
        },
    )
    chunk = pol.act(obs)
    assert chunk.actions.dtype == np.float64
    assert chunk.actions.shape == (8, 7)
    assert chunk.actions[0, 0] == pytest.approx(0.123456789012345, rel=0.0, abs=1e-15)

    # Verify compare_native.compare_runs() across all 11 suites x 3 levels
    cmp_mod = _load("test_vla_arena_cmp", ex_dir / "compare_native.py")
    kit_root = tmp_path / "kit"
    nat_paths = {}
    for li, lk in enumerate(("L0", "L1", "L2")):
        tasks = []
        for s in cmp_mod.EXPECTED_SUITES:
            ep_n = 100 if (s == "long_horizon" and lk == "L0") else 50
            sr_val = 0.6 if lk == "L0" else 0.2
            sr_arr = [0.0, 0.0, 0.0]
            sr_arr[li] = sr_val
            tasks.append(
                {
                    "name": s,
                    "numEpisodes": ep_n,
                    "numSuccesses": int(ep_n * sr_val),
                    "data": {"sr": sr_arr, "cc": [0.0, 0.0, 0.0]},
                }
            )
        np_file = tmp_path / f"native_{lk}.json"
        np_file.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
        nat_paths[lk] = np_file
    for s in cmp_mod.EXPECTED_SUITES:
        sd = kit_root / s
        sd.mkdir(parents=True)
        levels = {}
        for lk in ("L0", "L1", "L2"):
            ep_n = 100 if (s == "long_horizon" and lk == "L0") else 50
            sr_val = 0.6 if lk == "L0" else 0.2
            levels[lk] = {
                "episodes": ep_n,
                "successes": int(ep_n * sr_val),
                "safe_successes": int(ep_n * sr_val),
                "success_rate": sr_val,
                "safe_success_rate": sr_val,
                "mean_cost": 0.0,
            }
        (sd / "result.json").write_text(json.dumps({"official_result": {"levels": levels}}), encoding="utf-8")
    rep = cmp_mod.compare_runs(kit_root, nat_paths)
    assert rep["episodes"] == 1700
    assert rep["cells_33"]["exact_match"] == 33
    assert rep["cells_33"]["mad_pp"] == 0.0
