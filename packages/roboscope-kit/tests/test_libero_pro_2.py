# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkResult
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
from roboscope_kit.runtime.benchmark.shard_reduce import _merge_official
from roboscope_kit.runtime.benchmark.suite_sizes import SUITE_SIZES
from roboscope_kit.runtime.benchmarks.libero_pro_2 import factory as factory_module
from roboscope_kit.runtime.benchmarks.libero_pro_2.adapter import (
    LiberoPro2BenchmarkAdapter,
    LiberoPro2RuntimeConfig,
)
from roboscope_kit.runtime.benchmarks.libero_pro_2.factory import LiberoPro2BenchmarkFactory
from roboscope_kit.runtime.benchmarks.libero_pro_2.protocol import (
    CASES,
    MISSING_CASES,
    SUITES,
    TEST_TASKS,
    TOTAL_INSTANCES,
    episode_seed,
    parse_instance,
    suite_instances,
)

REPOSITORY = Path(__file__).resolve().parents[3]
MANIFEST = REPOSITORY / "benchmarks" / "libero_pro_2" / "benchmark-manifest.json"


def _config(tmp_path: Path, **overrides) -> LiberoPro2RuntimeConfig:
    values = {
        "python": tmp_path / "python",
        "simulator_root": tmp_path / "sim",
        "task_manifest": tmp_path / "assets" / "task_manifest.json",
        "libero_config_path": tmp_path / "config" / "config.yaml",
        "suite": "libero_10",
        "num_trials": 2,
    }
    return LiberoPro2RuntimeConfig(**{**values, **overrides})


def _request(tmp_path: Path, **options) -> BenchmarkRunRequest:
    return BenchmarkRunRequest(
        **{
            "benchmark": BenchmarkName.LIBERO_PRO_2,
            "suite": "libero_10",
            "checkpoint_path": Path("/ckpt"),
            "output_dir": tmp_path / "out",
            "episodes": None,
            "quick_test": False,
            **options,
        }
    )


def _result(key: str, successes: list[bool]) -> WorkResult:
    instance = parse_instance("libero_10", key)
    return WorkResult(
        item_id=key,
        group_id=key,
        worker_id=0,
        records=tuple(
            EvaluationRecord(
                record_id=f"{key}-{index}", success=success, steps=10, elapsed_s=1.0, metadata={}
            )
            for index, success in enumerate(successes)
        ),
        metadata={
            "instance": key,
            "task_id": instance.task_id,
            "case_id": instance.case_id,
            "group": instance.group,
            "task_description": "do it",
            "inference_wait_s": 0.5,
        },
    )


def test_protocol_freezes_the_339_test_instances() -> None:
    assert TOTAL_INSTANCES == 339
    assert {suite: len(suite_instances(suite)) for suite in SUITES} == {
        "libero_spatial": 84,
        "libero_object": 86,
        "libero_goal": 85,
        "libero_10": 84,
    }
    assert len(CASES) == 43
    assert all(
        case not in {i.case_id for i in suite_instances(s) if i.task_id == t} for s, t, case in MISSING_CASES
    )
    assert [episode_seed(index) for index in (0, 29)] == [142, 171]
    with pytest.raises(ValueError):
        episode_seed(30)
    assert parse_instance("libero_10", "8-D03").group == "dynamic"
    with pytest.raises(ValueError, match="no LIBERO-Pro2.0 test instance"):
        parse_instance("libero_10", "8-D06")
    for suite, size in ((suite, len(suite_instances(suite))) for suite in SUITES):
        assert SUITE_SIZES[("libero_pro_2", suite)].tasks == size


def test_adapter_runs_one_episode_per_item_and_aggregates_groups(tmp_path: Path) -> None:
    adapter = LiberoPro2BenchmarkAdapter(_config(tmp_path, instances=("5-BASE", "5-S01", "8-D20")))
    items = adapter.work_items()
    assert [item.item_id for item in items] == [
        "5-BASE-episode-0000",
        "5-S01-episode-0000",
        "8-D20-episode-0000",
        "5-BASE-episode-0001",
        "5-S01-episode-0001",
        "8-D20-episode-0001",
    ]
    assert all(item.expected_results == 1 for item in items)
    official = adapter.aggregate([_result("5-BASE", [True, True]), _result("8-D20", [False, True])])
    rows = {row["task"]: row for row in official["tasks"]}
    assert rows["5-BASE"]["success_rate"] == 1.0 and rows["5-S01"]["episodes"] == 0
    assert official["groups"]["dynamic"] == {
        "instances": 1,
        "episodes": 2,
        "successes": 1,
        "success_rate": 0.5,
    }
    with pytest.raises(ValueError, match="unknown LIBERO-Pro2.0 instance"):
        adapter.aggregate([_result("8-D01", [True])])


def test_adapter_rejects_invalid_configuration(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="1 to 30 episodes"):
        _config(tmp_path, num_trials=31)
    with pytest.raises(ValueError, match="invalid LIBERO-Pro2.0"):
        _config(tmp_path, instances=("8-D06",))
    with pytest.raises(ValueError, match="unsupported"):
        _config(tmp_path, suite="libero_90")


def test_worker_process_passes_the_task_manifest_and_action_representation(tmp_path: Path) -> None:
    adapter = LiberoPro2BenchmarkAdapter(_config(tmp_path, trace=True, policy_encoding="msgpack"))
    context = SimpleNamespace(
        worker_id=3,
        gpu_device="0",
        replica_socket=tmp_path / "s.sock",
        queue_dir=tmp_path / "q",
        state_dir=tmp_path / "state",
        output_dir=tmp_path / "out",
        execution_contract=SimpleNamespace(action_representation="libero.absolute-eef-v1"),
    )
    spec = adapter.worker_process(context)
    command = list(spec.command)
    assert command[command.index("-m") + 1] == "roboscope_kit.runtime.benchmarks.libero_pro_2.worker"
    assert command[command.index("--task-manifest") + 1] == str(tmp_path / "assets" / "task_manifest.json")
    assert command[command.index("--action-representation") + 1] == "libero.absolute-eef-v1"
    assert command[command.index("--trace-dir") + 1] == str(tmp_path / "out" / "trace")
    assert spec.env["ROBOSCOPE_POLICY_ENCODING"] == "msgpack"
    assert spec.env["PYTHONPATH"].startswith(f"{tmp_path / 'sim'}:")


def test_factory_selects_instances_by_name(tmp_path: Path) -> None:
    manifest = load_benchmark_manifest(MANIFEST)
    factory = LiberoPro2BenchmarkFactory()
    full = factory.selection(_request(tmp_path), manifest)
    assert len(full.counts) == 84 and set(full.counts.values()) == {30}
    quick = factory.create(_request(tmp_path, quick_test=True), manifest)
    assert [i.key for i in quick.instances] == ["5-BASE"] and quick.config.num_trials == 1
    chosen = factory.create(_request(tmp_path, tasks=("8-D01", "5-S22"), episodes=3), manifest)
    assert [i.key for i in chosen.instances] == ["5-S22", "8-D01"] and chosen.config.num_trials == 3
    with pytest.raises(ValueError, match="has no task '8-D06'"):
        factory.selection(_request(tmp_path, tasks=("8-D06",)), manifest)
    probe = factory.create_probe(_request(tmp_path), manifest, concurrency=4)
    assert {i.task_id for i in probe.instances} == {
        TEST_TASKS["libero_10"][0]
    } and probe.config.video_mode == "none"


def test_self_test_checks_the_frozen_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "runtime"
    assets = root / "LIBERO-Pro2.0" / "assets"
    (root / "env" / "bin").mkdir(parents=True)
    (root / "env" / "bin" / "python").write_text("")
    (root / "LIBERO-Pro2.0" / "simulator-source").mkdir(parents=True)
    (root / "config").mkdir()
    (root / "config" / "config.yaml").write_text("")
    assets.mkdir(parents=True)
    tasks = []
    for suite in SUITES:
        for instance in suite_instances(suite):
            path = f"bddl/{suite}/{instance.key}.bddl"
            (assets / path).parent.mkdir(parents=True, exist_ok=True)
            (assets / path).write_text("(define)")
            tasks.append(
                {
                    "suite": suite,
                    "base_task_id": instance.task_id,
                    "case_id": instance.case_id,
                    "bddl_path": path,
                }
            )
    (assets / "task_manifest.json").write_text(json.dumps({"tasks": tasks}))
    (assets / "benchmark_split_v1.json").write_text(json.dumps({"splits": {"test": TEST_TASKS}}))
    monkeypatch.setattr(
        factory_module,
        "TASK_MANIFEST_SHA256",
        hashlib.sha256((assets / "task_manifest.json").read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        factory_module,
        "BENCHMARK_SPLIT_SHA256",
        hashlib.sha256((assets / "benchmark_split_v1.json").read_bytes()).hexdigest(),
    )
    manifest = replace(load_benchmark_manifest(MANIFEST), path=root / "benchmark-manifest.json")
    report = LiberoPro2BenchmarkFactory().self_test(manifest, tmp_path / "self-test")
    assert report["instances"]["libero_object"] == 86
    (assets / "task_manifest.json").write_text(json.dumps({"tasks": tasks[1:]}))
    with pytest.raises(RuntimeError, match="SHA-256"):
        LiberoPro2BenchmarkFactory().self_test(manifest, tmp_path / "self-test")


def test_shard_merge_sums_instance_rows(tmp_path: Path) -> None:
    adapter = LiberoPro2BenchmarkAdapter(_config(tmp_path, instances=("5-BASE", "8-D20")))
    first = adapter.aggregate([_result("5-BASE", [True])])
    second = adapter.aggregate([_result("5-BASE", [False]), _result("8-D20", [True, True])])
    merged = _merge_official("libero_pro_2", [first, second])
    rows = {row["task"]: row for row in merged["tasks"]}
    assert (rows["5-BASE"]["episodes"], rows["5-BASE"]["successes"]) == (2, 1)
    assert (rows["8-D20"]["episodes"], rows["8-D20"]["successes"]) == (2, 2)
    assert merged["groups"]["base"] == {"instances": 1, "episodes": 2, "successes": 1, "success_rate": 0.5}
    assert merged["groups"]["dynamic"] == {"instances": 1, "episodes": 2, "successes": 2, "success_rate": 1.0}
    assert merged["groups"]["static"]["episodes"] == 0
