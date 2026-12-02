# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Simulator-free unit tests for the BEHAVIOR Challenge 2026 integration."""

from __future__ import annotations

from pathlib import Path

import pytest

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkResult
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
from roboscope_kit.runtime.benchmarks.behavior.adapter import (
    BehaviorBenchmarkAdapter,
    BehaviorRuntimeConfig,
    complete_merged_result,
)
from roboscope_kit.runtime.benchmarks.behavior.factory import BehaviorBenchmarkFactory
from roboscope_kit.runtime.benchmarks.behavior.tasks import (
    BEHAVIOR_1K_COMMIT,
    INSTANCES_PER_TASK,
    MAX_STEPS,
    PROTOCOL_VERSION,
    PYTHON_HASH_SEED,
    QUICK_TEST_TASK,
    RGB224_SUITE,
    SUITE,
    SUITE_OBSERVATIONS,
    TASK_IDS,
    TASK_NAMES,
    episode_id_for,
    instance_id,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "benchmarks" / "behavior" / "benchmark-manifest.json"


def _work_result(
    task: str,
    index: int,
    *,
    suite: str = RGB224_SUITE,
    success: bool = False,
    q_score: float = 0.5,
    steps: int | None = None,
    termination: str | None = None,
) -> WorkResult:
    if termination is None:
        termination = "success" if success else "max_steps"
    if steps is None:
        steps = 100 if success else MAX_STEPS[task] + 1
    if success:
        q_score = 1.0
    record = EvaluationRecord(
        record_id=episode_id_for(task, index),
        success=success,
        steps=steps,
        elapsed_s=12.5,
        metadata={
            "task": task,
            "instance_index": index,
            "instance_id": instance_id(index),
            "protocol": PROTOCOL_VERSION,
            "behavior_1k_commit": BEHAVIOR_1K_COMMIT,
            "python_hash_seed": PYTHON_HASH_SEED,
            "max_steps": MAX_STEPS[task],
            "suite": suite,
            "env_wrapper": SUITE_OBSERVATIONS[suite].env_wrapper,
            "termination": termination,
            "q_score": q_score,
            "scene_load_s": 10.0,
            "inference_wait_s": 2.0,
            "observation_s": 0.5,
        },
    )
    return WorkResult(
        item_id=episode_id_for(task, index),
        group_id=task,
        worker_id=0,
        records=(record,),
    )


def test_frozen_task_catalog_invariants():
    assert len(TASK_NAMES) == 100
    assert len(set(TASK_NAMES)) == 100
    assert QUICK_TEST_TASK in TASK_NAMES
    assert set(TASK_IDS) == set(TASK_NAMES)
    assert set(TASK_IDS.values()) == set(range(100))
    assert set(MAX_STEPS) == set(TASK_NAMES)
    assert all(limit > 0 for limit in MAX_STEPS.values())
    assert [instance_id(i) for i in range(INSTANCES_PER_TASK)] == list(range(301, 311))


def test_factory_selection_and_validation(tmp_path):
    factory = BehaviorBenchmarkFactory()
    manifest = load_benchmark_manifest(MANIFEST_PATH)

    def _req(suite: str, *, episodes: int | None = None, quick_test: bool = False, tasks=None):
        return BenchmarkRunRequest(
            benchmark=BenchmarkName.BEHAVIOR,
            suite=suite,
            checkpoint_path=tmp_path / "ckpt",
            output_dir=tmp_path / "out",
            episodes=episodes,
            quick_test=quick_test,
            tasks=tasks,
        )

    full = factory.selection(_req(SUITE), manifest)
    assert len(full.tasks) == 100 and full.episodes == 10 and not full.partial

    quick = factory.selection(_req(RGB224_SUITE, quick_test=True), manifest)
    assert quick.tasks == (QUICK_TEST_TASK,) and quick.episodes == 1 and quick.partial

    subset = factory.selection(
        _req(RGB224_SUITE, tasks=("turning_on_radio", "sweeping_garage"), episodes=2),
        manifest,
    )
    assert subset.tasks == ("turning_on_radio", "sweeping_garage") and subset.episodes == 2

    with pytest.raises(ValueError, match="does not support suite"):
        factory.validate_suite("unknown_suite")
    with pytest.raises(ValueError):
        factory.selection(_req(SUITE, episodes=11), manifest)


def test_adapter_aggregate_separates_q_score_and_success_and_checks_contract(tmp_path):
    adapter = BehaviorBenchmarkAdapter(
        BehaviorRuntimeConfig(
            python=tmp_path / "python",
            data_path=tmp_path / "data",
            suite=RGB224_SUITE,
            tasks=("turning_on_radio", "sweeping_garage"),
            instances_per_task=2,
        )
    )
    results = [
        _work_result("turning_on_radio", 0, success=True, q_score=1.0),
        _work_result("turning_on_radio", 1, success=False, q_score=0.5),
        _work_result("sweeping_garage", 0, success=False, q_score=0.0),
        _work_result("sweeping_garage", 1, success=False, q_score=0.5),
    ]
    summary = adapter.aggregate(results)
    assert summary["formal"] is False
    assert summary["metric"] == "q_score"
    assert summary["mean_q_score"] == pytest.approx(0.5)
    assert summary["mean_success_rate"] == pytest.approx(0.25)
    by_task = {row["task"]: row for row in summary["tasks"]}
    assert by_task["turning_on_radio"]["mean_q_score"] == pytest.approx(0.75)
    assert by_task["turning_on_radio"]["success_rate"] == pytest.approx(0.5)

    # Duplicate record is rejected.
    with pytest.raises(RuntimeError, match="duplicate"):
        adapter.aggregate([results[0], results[0], results[2], results[3]])

    # Inconsistent termination/success is rejected.
    bad = _work_result("turning_on_radio", 1, success=False, q_score=0.5, termination="success")
    with pytest.raises(RuntimeError, match="inconsistent termination"):
        adapter.aggregate([results[0], bad, results[2], results[3]])


def test_complete_merged_result_recomputes_mean_q_and_rejects_duplicates():
    official = {
        "tasks": [
            {
                "task": "turning_on_radio",
                "episodes": 2,
                "successes": 1,
                "success_rate": 0.5,
                "score_sum": 1.5,
                "mean_q_score": 0.0,
            },
            {
                "task": "sweeping_garage",
                "episodes": 2,
                "successes": 0,
                "success_rate": 0.0,
                "score_sum": 0.5,
                "mean_q_score": 0.0,
            },
        ]
    }
    partials = [
        {
            "episodes": [
                {"task": "turning_on_radio", "instance_id": 301},
                {"task": "sweeping_garage", "instance_id": 301},
            ]
        },
        {
            "episodes": [
                {"task": "turning_on_radio", "instance_id": 302},
                {"task": "sweeping_garage", "instance_id": 302},
            ]
        },
    ]
    merged = complete_merged_result(official, partials)
    by_task = {row["task"]: row for row in merged["tasks"]}
    assert by_task["turning_on_radio"]["mean_q_score"] == pytest.approx(0.75)
    assert by_task["sweeping_garage"]["mean_q_score"] == pytest.approx(0.25)
    assert merged["mean_q_score"] == pytest.approx(0.5)
    assert merged["mean_success_rate"] == pytest.approx(0.25)
    assert merged["formal"] is False

    # Duplicate episode across shards must be rejected.
    dup_partials = [
        {"episodes": [{"task": "turning_on_radio", "instance_id": 301}]},
        {"episodes": [{"task": "turning_on_radio", "instance_id": 301}]},
    ]
    with pytest.raises(ValueError, match="more than once"):
        complete_merged_result(
            {
                "tasks": [
                    {
                        "task": "turning_on_radio",
                        "episodes": 2,
                        "successes": 0,
                        "success_rate": 0.0,
                        "score_sum": 0.0,
                    }
                ]
            },
            dup_partials,
        )
