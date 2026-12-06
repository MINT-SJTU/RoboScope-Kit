# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Cross-instance sharding: partition properties and the build each shard records."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from roboscope_kit import BenchmarkName
from roboscope_kit.runtime.benchmark.cli import _shard_kwargs
from roboscope_kit.runtime.benchmark.orchestrator import aggregate_standard_results
from roboscope_kit.runtime.benchmark.queue import WorkQueue, item_filename
from roboscope_kit.runtime.benchmark.run_cache import longest_first
from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.shard_merge import merge_shards
from roboscope_kit.runtime.benchmark.sharding import (
    plan_shard,
    resolve_shard_count,
    select_shard_items,
    shard_build,
)

REPOSITORY = Path(__file__).resolve().parents[3]


def _items(count: int, expected_results: int = 1) -> list[WorkItem]:
    return [
        WorkItem(
            ordinal=index,
            item_id=f"item-{index:06d}",
            group_id=f"group-{index // 5:04d}",
            payload={"index": index},
            expected_results=expected_results,
        )
        for index in range(count)
    ]


@pytest.mark.parametrize("shard_count", [1, 2, 3, 4, 7])
def test_shards_partition_the_workload_exactly(shard_count: int) -> None:
    items = _items(50)
    seen: dict[str, int] = {}
    for shard_index in range(shard_count):
        for item in select_shard_items(items, shard_index, shard_count):
            assert item.item_id not in seen, "shards must be disjoint"
            seen[item.item_id] = shard_index
    assert set(seen) == {item.item_id for item in items}, "shards must cover the workload"


def test_shard_count_derives_one_shard_per_episode_budget() -> None:
    assert resolve_shard_count(500, 500) == 1
    assert resolve_shard_count(501, 500) == 2
    assert resolve_shard_count(2500, 500) == 5


def test_select_shard_items_rejects_an_out_of_range_index() -> None:
    with pytest.raises(ValueError, match="out of range"):
        select_shard_items(_items(10), 2, 2)


def test_select_shard_items_rejects_a_shard_with_no_work() -> None:
    with pytest.raises(ValueError, match="selected no work items"):
        select_shard_items(_items(2), 2, 3)


def test_plan_shard_reports_the_full_total_not_the_shard_total() -> None:
    selected, metadata = plan_shard(_items(50), 1, 2, 500)
    assert len(selected) == 25
    assert metadata == {
        "index": 1,
        "count": 2,
        "explicit_count": True,
        "episodes_per_shard": 500,
        "full_total_records": 50,
    }


def test_plan_shard_records_the_build_it_is_given() -> None:
    build = {"kit_version": "0.8.0b7", "manifest_sha256": "a" * 64}
    _, metadata = plan_shard(_items(50), 0, 2, 500, build=build)
    assert metadata["build"] == build


def test_a_shard_run_records_the_kit_version_and_manifest(tmp_path: Path) -> None:
    """The shard build changes with the benchmark manifest's content."""

    path = tmp_path / "benchmark-manifest.json"
    path.write_text("{}", encoding="utf-8")
    manifest = SimpleNamespace(path=path)
    args = SimpleNamespace(shard_index=1, shard_count=2, shard_episodes=500)
    build = _shard_kwargs(args, manifest)["shard_build"]
    assert build == shard_build(manifest)
    assert set(build) == {"kit_version", "manifest_sha256"}
    path.write_text('{"changed": true}', encoding="utf-8")
    assert shard_build(manifest)["manifest_sha256"] != build["manifest_sha256"]
    assert _shard_kwargs(SimpleNamespace(shard_index=None), manifest) == {}


def test_plan_shard_derives_the_count_when_it_is_omitted() -> None:
    _, metadata = plan_shard(_items(1200), 0, None, 500)
    assert metadata["count"] == 3
    assert metadata["explicit_count"] is False


def _robomimic_test_manifest(tmp_path: Path) -> tuple[Path, object]:
    from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest

    source_path = REPOSITORY / "benchmarks" / "robomimic" / "benchmark-manifest.json"
    manifest_data = json.loads(source_path.read_text(encoding="utf-8"))
    fake_python = tmp_path / "python"
    fake_python.write_text("", encoding="utf-8")
    manifest_data["runtime"] = {"python": str(fake_python)}
    manifest_path = tmp_path / "benchmark-manifest.json"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    return manifest_path, load_benchmark_manifest(manifest_path)


def _write_reordered_robomimic_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    task_seconds_by_shard: tuple[dict[str, float], dict[str, float]],
) -> tuple[Path, list[Path], dict[str, object]]:
    from roboscope_kit.runtime.benchmark.registry import benchmark_factory
    from roboscope_kit.runtime.benchmarks.robomimic import adapter as robomimic_adapter
    from roboscope_kit.runtime.benchmarks.robomimic import tasks as robomimic_tasks

    manifest_path, manifest = _robomimic_test_manifest(tmp_path)

    # Align frozen initial-state digests with synthetic deterministic episode digests.
    updated_tasks = {}
    for task in robomimic_tasks.TASKS:
        expected_digest = robomimic_tasks.initial_states_sha256(
            (seed, f"{task.name}-init-{seed:04d}") for seed in range(robomimic_tasks.EPISODES_PER_TASK)
        )
        updated_tasks[task.name] = robomimic_tasks.RobomimicTask(
            name=task.name,
            env_name=task.env_name,
            robots=task.robots,
            horizon=task.horizon,
            object_dim=task.object_dim,
            initial_states_sha256=expected_digest,
            env_configuration=task.env_configuration,
        )
    monkeypatch.setattr(robomimic_tasks, "TASKS_BY_NAME", updated_tasks)
    monkeypatch.setattr(robomimic_adapter, "TASKS_BY_NAME", updated_tasks)

    request = SimpleNamespace(
        benchmark=BenchmarkName.ROBOMIMIC,
        suite="ph_low_dim",
        checkpoint_path=tmp_path / "ckpt",
        output_dir=tmp_path / "unused",
        episodes=None,
        quick_test=False,
        evaluation_config_path=None,
        tasks=None,
    )
    adapter = benchmark_factory(BenchmarkName.ROBOMIMIC).create(request, manifest)
    full_items = list(adapter.work_items())

    def result_for(item: WorkItem) -> WorkResult:
        task_name = item.payload["task"]
        horizon = updated_tasks[task_name].horizon
        records = tuple(
            EvaluationRecord(
                record_id=f"{task_name}-seed-{seed:04d}",
                success=(seed + len(task_name)) % 3 != 0,
                steps=17 if (seed + len(task_name)) % 3 != 0 else horizon,
                elapsed_s=0.25,
                metadata={
                    "task": task_name,
                    "seed": seed,
                    "initial_state_sha256": f"{task_name}-init-{seed:04d}",
                },
            )
            for seed in item.payload["seeds"]
        )
        return WorkResult(item.item_id, item.group_id, 0, records)

    whole_results = [result_for(item) for item in full_items]
    whole_official = adapter.aggregate(whole_results)
    assert whole_official["formal"] is True
    assert whole_official["initial_states_verified"] is True

    shard_dirs: list[Path] = []
    build = shard_build(manifest)
    for index, timings in enumerate(task_seconds_by_shard):
        selected, meta = plan_shard(full_items, index, len(task_seconds_by_shard), 500, build=build)
        reordered = longest_first(selected, timings)
        assert [item.item_id for item in reordered] != [item.item_id for item in selected]
        shard_dir = tmp_path / f"shard-{index}"
        completed = WorkQueue(shard_dir / "queue").completed_dir
        completed.mkdir(parents=True)
        shard_results = [result_for(item) for item in reordered]
        for item, res in zip(reordered, shard_results, strict=True):
            (completed / item_filename(item)).write_text(json.dumps(res.to_dict()), encoding="utf-8")
        total = sum(item.expected_results for item in reordered)
        partial_official = adapter.aggregate_partial(shard_results)
        assert partial_official["formal"] is False
        assert partial_official["partial"] is True
        assert "initial_states_verified" not in partial_official
        (shard_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "sdk_version": 1,
                    "benchmark": adapter.metadata(),
                    "items": [item.to_dict() for item in reordered],
                    "total_records": total,
                    "shard": meta,
                }
            ),
            encoding="utf-8",
        )
        (shard_dir / "result.json").write_text(
            json.dumps(
                {
                    "sdk_version": 1,
                    "benchmark": adapter.metadata(),
                    "shard": meta,
                    "result": aggregate_standard_results(shard_results, total),
                    "official_result": partial_official,
                }
            ),
            encoding="utf-8",
        )
        shard_dirs.append(shard_dir)
    return manifest_path, shard_dirs, whole_official


def test_merge_shards_accepts_reordered_items_and_restores_formal_robomimic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path, shard_dirs, whole_official = _write_reordered_robomimic_shards(
        tmp_path,
        monkeypatch,
        task_seconds_by_shard=(
            {"lift": 1.0, "can": 2.0, "square": 3.0, "transport": 4.0, "tool_hang": 5.0},
            {"lift": 5.0, "can": 4.0, "square": 3.0, "transport": 2.0, "tool_hang": 1.0},
        ),
    )
    merged = merge_shards(
        benchmark=BenchmarkName.ROBOMIMIC,
        suite="ph_low_dim",
        episodes=None,
        manifest_path=manifest_path,
        shard_dirs=shard_dirs,
    )
    assert merged["official_result"] == whole_official
    assert merged["official_result"]["formal"] is True
    assert merged["official_result"]["initial_states_verified"] is True
    assert merged["result"]["episodes"] == 250


def test_merge_shards_still_rejects_corrupted_reordered_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path, shard_dirs, _ = _write_reordered_robomimic_shards(
        tmp_path,
        monkeypatch,
        task_seconds_by_shard=(
            {"lift": 1.0, "can": 2.0, "square": 3.0, "transport": 4.0, "tool_hang": 5.0},
            {"lift": 5.0, "can": 4.0, "square": 3.0, "transport": 2.0, "tool_hang": 1.0},
        ),
    )
    manifest_file = shard_dirs[0] / "manifest.json"
    original = json.loads(manifest_file.read_text(encoding="utf-8"))

    # Duplicate ordinal collision.
    dup_ordinal = copy.deepcopy(original)
    dup_ordinal["items"][1]["ordinal"] = dup_ordinal["items"][0]["ordinal"]
    manifest_file.write_text(json.dumps(dup_ordinal), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree with the deterministic shard partition"):
        merge_shards(
            benchmark=BenchmarkName.ROBOMIMIC,
            suite="ph_low_dim",
            episodes=None,
            manifest_path=manifest_path,
            shard_dirs=shard_dirs,
        )

    # Tampered payload field.
    bad_payload = copy.deepcopy(original)
    bad_payload["items"][0]["payload"]["seeds"] = [99]
    manifest_file.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree with the deterministic shard partition"):
        merge_shards(
            benchmark=BenchmarkName.ROBOMIMIC,
            suite="ph_low_dim",
            episodes=None,
            manifest_path=manifest_path,
            shard_dirs=shard_dirs,
        )

    # Duplicate item id with matching length.
    dup_item = copy.deepcopy(original)
    dup_item["items"][1] = {**dup_item["items"][0], "ordinal": dup_item["items"][1]["ordinal"]}
    manifest_file.write_text(json.dumps(dup_item), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree with the deterministic shard partition"):
        merge_shards(
            benchmark=BenchmarkName.ROBOMIMIC,
            suite="ph_low_dim",
            episodes=None,
            manifest_path=manifest_path,
            shard_dirs=shard_dirs,
        )


def test_robomimic_aggregate_marks_incomplete_results_non_formal(
    tmp_path: Path,
) -> None:
    from roboscope_kit.runtime.benchmark.registry import benchmark_factory

    _, manifest = _robomimic_test_manifest(tmp_path)
    request = SimpleNamespace(
        benchmark=BenchmarkName.ROBOMIMIC,
        suite="ph_low_dim",
        checkpoint_path=tmp_path / "ckpt",
        output_dir=tmp_path / "out",
        episodes=None,
        quick_test=False,
        evaluation_config_path=None,
        tasks=None,
    )
    adapter = benchmark_factory(BenchmarkName.ROBOMIMIC).create(request, manifest)
    assert adapter.config.formal is True
    empty_official = adapter.aggregate([])
    assert empty_official["formal"] is False
    assert "initial_states_verified" not in empty_official
