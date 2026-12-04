"""Failed-episode selection from completed run artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark.rerun import RerunAdapter, load_failed_items
from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkItem, WorkResult


def _item(name: str, *, count: int = 1) -> WorkItem:
    return WorkItem(
        ordinal=0, item_id=f"item-{name}", group_id="reach_near",
        payload={"seed": name}, expected_results=count,
    )


def _record(name: str, success: bool) -> EvaluationRecord:
    return EvaluationRecord(
        record_id=f"record-{name}", success=success, steps=1, elapsed_s=0.0,
    )


def _result(item: WorkItem, *records: EvaluationRecord) -> WorkResult:
    return WorkResult(
        item_id=item.item_id, group_id=item.group_id, worker_id=0, records=records,
    )


def _source(
    path: Path, items: tuple[WorkItem, ...], results: tuple[WorkResult, ...],
    *, suite: str = "reach", benchmark: str = "toy", selection: dict | None = None,
    quick_test: bool = False,
) -> Path:
    path.mkdir(parents=True)
    completed = path / "queue/completed"
    completed.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps({
        "items": [item.to_dict() for item in items],
    }), encoding="utf-8")
    (path / "result.json").write_text(json.dumps({
        "benchmark": {"benchmark": benchmark, "suite": suite},
        "selection": selection or {},
        "autotune": {"mode": "quick-test" if quick_test else "fixed"},
        "result": {"state": "complete"},
        "record_success": {
            record.record_id: record.success
            for item in results for record in item.records
        },
    }), encoding="utf-8")
    for index, result in enumerate(results):
        (completed / f"item-{index:06d}-test.json").write_text(
            json.dumps(result.to_dict()), encoding="utf-8",
        )
    return path


def test_selects_only_failed_records_and_marks_aggregate_partial(tmp_path: Path) -> None:
    first, second, third = (_item(name) for name in ("a", "b", "c"))
    items = (first, second, third)
    source = _source(tmp_path / "source", items, (
        _result(first, _record("a", True)),
        _result(second, _record("b", False)),
        _result(third, _record("c", True)),
    ))
    selected = load_failed_items(source / "result.json", BenchmarkName.TOY, "reach", items, tmp_path / "out")
    assert selected.item_ids == (second.item_id,)
    assert selected.record_ids == ("record-b",)
    adapter = SimpleNamespace(
        work_items=lambda: items,
        aggregate=lambda results: {"formal": True, "episodes": len(results)},
        metadata=lambda: {"benchmark": "toy"},
    )
    rerun = RerunAdapter(adapter, selected.item_ids)
    assert rerun.work_items() == (second,)
    assert rerun.aggregate((_result(second, _record("b", False)),)) == {
        "formal": False, "episodes": 1,
    }
    assert rerun.metadata() == {"benchmark": "toy", "formal": False}


def test_grouped_item_with_mixed_outcomes_is_refused(tmp_path: Path) -> None:
    item = _item("group", count=2)
    source = _source(tmp_path / "source", (item,), (
        _result(item, _record("a", False), _record("b", True)),
    ))
    with pytest.raises(ValueError, match="mixes failed"):
        load_failed_items(source, BenchmarkName.TOY, "reach", (item,), tmp_path / "out")


def test_grouped_item_with_only_failures_is_selected_whole(tmp_path: Path) -> None:
    item = _item("group", count=2)
    source = _source(tmp_path / "source", (item,), (
        _result(item, _record("a", False), _record("b", False)),
    ))
    selected = load_failed_items(source, BenchmarkName.TOY, "reach", (item,), tmp_path / "out")
    assert selected.item_ids == (item.item_id,)
    assert selected.record_ids == ("record-a", "record-b")


def test_changed_work_item_and_same_output_directory_are_refused(tmp_path: Path) -> None:
    item = _item("a")
    source = _source(tmp_path / "source", (item,), (_result(item, _record("a", False)),))
    changed = WorkItem(
        ordinal=0, item_id=item.item_id, group_id=item.group_id,
        payload={"seed": "different"},
    )
    with pytest.raises(ValueError, match="differs from the current"):
        load_failed_items(source, BenchmarkName.TOY, "reach", (changed,), tmp_path / "out")
    with pytest.raises(ValueError, match="--output-dir must differ"):
        load_failed_items(source, BenchmarkName.TOY, "reach", (item,), source)
    with pytest.raises(ValueError, match="--output-dir must differ"):
        load_failed_items(source, BenchmarkName.TOY, "reach", (item,), source / "new-run")


def test_zero_failures_and_multi_suite_parent(tmp_path: Path) -> None:
    item = _item("a")
    parent = tmp_path / "multi"
    _source(parent / "other", (item,), (_result(item, _record("other", True)),), suite="other")
    source = _source(parent / "reach", (item,), (_result(item, _record("a", True)),))
    selected = load_failed_items(parent, BenchmarkName.TOY, "reach", (item,), tmp_path / "out")
    assert selected.source_result == source / "result.json"
    assert selected.item_ids == selected.record_ids == ()


def test_missing_completed_item_is_refused(tmp_path: Path) -> None:
    item = _item("a")
    source = _source(tmp_path / "source", (item,), ())
    with pytest.raises(ValueError, match="does not cover"):
        load_failed_items(source, BenchmarkName.TOY, "reach", (item,), tmp_path / "out")


@pytest.mark.parametrize("quick_test", [False, True], ids=["reduced", "quick-test"])
def test_robotwin_rerun_restores_source_workload(tmp_path: Path, monkeypatch, quick_test: bool) -> None:
    import sys
    from dataclasses import replace

    from roboscope_kit.runtime.benchmark import cli
    from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
    from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
    from roboscope_kit.runtime.benchmarks.robotwin import factory as robotwin

    root = Path(__file__).resolve().parents[3]
    manifest = load_benchmark_manifest(root / "benchmarks/robotwin/benchmark-manifest.json")
    monkeypatch.setattr(robotwin, "validate_seed_cache_generation", lambda **kw: {
        "generation_digest": kw["generation_dir"].name,
    })
    factory = robotwin.RoboTwinBenchmarkFactory()
    request = BenchmarkRunRequest(
        benchmark=BenchmarkName.ROBOTWIN, suite="demo_randomized", checkpoint_path=tmp_path,
        output_dir=tmp_path / "source", tasks=("adjust_bottle",), episodes=1, quick_test=quick_test,
    )
    items = tuple(factory.create(request, manifest).work_items())
    (item,) = items
    record = _record("failed-episode", False)
    source = _source(
        request.output_dir, items, (_result(item, record),), benchmark="robotwin", suite=request.suite,
        selection=factory.selection(request, manifest).describe(), quick_test=quick_test,
    )
    config = tmp_path / "policy.json"
    config.write_text(json.dumps({
        "schema_version": 2, "command": [sys.executable, "policy.py"], "cwd": str(tmp_path),
    }), encoding="utf-8")
    args = cli.parse_args([
        "--benchmark", "robotwin", "--suite", request.suite,
        "--benchmark-manifest", str(manifest.path),
        "--checkpoint-source", str(tmp_path), "--policy-config", str(config),
        "--rerun-failed", str(source), "--output-dir", str(tmp_path / "rerun"),
    ])
    _, _, _, selected = cli._check_evaluation(args, BenchmarkName.ROBOTWIN, manifest, factory)
    restored = selected.rerun.source_request
    assert restored.tasks == request.tasks
    assert restored.episodes == 1
    assert restored.quick_test is quick_test
    assert tuple(factory.create(restored, manifest).work_items()) == items

    # A failed rerun uses fixed K/g, but must retain the original quick-test/episode semantics.
    repeated_source = _source(
        tmp_path / "failed-rerun", items, (_result(item, record),),
        benchmark="robotwin", suite=request.suite, selection=selected.describe(),
    )
    args.rerun_failed = repeated_source
    _, _, _, repeated = cli._check_evaluation(args, BenchmarkName.ROBOTWIN, manifest, factory)
    assert tuple(factory.create(repeated.rerun.source_request, manifest).work_items()) == items
    assert repeated.rerun.source_request.quick_test is quick_test

    # Restoring workload sizes must not bypass a changed seed in the current benchmark.
    changed = replace(manifest, defaults={**manifest.defaults, "seed": 99})
    with pytest.raises(ValueError, match="differs from the current"):
        cli._check_evaluation(args, BenchmarkName.ROBOTWIN, changed, factory)


@pytest.mark.parametrize("field,value", [
    ("tasks", []), ("tasks", [1]), ("episodes", True), ("episodes", 0), ("quick_test", "false"),
])
def test_invalid_saved_workload_is_refused(tmp_path: Path, field: str, value) -> None:
    from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
    from roboscope_kit.runtime.benchmark.rerun import restore_rerun_request

    workload = {"tasks": None, "episodes": 1, "quick_test": False, field: value}
    item = _item("a")
    source = _source(
        tmp_path / "source", (item,), (_result(item, _record("a", False)),),
        selection={"source_workload": workload},
    )
    request = BenchmarkRunRequest(BenchmarkName.TOY, "reach", tmp_path, tmp_path / "out", None, False)
    with pytest.raises(ValueError, match="source workload"):
        restore_rerun_request(source, request)
