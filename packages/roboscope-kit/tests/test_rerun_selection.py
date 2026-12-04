"""Failed-record planning, source integrity, and benchmark-specific rerun semantics."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_eval_selection import runtime as runtime

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import cli
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.orchestrator import aggregate_standard_results
from roboscope_kit.runtime.benchmark.registry import benchmark_factory
from roboscope_kit.runtime.benchmark.rerun import (
    load_rerun_source,
    overlaps_source,
    restore_rerun_request,
)
from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkItem, WorkResult


def _source(path, *, records=(("a", True), ("b", False)), merged=False):
    path.mkdir()
    items = [WorkItem(i, key, "task", {}, 1) for i, (key, _) in enumerate(records)]
    results = [
        WorkResult(key, "task", 0, (EvaluationRecord(key, success, 1, 0.0),))
        for key, success in records
    ]
    document = {
        "benchmark": {"benchmark": "toy", "suite": "reach"},
        "record_success": dict(records),
        "result": aggregate_standard_results(results, len(records)),
        "selection": {},
    }
    if merged:
        document["merged"] = True
    elif records:
        (path / "manifest.json").write_text(json.dumps({"items": [i.to_dict() for i in items]}))
        completed = path / "queue/completed"
        completed.mkdir(parents=True)
        for index, result in enumerate(results):
            (completed / f"item-{index:06d}-test.json").write_text(json.dumps(result.to_dict()))
    (path / "result.json").write_text(json.dumps(document))
    return path


def _request(tmp_path, output=None):
    return BenchmarkRunRequest(
        BenchmarkName.TOY, "reach", tmp_path, output or tmp_path / "out", None, False,
    )


@pytest.mark.parametrize("merged", [False, True])
def test_source_ledger_supports_run_and_merge_without_changing_artifacts(tmp_path, merged):
    source = _source(tmp_path / "source", merged=merged)
    original = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    selected = load_rerun_source(source, _request(tmp_path))
    assert selected.failed_record_ids == ("b",)
    assert selected.kind == ("merge" if merged else "run")
    assert original == {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}


def test_zero_episode_source_without_queue_is_reusable(tmp_path):
    source = _source(tmp_path / "zero", records=())
    assert load_rerun_source(source, _request(tmp_path)).failed_record_ids == ()


@pytest.mark.parametrize("change", ["missing", "nonboolean", "outcome", "incomplete", "duplicate"])
def test_invalid_source_is_rejected(tmp_path, change):
    source = _source(tmp_path / "source")
    path = source / "result.json"
    document = json.loads(path.read_text())
    if change == "missing":
        del document["record_success"]
    elif change == "nonboolean":
        document["record_success"]["b"] = 0
    elif change == "outcome":
        document["record_success"]["b"] = True
    elif change == "incomplete":
        document["result"]["state"] = "running"
    else:
        completed = source / "queue/completed"
        row = json.loads(next(completed.glob("*.json")).read_text())
        (completed / "item-999999-test.json").write_text(json.dumps(row))
    path.write_text(json.dumps(document))
    with pytest.raises((ValueError, RuntimeError)):
        load_rerun_source(source, _request(tmp_path))


def test_source_queue_must_cover_manifest(tmp_path):
    source = _source(tmp_path / "source")
    next((source / "queue/completed").glob("*.json")).unlink()
    with pytest.raises(ValueError, match="does not cover"):
        load_rerun_source(source, _request(tmp_path))


def test_source_output_overlap_protects_ancestors_and_descendants(tmp_path):
    source = _source(tmp_path / "source")
    for output in (source, source / "new", tmp_path):
        assert overlaps_source(output, source)
        with pytest.raises(ValueError, match="--output-dir"):
            load_rerun_source(source, _request(tmp_path, output))
    assert not overlaps_source(tmp_path / "other", source)


def test_multi_suite_source_parent(tmp_path):
    parent = tmp_path / "multi"
    parent.mkdir()
    source = _source(parent / "reach")
    assert load_rerun_source(parent, _request(tmp_path)).result_path == source / "result.json"


@pytest.mark.parametrize("field,value", [
    ("tasks", []), ("tasks", [1]), ("episodes", True), ("episodes", 0), ("quick_test", "false"),
])
def test_invalid_saved_workload_is_refused(tmp_path, field, value):
    source = _source(tmp_path / "source")
    p = source / "result.json"
    document = json.loads(p.read_text())
    document["selection"]["source_workload"] = {
        "tasks": None, "episodes": 1, "quick_test": False, field: value,
    }
    p.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="source workload"):
        restore_rerun_request(source, _request(tmp_path))


# Explicit episode identities, independently of the factories' planners.
@pytest.mark.parametrize("name,suite,record_id,payload", [
    ("toy", "reach", "reach_near-seed-0003", {"seeds": [3]}),
    ("calvin", "D", "sequence-0017", {"start_sequence": 17, "num_sequences": 1}),
    ("libero", "libero_spatial", "task-0003-episode-0007", {"task_id": 3, "start_episode": 7}),
    ("libero_plus", "libero_spatial", "task-0003-episode-0000", {"task_id": 3}),
    ("libero_pro", "libero_spatial", "task-0003-episode-0007", {"task_id": 3, "start_episode": 7}),
    ("robomimic", "ph", "lift-seed-0003", {"seeds": [3]}),
    ("robotwin", "demo_randomized", "demo_randomized-adjust_bottle-episode-0007", {"episode_start": 7}),
    ("roboinf", "test", "case-017", {}),
    ("rlbench", "peract_18", "open_drawer-episode-07", {"task": "open_drawer", "episodes": [7]}),
])
def test_factories_plan_individual_failed_records(runtime, name, suite, record_id, payload):
    factory, manifest = benchmark_factory(BenchmarkName(name)), runtime.load(name)
    # Suites with derived names are resolved from their shipped manifest below.
    if suite not in manifest.supported_suites[BenchmarkName(name)]:
        suite = manifest.supported_suites[BenchmarkName(name)][0]
    request = runtime.request(name, suite)
    rerun = factory.create_rerun(request, manifest, (record_id,))
    (item,) = rerun.work_items()
    assert item.expected_results == 1
    assert rerun.executed_record_ids == (record_id,)
    assert rerun.granularity == "episode"
    for key, value in payload.items():
        assert item.payload[key] == value
    metadata = rerun.metadata()
    for key in ("formal", "formal_selection", "full_suite", "full_profile", "complete_named_suite"):
        assert not metadata.get(key, False)
    if name == "rlbench":
        assert "segments" not in item.payload and item.group_id == "open_drawer"


def test_simpler_env_scopes_variant_metadata_and_episode_selection(runtime):
    name = BenchmarkName.SIMPLER_ENV
    factory, manifest = benchmark_factory(name), runtime.load(name.value)
    suite = manifest.supported_suites[name][0]
    request = runtime.request(name.value, suite)
    item = factory.create(request, manifest).work_items()[17]
    rerun = factory.create_rerun(request, manifest, (item.item_id,))
    assert rerun.executed_record_ids == (item.item_id,)
    assert rerun.config.episodes == 1
    assert len(rerun.config.selection) == 1
    assert rerun.metadata()["formal_selection"] is False


def test_robodojo_passes_only_failed_layout_ids_and_warns(runtime):
    name = BenchmarkName.ROBODOJO
    factory, manifest = benchmark_factory(name), runtime.load(name.value)
    suite = manifest.supported_suites[name][0]
    request = runtime.request(name.value, suite, tasks=("align_blocks",), episodes=30)
    original = factory.create(request, manifest).work_items()[0]
    task, seed = original.payload["task"], original.payload["seed"]
    ids = (f"{task}-{seed}-0001", f"{task}-{seed}-0026")
    rerun = factory.create_rerun(request, manifest, ids)
    assert [item.payload["layout_ids"] for item in rerun.items] == [[1], [26]]
    assert set(rerun.executed_record_ids) == set(ids)
    assert "first frame" in factory.selection(request, manifest).inexact


@pytest.mark.parametrize("name", ["metaworld", "robocasa365", "maniskill"])
def test_group_rerun_retains_passed_members_and_scopes_tasks(runtime, name):
    factory, manifest = benchmark_factory(BenchmarkName(name)), runtime.load(name)
    suite = manifest.supported_suites[BenchmarkName(name)][0]
    request = runtime.request(name, suite)
    original = factory.create(request, manifest)
    items = tuple(original.work_items())
    # A later vector group tests preservation of the original lane and episode offsets.
    item = items[1] if name == "maniskill" else items[0]
    if name == "maniskill":
        seed = item.payload["seeds"][1]
        start = item.payload["episode_start"]
        failed = f"{item.group_id}-episode-{start + 1:06d}-seed-{seed}"
    elif name == "metaworld":
        failed = f"{item.group_id}-goal-01"
    else:
        from roboscope_kit.runtime.benchmarks.robocasa365.protocol import ROLLOUT_LABEL_BASE
        failed = f"{item.group_id}-rollout-{ROLLOUT_LABEL_BASE + 1}"
    rerun = factory.create_rerun(request, manifest, (failed,))
    assert rerun.items == (item,)
    assert failed in rerun.executed_record_ids
    assert len(rerun.executed_record_ids) == item.expected_results > 1
    assert rerun.granularity == ("vector_group" if name == "maniskill" else "task")
    if name == "maniskill":
        assert len(rerun.config.profiles) == 1
        assert rerun.config.profiles[0]["seeds"] == item.payload["seeds"]
        assert rerun.config.envs_per_worker == 10
        assert rerun.adapter.work_items() == (item,)
    else:
        assert rerun.config.tasks == (item.group_id,)


def test_robocasa365_aggregate_does_not_average_unrun_tasks(runtime):
    from test_robocasa365 import _result

    factory, manifest = benchmark_factory(BenchmarkName.ROBOCASA365), runtime.load("robocasa365")
    request = runtime.request("robocasa365", "target50", episodes=5)
    item = factory.create(request, manifest).work_items()[0]
    result = _result(item)
    failed = next(record.record_id for record in result.records if not record.success)
    rerun = factory.create_rerun(request, manifest, (failed,))
    output = rerun.aggregate((result,))
    assert output["full_suite"] is False
    assert len(output["tasks"]) == 1
    assert output["coverage"] == {"expected": 5, "completed": 5, "complete": True}


def test_roboinf_scoped_adapter_aggregates_only_selected_cases(runtime):
    factory, manifest = benchmark_factory(BenchmarkName.ROBOINF), runtime.load("roboinf")
    request = runtime.request("roboinf", "test")
    rerun = factory.create_rerun(request, manifest, ("case-017",))
    (item,) = rerun.items
    task = rerun.adapter.rows[0]["task"]
    record = EvaluationRecord("case-017", False, 100, 0.0, {
        "task": task, "domain": "test", "case_id": "case-017",
        "task_success": False, "instruction_success": False,
    })
    output = rerun.aggregate((WorkResult(item.item_id, item.group_id, 0, (record,)),))
    assert output["formal"] is False
    assert output["tasks"][task]["cases"] == 1


def test_robocasa_is_refused_without_constructing_adapter(runtime, monkeypatch):
    factory, manifest = benchmark_factory(BenchmarkName.ROBOCASA), runtime.load("robocasa")
    request = runtime.request("robocasa", manifest.supported_suites[BenchmarkName.ROBOCASA][0])
    monkeypatch.setattr(factory, "create", lambda *_: pytest.fail("must reject before creating adapter"))
    with pytest.raises(ValueError, match="reset.*unseeded.*--tasks"):
        factory.create_rerun(request, manifest, ("anything",))


def test_unknown_record_is_refused(runtime):
    factory, manifest = benchmark_factory(BenchmarkName.TOY), runtime.load("toy")
    with pytest.raises(ValueError, match="not in the current benchmark"):
        factory.create_rerun(runtime.request("toy", "reach"), manifest, ("unknown",))


def test_metaworld_preflight_uses_resolved_config_before_output_exists(runtime, tmp_path):
    factory, manifest = benchmark_factory(BenchmarkName.METAWORLD), runtime.load("metaworld")
    request = runtime.request("metaworld", "mt50", tasks=("reach-v3",), episodes=2)
    adapter = factory.create(request, manifest)
    item = adapter.work_items()[0]
    source = tmp_path / "metaworld-source"
    source.mkdir()
    records = tuple(EvaluationRecord(f"reach-v3-goal-{i:02d}", i == 0, 500, 0.0) for i in range(2))
    result = WorkResult(item.item_id, item.group_id, 0, records)
    completed = source / "queue/completed"
    completed.mkdir(parents=True)
    (completed / "item-000000-test.json").write_text(json.dumps(result.to_dict()))
    (source / "manifest.json").write_text(json.dumps({"items": [item.to_dict()]}))
    (source / "result.json").write_text(json.dumps({
        "benchmark": adapter.metadata(), "selection": factory.selection(request, manifest).describe(),
        "record_success": {r.record_id: r.success for r in records},
        "result": aggregate_standard_results((result,), 2),
    }))
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({
        "schema_version": 2, "command": [sys.executable, "policy.py"], "cwd": str(tmp_path),
    }))
    args = cli.parse_args([
        "--benchmark", "metaworld", "--suite", "mt50", "--benchmark-manifest", str(manifest.path),
        "--checkpoint-source", str(tmp_path), "--policy-config", str(policy),
        "--rerun-failed", str(source), "--output-dir", str(tmp_path / "rerun"),
    ])
    request.evaluation_config_path.unlink()
    _, _, _, selection = cli._check_evaluation(args, BenchmarkName.METAWORLD, manifest, factory)
    assert selection.rerun.failed_record_ids == ("reach-v3-goal-01",)
    assert selection.rerun.executed_record_ids == ("reach-v3-goal-00", "reach-v3-goal-01")
    assert not args.output_dir.exists()


@pytest.mark.parametrize("quick", [False, True])
def test_robotwin_preserves_reduced_source_workload_and_instructions(runtime, tmp_path, quick):
    factory, manifest = benchmark_factory(BenchmarkName.ROBOTWIN), runtime.load("robotwin")
    request = runtime.request(
        "robotwin", "demo_randomized", tasks=("adjust_bottle",), episodes=2, quick_test=quick,
    )
    adapter = factory.create(request, manifest)
    rerun = factory.create_rerun(request, manifest, ("demo_randomized-adjust_bottle-episode-0000",))
    original = next(item for item in adapter.work_items() if item.payload["episode_start"] == 0)
    for key in ("total_episodes", "instruction_seed_limit", "seed", "suite"):
        assert rerun.items[0].payload[key] == original.payload[key]


@pytest.mark.parametrize("explicit,defaults,cached,expected", [
    ((7, 3), (4, 2), (10, 4), (5, 3)),
    (None, (4, 2), (10, 4), (4, 2)),
    (None, None, (10, 4), (5, 4)),
    (None, None, None, (1, 1)),
])
def test_rerun_concurrency_priority_and_item_cap(
    runtime, monkeypatch, explicit, defaults, cached, expected,
):
    from roboscope_kit.runtime.benchmark.selection import Selection

    manifest = runtime.load("toy")
    values = {key: value for key, value in manifest.defaults.items()
              if key not in ("concurrency", "replicas")}
    if defaults:
        values.update(concurrency=defaults[0], replicas=defaults[1])
    manifest = replace(manifest, defaults=values)
    rerun = SimpleNamespace(item_ids=tuple(str(i) for i in range(5)))
    selection = Selection({"reach_near": 5}, {"reach_near": 10}, rerun=rerun)
    args = cli.parse_args([
        "--benchmark", "toy", "--suite", "reach", "--output-dir", str(runtime.tmp / "out"),
        "--benchmark-manifest", str(manifest.path),
    ])
    if explicit:
        args.concurrency, args.replicas = explicit
    monkeypatch.setattr(cli, "_check_evaluation", lambda *_: (None, None, None, selection))
    monkeypatch.setattr(cli, "detect_gpu_devices", lambda: ())
    reads = []

    def cache(*_, **kwargs):
        reads.append(kwargs)
        return SimpleNamespace(reusable_selection=lambda: (
            {"k": cached[0], "g": cached[1]} if cached else None
        ))

    monkeypatch.setattr(cli, "_open_run_cache", cache)
    cli._preflight_evaluation(args, BenchmarkName.TOY, manifest, object())
    assert (args.concurrency, args.replicas) == expected
    assert bool(reads) is (explicit is None and defaults is None)
    assert all(read["read_rerun"] for read in reads)


def test_rerun_cache_reads_full_configuration_without_writes(runtime, tmp_path, monkeypatch):
    from roboscope_kit.runtime.benchmark.run_cache import RunCache
    from roboscope_kit.runtime.benchmark.selection import Selection

    monkeypatch.setenv("ROBOSCOPE_RUN_CACHE_DIR", str(tmp_path / "cache"))
    manifest = runtime.load("toy")
    policy = tmp_path / "policy.json"
    policy.write_text("{}")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_text("test")
    args = SimpleNamespace(
        quick_test=False, profile=False, run_cache="use", episodes=None, tasks=None,
        suite="reach", policy_config=policy, cuda_mps=False,
    )
    plan = SimpleNamespace(
        gpu_devices=("cpu",), evaluation_config=None,
        selection=Selection({"reach_near": 1}, {"reach_near": 10}, rerun=object()),
    )
    read = cli._open_run_cache(args, BenchmarkName.TOY, manifest, plan, checkpoint, read_rerun=True)
    full = RunCache("use", read.key_fields)
    full.store(selection={"k": 8, "g": 2}, task_seconds={})
    original = full.path.read_bytes()
    read = cli._open_run_cache(args, BenchmarkName.TOY, manifest, plan, checkpoint, read_rerun=True)
    assert read.reusable_selection() == {"k": 8, "g": 2}
    disabled = cli._open_run_cache(args, BenchmarkName.TOY, manifest, plan, checkpoint)
    disabled.store(selection={"k": 1, "g": 1}, task_seconds={})
    assert disabled.describe()["mode"] == "off"
    assert full.path.read_bytes() == original


def test_maniskill_prepares_assets_and_checks_cameras_only_for_executed_profiles(runtime, monkeypatch):
    from roboscope_kit.runtime.benchmarks.maniskill import adapter as module

    factory, manifest = benchmark_factory(BenchmarkName.MANISKILL), runtime.load("maniskill")
    suite = manifest.supported_suites[BenchmarkName.MANISKILL][0]
    request = runtime.request("maniskill", suite)
    item = factory.create(request, manifest).work_items()[0]
    failed = f"{item.group_id}-episode-000000-seed-{item.payload['seeds'][0]}"
    prepared = []
    monkeypatch.setattr(
        module, "ensure_maniskill_assets", lambda **kwargs: prepared.extend(kwargs["profiles"]),
    )
    factory.prepare_rerun_runtime(request, manifest, (failed,))
    assert {profile["profile_id"] for profile in prepared} == {item.group_id}
    rerun = factory.create_rerun(request, manifest, (failed,))
    monkeypatch.setattr(module, "fixed_size_cameras", lambda profile: (
        {} if profile["profile_id"] == item.group_id else {"images.primary": (128, 128)}
    ))
    context = SimpleNamespace(
        worker_id=0, gpu_device="0", replica_socket=Path("/policy.sock"),
        queue_dir=Path("/queue"), state_dir=Path("/state"),
        execution_contract=SimpleNamespace(image_sizes={"images.primary": (64, 64)}),
    )
    rerun.worker_process(context)
    assert rerun.metadata()["profiles"] == [item.group_id]
    assert rerun.metadata()["expected_records"] == 10


@pytest.mark.parametrize("overlap", [False, True])
def test_preflight_errors_are_logged_only_outside_source(runtime, tmp_path, monkeypatch, overlap):
    source = _source(tmp_path / "source")
    output = source / "nested" if overlap else tmp_path / "failed"
    manifest = runtime.load("toy")
    args = [
        "--benchmark", "toy", "--suite", "reach", "--benchmark-manifest", str(manifest.path),
        "--rerun-failed", str(source), "--output-dir", str(output),
    ]
    def reject(*_):
        raise ValueError("bad source")

    monkeypatch.setattr(cli, "_preflight_evaluation", reject)
    assert cli.main(args) != 0
    assert (output / "errors.jsonl").exists() is not overlap
    if overlap:
        assert not output.exists()


@pytest.mark.parametrize("quick", [False, True])
def test_source_workload_survives_repeated_robotwin_reruns(runtime, tmp_path, quick):
    from roboscope_kit.runtime.benchmark.rerun import build_rerun_selection
    from roboscope_kit.runtime.benchmark.selection import Selection

    factory, manifest = benchmark_factory(BenchmarkName.ROBOTWIN), runtime.load("robotwin")
    original = runtime.request(
        "robotwin", "demo_randomized", tasks=("adjust_bottle",), episodes=2, quick_test=quick,
    )
    adapter = factory.create(original, manifest)
    items = tuple(adapter.work_items())
    results = tuple(WorkResult(
        item.item_id, item.group_id, 0, tuple(EvaluationRecord(
            f"demo_randomized-adjust_bottle-episode-{index:04d}", False, 400, 0.0,
        ) for index in range(item.payload["episode_start"],
                             item.payload["episode_start"] + item.payload["episodes"])),
    ) for item in items)
    source = tmp_path / "robotwin-source"
    source.mkdir()
    completed = source / "queue/completed"
    completed.mkdir(parents=True)
    for index, result in enumerate(results):
        (completed / f"item-{index:06d}-test.json").write_text(json.dumps(result.to_dict()))
    (source / "manifest.json").write_text(json.dumps({"items": [item.to_dict() for item in items]}))
    document = {
        "benchmark": adapter.metadata(),
        "selection": factory.selection(original, manifest).describe(),
        "autotune": {"mode": "quick-test" if quick else "fixed"},
        "record_success": {r.record_id: r.success for result in results for r in result.records},
        "result": aggregate_standard_results(results, sum(item.expected_results for item in items)),
    }
    (source / "result.json").write_text(json.dumps(document))
    blank = replace(original, tasks=None, episodes=None, quick_test=False)
    restored = restore_rerun_request(source, blank)
    assert (restored.tasks, restored.episodes, restored.quick_test) == (
        original.tasks, 1 if quick else 2, quick,
    )
    planned = build_rerun_selection(source, restored, manifest, factory)
    selected = Selection(
        {"adjust_bottle": len(planned.executed_record_ids)}, {"adjust_bottle": 100}, rerun=planned,
    )
    document["selection"] = selected.describe()
    document["autotune"] = {"mode": "fixed"}
    (source / "result.json").write_text(json.dumps(document))
    repeated = restore_rerun_request(source, blank)
    assert (repeated.tasks, repeated.episodes, repeated.quick_test) == (
        restored.tasks, restored.episodes, restored.quick_test,
    )
    changed = replace(manifest, defaults={**manifest.defaults, "seed": 99})
    with pytest.raises(ValueError, match="seed differs from the current"):
        build_rerun_selection(source, repeated, changed, factory)
