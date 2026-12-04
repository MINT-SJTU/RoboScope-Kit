# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Resolve failed episodes from a completed run without changing its artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from roboscope_kit.benchmark_specs import BenchmarkName

from .adapters import BenchmarkAdapter
from .factories import BenchmarkRunRequest
from .queue import WorkQueue
from .schema import WorkItem, WorkResult, validate_terminal_accounting


@dataclass(frozen=True)
class RerunSelection:
    source_result: Path
    item_ids: tuple[str, ...]
    record_ids: tuple[str, ...]
    source_request: BenchmarkRunRequest | None = None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read rerun source {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"rerun source {path} must contain a JSON object")
    return value


def _source_result(path: Path, benchmark: BenchmarkName, suite: str) -> tuple[Path, dict[str, Any]]:
    path = path.expanduser().resolve()
    if path.is_file():
        candidates = [path]
    elif (path / "result.json").is_file():
        candidates = [path / "result.json"]
    elif path.is_dir():
        candidates = sorted(path.glob("*/result.json"))
    else:
        raise ValueError(f"--rerun-failed source does not exist: {path}")
    matches = []
    for candidate in candidates:
        result = _read_json(candidate)
        identity = result.get("benchmark")
        if isinstance(identity, dict) and (
            identity.get("benchmark"), identity.get("suite")
        ) == (benchmark.value, suite):
            matches.append((candidate, result))
    if len(matches) != 1:
        raise ValueError(
            f"--rerun-failed needs exactly one {benchmark.value}/{suite} result.json under {path}; "
            f"found {len(matches)}"
        )
    return matches[0]


def restore_rerun_request(source: Path, request: BenchmarkRunRequest) -> BenchmarkRunRequest:
    """Rebuild the source workload before comparing WorkItems, including quick-test semantics."""

    _, result = _source_result(source, request.benchmark, request.suite)
    selection = result.get("selection", {})
    if not isinstance(selection, dict):
        raise ValueError("rerun source has invalid selection metadata")
    workload = selection.get("source_workload")
    if workload is None:
        # Original evaluations record their workload in selection and their quick-test mode in autotune.
        episodes = selection.get("episodes_per_task")
        if isinstance(episodes, dict):
            # Nonuniform full task sizes are resolved by the benchmark, not a uniform --episodes value.
            episodes = None
        autotune = result.get("autotune") or {}
        if not isinstance(autotune, dict):
            raise ValueError("rerun source has invalid autotune metadata")
        workload = {
            "tasks": selection.get("tasks"), "episodes": episodes,
            "quick_test": autotune.get("mode") == "quick-test",
        }
    if not isinstance(workload, dict):
        raise ValueError("rerun source has invalid source_workload metadata")
    tasks, episodes, quick_test = (workload.get(key) for key in ("tasks", "episodes", "quick_test"))
    if tasks is not None and (
        not isinstance(tasks, list) or not tasks
        or any(not isinstance(task, str) or not task for task in tasks)
    ):
        raise ValueError("rerun source workload tasks must be a nonempty list of task names or null")
    if episodes is not None and (type(episodes) is not int or episodes < 1):
        raise ValueError("rerun source workload episodes must be a positive integer or null")
    if type(quick_test) is not bool:
        raise ValueError("rerun source workload quick_test must be a boolean")
    return replace(
        request, tasks=tuple(tasks) if tasks is not None else None, episodes=episodes, quick_test=quick_test,
    )


def load_failed_items(
    source: Path,
    benchmark: BenchmarkName,
    suite: str,
    current_items: tuple[WorkItem, ...],
    output_dir: Path,
    *,
    source_request: BenchmarkRunRequest | None = None,
) -> RerunSelection:
    result_path, result = _source_result(source, benchmark, suite)
    run_dir = result_path.parent
    if output_dir.resolve().is_relative_to(run_dir):
        raise ValueError("--output-dir must differ from the --rerun-failed source run")
    if result.get("result", {}).get("state") != "complete":
        raise ValueError(f"--rerun-failed source is not a complete run: {result_path}")
    source_manifest = _read_json(run_dir / "manifest.json")
    try:
        source_items = tuple(WorkItem.from_dict(row) for row in source_manifest["items"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"rerun source has invalid work items: {run_dir / 'manifest.json'}") from exc
    by_id = {item.item_id: item for item in source_items}
    if len(by_id) != len(source_items):
        raise ValueError("rerun source has duplicate work-item ids")
    results = WorkQueue(run_dir / "queue").completed_results()
    completed = {item.item_id: item for item in results}
    if len(completed) != len(results) or set(completed) != set(by_id):
        raise ValueError("rerun source queue does not cover its work manifest")
    for item in results:
        expected = by_id[item.item_id]
        if item.group_id != expected.group_id or len(item.records) != expected.expected_results:
            raise ValueError(f"rerun source has incomplete work item {item.item_id!r}")
        if any(type(record.success) is not bool for record in item.records):
            raise ValueError(f"rerun source has invalid episode outcomes in {item.item_id!r}")
    validate_terminal_accounting(results, sum(item.expected_results for item in source_items))
    scored = {
        record.record_id: record.success
        for item in results for record in item.records
        if record.metadata.get("success_metric") != "return"
    }
    if result.get("record_success") != scored:
        raise ValueError("rerun source result.json differs from its completed records")

    selected = {}
    for item in results:
        failures = [
            record for record in item.records
            if record.metadata.get("success_metric") != "return" and record.success is False
        ]
        if failures:
            if len(failures) != len(item.records):
                raise ValueError(
                    f"work item {item.item_id!r} mixes failed and other episodes; "
                    "exact failed-episode rerun is unsupported for this grouped item"
                )
            selected[item.item_id] = tuple(record.record_id for record in failures)

    current = {item.item_id: item for item in current_items}
    if len(current) != len(current_items):
        raise ValueError("current benchmark has duplicate work-item ids")
    for item_id in selected:
        old, new = by_id[item_id], current.get(item_id)
        if new is None or (
            old.group_id, old.payload, old.expected_results
        ) != (
            new.group_id, new.payload, new.expected_results
        ):
            raise ValueError(
                f"rerun work item {item_id!r} differs from the current benchmark manifest"
            )
    ordered = tuple(item.item_id for item in current_items if item.item_id in selected)
    records = tuple(record_id for item_id in ordered for record_id in selected[item_id])
    return RerunSelection(result_path, ordered, records, source_request)


class RerunAdapter:
    """Run selected whole WorkItems and score their results as a partial evaluation."""

    def __init__(self, adapter: BenchmarkAdapter, item_ids: tuple[str, ...]) -> None:
        self.adapter = adapter
        selected = set(item_ids)
        self.items = tuple(item for item in adapter.work_items() if item.item_id in selected)
        if len(self.items) != len(selected):
            raise ValueError("selected rerun work items are missing from the current benchmark")

    def work_items(self) -> tuple[WorkItem, ...]:
        return self.items

    def metadata(self) -> dict[str, Any]:
        return {**self.adapter.metadata(), "formal": False}

    def aggregate(self, results: tuple[WorkResult, ...]) -> dict[str, Any]:
        aggregate_partial = getattr(self.adapter, "aggregate_partial", None)
        output = (
            aggregate_partial(results) if callable(aggregate_partial) else self.adapter.aggregate(results)
        )
        return {**output, "formal": False}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.adapter, name)
