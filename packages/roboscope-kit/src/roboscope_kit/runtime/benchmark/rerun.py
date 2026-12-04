# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Read completed source ledgers and build benchmark-owned failed-record rerun plans."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from roboscope_kit.benchmark_specs import BenchmarkName

from .adapters import BenchmarkAdapter
from .factories import BenchmarkFactory, BenchmarkRunRequest
from .manifest import BenchmarkManifest
from .queue import WorkQueue
from .schema import WorkItem, WorkResult, validate_terminal_accounting


@dataclass(frozen=True)
class RerunSource:
    result_path: Path
    kind: str
    failed_record_ids: tuple[str, ...]


@dataclass(frozen=True)
class RerunSelection:
    source_result: Path
    item_ids: tuple[str, ...]
    failed_record_ids: tuple[str, ...]
    executed_record_ids: tuple[str, ...]
    granularity: str
    source_kind: str
    source_request: BenchmarkRunRequest


def overlaps_source(output: Path, source: Path) -> bool:
    """Conservatively protect both ancestors and descendants of source artifacts."""
    output, source = output.resolve(), source.expanduser().resolve()
    if source.is_file():
        source = source.parent
    return output.is_relative_to(source) or source.is_relative_to(output)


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


def load_rerun_source(source: Path, request: BenchmarkRunRequest) -> RerunSource:
    path, document = _source_result(source, request.benchmark, request.suite)
    if overlaps_source(request.output_dir, path):
        raise ValueError("--output-dir must differ from the --rerun-failed source run")
    standard = document.get("result", {})
    if not isinstance(standard, dict) or standard.get("state") != "complete":
        raise ValueError(f"--rerun-failed source is not a complete run: {path}")
    ledger = document.get("record_success")
    if ledger is None and standard.get("episodes") == 0:
        ledger = {}
    if not isinstance(ledger, dict) or any(
        not isinstance(key, str) or not key or type(value) is not bool
        for key, value in ledger.items()
    ):
        raise ValueError("rerun source needs a valid record_success ledger")
    if document.get("merged") is True:
        # merge validates every shard before writing this ledger; no queues need to be copied.
        if standard.get("successes") != sum(ledger.values()):
            raise ValueError("merged rerun source successes disagree with record_success")
        failures = standard.get("failures")
        if failures is not None and failures != sum(not value for value in ledger.values()):
            raise ValueError("merged rerun source failures disagree with record_success")
        scored_count = standard.get("success_evaluated_episodes", standard.get("episodes"))
        if scored_count != len(ledger):
            raise ValueError("merged rerun source episode count disagrees with record_success")
        kind = "merge"
    elif standard.get("episodes") == 0:
        if (
            ledger or standard.get("total_episodes", 0) != 0
            or standard.get("successes", 0) != 0 or standard.get("failures", 0) != 0
        ):
            raise ValueError("zero-episode rerun source has inconsistent accounting")
        kind = "run"
    else:
        manifest = _read_json(path.parent / "manifest.json")
        try:
            items = tuple(WorkItem.from_dict(row) for row in manifest["items"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("rerun source has invalid work items") from exc
        by_id = {item.item_id: item for item in items}
        results = WorkQueue(path.parent / "queue").completed_results()
        if len(by_id) != len(items) or len(results) != len(items) or (
            {item.item_id for item in results} != set(by_id)
        ):
            raise ValueError("rerun source queue does not cover its work manifest")
        for result in results:
            item = by_id[result.item_id]
            if result.group_id != item.group_id or len(result.records) != item.expected_results:
                raise ValueError(f"rerun source has incomplete work item {item.item_id!r}")
            if any(type(record.success) is not bool for record in result.records):
                raise ValueError("rerun source has invalid episode outcomes")
        validate_terminal_accounting(results, sum(item.expected_results for item in items))
        scored = {
            record.record_id: record.success for item in results for record in item.records
            if record.metadata.get("success_metric") != "return"
        }
        expected_count = sum(item.expected_results for item in items)
        if standard.get("episodes") != expected_count or standard.get("total_episodes") != expected_count:
            raise ValueError("rerun source summary differs from its completed records")
        if ledger != scored:
            raise ValueError("rerun source result.json differs from its completed records")
        kind = "run"
    return RerunSource(path, kind, tuple(key for key, value in ledger.items() if not value))


def restore_rerun_request(source: Path, request: BenchmarkRunRequest) -> BenchmarkRunRequest:
    """Rebuild the source workload, preserving grouped counts and quick-test instruction semantics."""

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


def build_rerun_selection(
    source: Path, request: BenchmarkRunRequest, manifest: BenchmarkManifest, factory: BenchmarkFactory,
) -> RerunSelection:
    """Validate and plan before loading a Policy or preparing simulator assets."""
    saved = load_rerun_source(source, request)
    adapter = factory.create_rerun(request, manifest, saved.failed_record_ids)
    try:
        _, document = _source_result(source, request.benchmark, request.suite)
        current = adapter.metadata()
        for key in (
            "seed", "benchmark_protocol_id", "seed_generation_digest", "eval_sequences_sha256",
            "mt50_train_tasks_sha256", "python_hash_seed", "protocol",
        ):
            if key in document["benchmark"] and document["benchmark"][key] != current.get(key):
                raise ValueError(f"rerun source {key} differs from the current benchmark")
        return RerunSelection(
            saved.result_path, tuple(item.item_id for item in adapter.work_items()),
            saved.failed_record_ids, adapter.executed_record_ids,
            adapter.granularity, saved.kind, request,
        )
    finally:
        close = getattr(adapter, "close", None)
        if callable(close):
            close()


def _partial(document: dict[str, Any]) -> dict[str, Any]:
    output = dict(document)
    for key in ("formal", "formal_selection", "full_suite", "full_profile", "complete_named_suite"):
        if key in output:
            output[key] = False
    output["formal"] = False
    return output


class RerunAdapter:
    """A scoped workload with the benchmark's simulator and aggregation semantics."""

    def __init__(
        self, adapter: BenchmarkAdapter, items: Iterable[WorkItem],
        executed_record_ids: Iterable[str], granularity: str,
    ) -> None:
        self.adapter = adapter
        self.items = tuple(items)
        self.executed_record_ids = tuple(executed_record_ids)
        self.granularity = granularity

    def work_items(self) -> tuple[WorkItem, ...]:
        return self.items

    def metadata(self) -> dict[str, Any]:
        return _partial(self.adapter.metadata())

    def aggregate(self, results: tuple[WorkResult, ...]) -> dict[str, Any]:
        aggregate_partial = getattr(self.adapter, "aggregate_partial", None)
        output = (
            aggregate_partial(results) if callable(aggregate_partial) else self.adapter.aggregate(results)
        )
        return _partial(output)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.adapter, name)


def select_rerun(
    adapter: BenchmarkAdapter,
    failed_record_ids: tuple[str, ...],
    episodes: Callable[[WorkItem], Iterable[tuple[str, dict[str, Any]]]],
    *,
    granularity: str = "episode",
) -> RerunAdapter:
    """Select canonical episode payloads, or retain the complete enclosing group.

    Factories own the record-id/payload mapping. Never infer identities from record order or parse
    failed ids heuristically, and never alter group seeds or vector width.
    """
    failed = set(failed_record_ids)
    found: set[str] = set()
    selected, executed = [], []
    for item in adapter.work_items():
        rows = tuple(episodes(item))
        ids = tuple(record_id for record_id, _ in rows)
        if len(ids) != item.expected_results or len(set(ids)) != len(ids):
            raise ValueError(f"invalid rerun episode mapping for {item.item_id!r}")
        matched = failed.intersection(ids)
        if not matched:
            continue
        found.update(matched)
        if granularity != "episode":
            selected.append(item)
            executed.extend(ids)
        else:
            for record_id, payload in rows:
                if record_id in matched:
                    selected.append(WorkItem(
                        len(selected), item.item_id if item.expected_results == 1 else record_id + "-rerun",
                        item.group_id, payload, 1,
                    ))
                    executed.append(record_id)
    if found != failed:
        raise ValueError(f"failed record ids are not in the current benchmark: {sorted(failed - found)[:5]}")
    if len(set(executed)) != len(executed):
        raise ValueError("rerun plan has duplicate record ids")
    return RerunAdapter(adapter, selected, executed, granularity)
