# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Which episodes of the full evaluation one run evaluates (``--tasks`` and ``--episodes``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .factories import BenchmarkRunRequest
from .rerun import RerunSelection


@dataclass(frozen=True)
class Selection:
    """Episodes per selected task, next to the episodes per task of the full evaluation.

    ``counts`` is in suite order, so selecting every task equals leaving ``--tasks`` out. ``inexact`` says
    why episodes of a reduced run may differ from the full evaluation's, when they may.
    """

    counts: Mapping[str, int]
    full: Mapping[str, int]
    inexact: str | None = None
    rerun: RerunSelection | None = None

    @property
    def tasks(self) -> tuple[str, ...]:
        return tuple(self.counts)

    @property
    def episodes(self) -> int:
        """Episodes per task, where every selected task has the same number."""

        (episodes,) = set(self.counts.values())
        return episodes

    @property
    def partial(self) -> bool:
        return self.rerun is not None or dict(self.counts) != dict(self.full)

    def describe(self) -> dict[str, Any]:
        """The ``selection`` object of ``result.json``: the requested workload, before any sharding."""

        if self.rerun is not None:
            request = self.rerun.source_request
            workload = {} if request is None else {"source_workload": {
                "tasks": list(request.tasks) if request.tasks is not None else None,
                "episodes": request.episodes, "quick_test": request.quick_test,
            }}
            return {
                **workload,
                "partial": True, "formal": False,
                "episodes": len(self.rerun.executed_record_ids),
                "full_episodes": sum(self.full.values()),
                "failed_record_ids": list(self.rerun.failed_record_ids),
                "executed_record_ids": list(self.rerun.executed_record_ids),
                "granularity": self.rerun.granularity,
                "source_kind": self.rerun.source_kind,
                "work_items": list(self.rerun.item_ids),
                "source_run": str(self.rerun.source_result.parent),
            }
        description: dict[str, Any] = {
            "partial": self.partial,
            "episodes": sum(self.counts.values()),
            "full_episodes": sum(self.full.values()),
        }
        if self.partial:
            sizes = set(self.counts.values())
            if self.tasks != tuple(self.full):
                description["tasks"] = list(self.tasks)
            description["full_tasks"] = len(self.full)
            description["episodes_per_task"] = sizes.pop() if len(sizes) == 1 else dict(self.counts)
        return description


def parse_tasks(text: str | None) -> tuple[str, ...] | None:
    """The names in a comma-separated ``--tasks`` value."""

    if text is None:
        return None
    names = tuple(name.strip() for name in text.split(","))
    if not all(names):
        raise ValueError("--tasks must be a comma-separated list of task names")
    return names


def select(
    request: BenchmarkRunRequest,
    full: Mapping[str, int],
    *,
    default: Any = None,
    quick_task: str | None = None,
    quick_episodes: int = 1,
    multiple: int = 1,
    available: str | None = None,
    inexact: str | None = None,
) -> Selection:
    """Apply the request to ``full``, the suite's tasks and their episode counts.

    ``default`` is the manifest's episode count per task, ``multiple`` the size of an indivisible episode
    group, ``quick_task`` the quick test's own task, and ``available`` how an error lists the tasks, by
    default all their names. One error names every problem.
    """

    problems = []
    requested = request.tasks
    if requested is not None:
        unknown = list(dict.fromkeys(name for name in requested if name not in full))
        repeated = list(dict.fromkeys(name for name in requested if requested.count(name) > 1))
        if unknown:
            problems.append(f"{request.suite} has no task {', '.join(map(repr, unknown))}")
        if repeated:
            problems.append(f"repeated task {', '.join(map(repr, repeated))}")
        if problems:
            problems.append(f"the tasks of {request.suite} are {available or ', '.join(full)}")
    known = tuple(task for task in full if requested is None or task in requested)
    value = request.episodes if request.episodes is not None else default
    if value is not None and not request.quick_test:
        source = "--episodes" if request.episodes is not None else "manifest defaults.episodes"
        limits = {task: full[task] for task in known or full}
        problems += _episode_problems(f"{request.benchmark.value} {source}", int(value), limits, multiple)
    if problems:
        raise ValueError("; ".join(problems))
    if request.quick_test:
        task = quick_task if quick_task and requested is None else known[0]
        counts = {task: min(quick_episodes, full[task])}
    else:
        counts = {task: full[task] if value is None else int(value) for task in known}
    return Selection(counts, full, inexact)


def _episode_problems(name: str, episodes: int, limits: Mapping[str, int], multiple: int) -> list[str]:
    if episodes < 1:
        return [f"{name} must be positive; received {episodes}"]
    problems = []
    exceeded = {task: limit for task, limit in limits.items() if episodes > limit}
    if exceeded:
        if len(limits) > 1 and len(set(limits.values())) == 1:
            listed = f"every task has {next(iter(limits.values()))}"
        else:
            shown = exceeded if len(limits) > 10 else limits
            listed = ", ".join(f"{task} has {limit}" for task, limit in shown.items())
        problems.append(f"{name} {episodes} exceeds the full evaluation's episodes per task: {listed}")
    if episodes % multiple:
        problems.append(f"{name} must be a multiple of {multiple}; received {episodes}")
    return problems


__all__ = ["Selection", "parse_tasks", "select"]
