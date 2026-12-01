# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Toy ``reach`` work manifest and worker process adapter."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark import ProcessSpec, WorkerContext, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root

from .tasks import (
    ACTION_REPRESENTATION,
    EPISODES_PER_TASK,
    PROTOCOL_VERSION,
    SUCCESS_CRITERION,
    SUITES,
    TASK_NAMES,
    TASKS_BY_NAME,
)


@dataclass(frozen=True)
class ToyRuntimeConfig:
    python: Path
    suite: str
    tasks: tuple[str, ...]
    episodes_per_task: int

    def __post_init__(self) -> None:
        if self.suite not in SUITES:
            raise ValueError(f"unsupported toy suite: {self.suite}")
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("toy tasks must be unique and non-empty")
        unknown = sorted(set(self.tasks) - set(TASK_NAMES))
        if unknown:
            raise ValueError(f"unknown toy tasks: {', '.join(unknown)}")
        if not 1 <= self.episodes_per_task <= EPISODES_PER_TASK:
            raise ValueError(
                f"toy episodes per task must be in [1, {EPISODES_PER_TASK}] (episode i uses seed i)"
            )

    @property
    def formal(self) -> bool:
        return self.tasks == TASK_NAMES and self.episodes_per_task == EPISODES_PER_TASK


class ToyBenchmarkAdapter:
    """Run the toy ``reach`` suite against an SDK Policy."""

    def __init__(self, config: ToyRuntimeConfig) -> None:
        self.config = config

    def work_items(self) -> Sequence[WorkItem]:
        items: list[WorkItem] = []
        for task in self.config.tasks:
            for seed in range(self.config.episodes_per_task):
                items.append(
                    WorkItem(
                        ordinal=len(items),
                        item_id=f"{task}-seed-{seed:04d}",
                        group_id=task,
                        payload={"task": task, "seeds": [seed]},
                        expected_results=1,
                    )
                )
        return items

    def worker_process(self, context: WorkerContext) -> ProcessSpec:
        command = (
            str(self.config.python),
            "-m",
            "roboscope_kit.runtime.benchmarks.toy.worker",
            "--worker-id",
            str(context.worker_id),
            "--policy-socket",
            str(context.replica_socket),
            "--suite",
            self.config.suite,
            "--queue-dir",
            str(context.queue_dir),
            "--worker-state-dir",
            str(context.state_dir),
        )
        return ProcessSpec(
            command=command,
            env={
                "PYTHONPATH": os.pathsep.join((str(kit_import_root()), os.environ.get("PYTHONPATH", ""))),
                "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )

    def aggregate(self, results: Sequence[WorkResult]) -> dict[str, Any]:
        per_task = self._collect(results)
        return {
            "metric": "per_task_success_rate",
            "formal": self.config.formal,
            "tasks": [self._row(task, per_task.get(task, [])) for task in self.config.tasks],
        }

    @staticmethod
    def _row(task: str, records: list) -> dict[str, Any]:
        episodes = len(records)
        successes = sum(record.success for record in records)
        return {
            "task": task,
            "episodes": episodes,
            "successes": successes,
            "success_rate": successes / episodes if episodes else 0.0,
        }

    def _collect(self, results: Sequence[WorkResult]) -> dict[str, list]:
        per_task: dict[str, list] = {}
        seen: set[str] = set()
        for result in results:
            task = result.group_id
            if task not in self.config.tasks:
                raise RuntimeError(f"unexpected toy task result {task!r}")
            horizon = TASKS_BY_NAME[task].horizon
            for record in result.records:
                seed = int(record.metadata["seed"])
                if record.metadata.get("task") != task or not 0 <= seed < self.config.episodes_per_task:
                    raise RuntimeError(f"toy record {record.record_id} is outside the work manifest")
                if record.record_id != f"{task}-seed-{seed:04d}" or record.record_id in seen:
                    raise RuntimeError(f"duplicate or malformed toy record {record.record_id}")
                if not 1 <= record.steps <= horizon:
                    raise RuntimeError(f"toy record {record.record_id} has invalid steps {record.steps}")
                if not record.success and record.steps != horizon:
                    raise RuntimeError(
                        f"toy record {record.record_id} failed before its {horizon}-step horizon"
                    )
                seen.add(record.record_id)
                per_task.setdefault(task, []).append(record)
        return per_task

    def metadata(self) -> dict[str, Any]:
        return {
            "adapter": type(self).__name__,
            "benchmark": "toy",
            "suite": self.config.suite,
            "protocol": PROTOCOL_VERSION,
            "metric": "per_task_success_rate",
            "formal": self.config.formal,
            "task_order": list(self.config.tasks),
            "tasks": [
                {"task": name, "horizon": TASKS_BY_NAME[name].horizon} for name in self.config.tasks
            ],
            "episodes_per_task": self.config.episodes_per_task,
            "seeds": list(range(self.config.episodes_per_task)),
            "action_representation": ACTION_REPRESENTATION,
            "success_criterion": SUCCESS_CRITERION,
        }


__all__ = ["ToyBenchmarkAdapter", "ToyRuntimeConfig"]
