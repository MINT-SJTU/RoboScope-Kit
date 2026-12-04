# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the toy ``reach`` adapter."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.rerun import RerunAdapter, select_rerun
from roboscope_kit.runtime.benchmark.selection import Selection, select

from .adapter import ToyBenchmarkAdapter, ToyRuntimeConfig
from .tasks import (
    ACTION_DIM,
    EPISODES_PER_TASK,
    QUICK_TEST_TASK,
    SUITES,
    TASK_NAMES,
    TASKS,
    ReachEnv,
    reference_action,
)


class ToyBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in SUITES:
            raise ValueError(f"toy does not support suite {suite!r}; supported suites: {', '.join(SUITES)}")

    def create_rerun(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest,
        failed_record_ids: tuple[str, ...],
    ) -> RerunAdapter:
        adapter = self.create(request, manifest)
        rerun = select_rerun(adapter, failed_record_ids, lambda item: [
            (f"{item.payload['task']}-seed-{seed:04d}", {**item.payload, "seeds": [seed]})
            for seed in item.payload["seeds"]
        ])
        tasks = tuple(dict.fromkeys(item.payload["task"] for item in rerun.items))
        if tasks:
            adapter.config = replace(adapter.config, tasks=tasks)
        return rerun


    def create(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> ToyBenchmarkAdapter:
        selection = self.selection(request, manifest)
        return self._create(request, selection.tasks, selection.episodes)

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        return select(
            request,
            dict.fromkeys(TASK_NAMES, EPISODES_PER_TASK),
            default=manifest.defaults.get("episodes", EPISODES_PER_TASK),
            quick_task=QUICK_TEST_TASK,
        )

    def create_probe(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        concurrency: int,
    ) -> ToyBenchmarkAdapter:
        # Every task, a growing prefix of seeds: each probe repeats the episodes of every smaller probe.
        episodes = int(manifest.defaults.get("probe_episodes_per_task", 1))
        items_per_worker = probe_items_per_worker(manifest.defaults)
        if items_per_worker > 0:
            episodes = max(episodes, -(-items_per_worker * concurrency // len(TASK_NAMES)))
        return self._create(request, TASK_NAMES, min(episodes, EPISODES_PER_TASK))

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        """Check the simulator without a Policy: the reference controller succeeds, standing still fails."""

        checked = 0
        for task in TASKS:
            for seed in range(EPISODES_PER_TASK):
                env = ReachEnv(task)
                env.reset(seed)
                if any(env.step(np.zeros(ACTION_DIM, dtype=np.float32)) for _ in range(task.horizon)):
                    raise RuntimeError(f"toy task {task.name} seed {seed} succeeds without moving")
                env.reset(seed)
                if not any(
                    env.step(reference_action(env.position, env.target)) for _ in range(task.horizon)
                ):
                    raise RuntimeError(f"toy task {task.name} seed {seed} is not solved by the reference")
                checked += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "benchmark": "toy",
            "python": sys.executable,
            "suites": list(SUITES),
            "tasks": list(TASK_NAMES),
            "episodes_verified": checked,
        }

    def _create(
        self, request: BenchmarkRunRequest, tasks: tuple[str, ...], episodes: int,
    ) -> ToyBenchmarkAdapter:
        self.validate_suite(request.suite)
        return ToyBenchmarkAdapter(
            ToyRuntimeConfig(
                python=Path(sys.executable),
                suite=request.suite,
                tasks=tasks,
                episodes_per_task=episodes,
            )
        )


__all__ = ["ToyBenchmarkFactory"]
