# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the robomimic v0.1 rollout adapter."""

from __future__ import annotations

import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.rerun import RerunAdapter, select_rerun
from roboscope_kit.runtime.benchmark.selection import Selection, select

from .adapter import RobomimicBenchmarkAdapter, RobomimicRuntimeConfig
from .tasks import EPISODES_PER_TASK, QUICK_TEST_TASK, SUITES, TASK_NAMES


class RobomimicBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in SUITES:
            supported = ", ".join(SUITES)
            raise ValueError(f"robomimic does not support suite {suite!r}; supported suites: {supported}")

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


    def create(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> RobomimicBenchmarkAdapter:
        selection = self.selection(request, manifest)
        return self._create(request, manifest, selection.tasks, selection.episodes)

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
    ) -> RobomimicBenchmarkAdapter:
        # Every task, a growing prefix of seeds: each probe repeats the episodes of every
        # smaller probe, and the probe mixes long (Transport, Tool Hang) and short tasks
        # in the formal run's proportions.
        episodes = int(manifest.defaults.get("probe_episodes_per_task", 1))
        items_per_worker = probe_items_per_worker(manifest.defaults)
        if items_per_worker > 0:
            episodes = max(episodes, -(-items_per_worker * concurrency // len(TASK_NAMES)))
        return self._create(request, manifest, TASK_NAMES, min(episodes, EPISODES_PER_TASK))

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        python = manifest.runtime_path("python")
        if not python.is_file():
            raise RuntimeError(f"robomimic runtime python is missing: {python}")
        # Regenerates the Lift initial states through the worker's own reset path and
        # checks them against the frozen digest; the build checks every task.
        subprocess.run(
            (
                str(python),
                "-m",
                "roboscope_kit.runtime.benchmarks.robomimic.initial_states",
                "--task",
                QUICK_TEST_TASK,
            ),
            check=True,
            env={
                **os.environ,
                "PYTHONPATH": str(kit_import_root()),
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            stdout=subprocess.DEVNULL,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "benchmark": "robomimic",
            "python": str(python),
            "suites": list(SUITES),
            "tasks": list(TASK_NAMES),
            "initial_states_verified": [QUICK_TEST_TASK],
        }

    def _create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        tasks: tuple[str, ...],
        episodes: int,
    ) -> RobomimicBenchmarkAdapter:
        self.validate_suite(request.suite)
        return RobomimicBenchmarkAdapter(
            RobomimicRuntimeConfig(
                python=manifest.runtime_path("python"),
                suite=request.suite,
                tasks=tasks,
                episodes_per_task=episodes,
                chunk_size=int(manifest.defaults.get("chunk_size", 1)),
                cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
            )
        )


__all__ = ["RobomimicBenchmarkFactory"]
