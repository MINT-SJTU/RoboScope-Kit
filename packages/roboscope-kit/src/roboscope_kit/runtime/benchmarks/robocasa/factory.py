# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the official RoboCasa GR1 Tabletop evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import (
    BenchmarkRunRequest,
    nested_task_prefix,
    representative_indices,
)
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.rerun import RerunAdapter
from roboscope_kit.runtime.benchmark.selection import Selection, select

from .adapter import (
    ROBOCASA_TABLETOP_SUITE,
    ROBOCASA_TABLETOP_TASKS,
    RoboCasaBenchmarkAdapter,
    RoboCasaRuntimeConfig,
)

EPISODES_PER_TASK = 50


class RoboCasaBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite != ROBOCASA_TABLETOP_SUITE:
            raise ValueError(
                f"robocasa does not support suite {suite!r}; supported suite: {ROBOCASA_TABLETOP_SUITE}"
            )

    def create_rerun(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest,
        failed_record_ids: tuple[str, ...],
    ) -> RerunAdapter:
        raise ValueError(
            "RoboCasa GR-1 cannot rerun failed record ids: reset() is unseeded, so a record_id "
            "does not identify a scene. Use --tasks to reevaluate the affected tasks."
        )

    def create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
    ) -> RoboCasaBenchmarkAdapter:
        selection = self.selection(request, manifest)
        tasks = tuple(task for task in ROBOCASA_TABLETOP_TASKS if task[0] in selection.counts)
        return self._create(request, manifest, tasks, selection.episodes)

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        return select(
            request,
            {name: EPISODES_PER_TASK for name, _ in ROBOCASA_TABLETOP_TASKS},
            default=manifest.defaults.get("episodes", EPISODES_PER_TASK),
            inexact="resets are not seeded",
        )

    def create_probe(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        concurrency: int,
    ) -> RoboCasaBenchmarkAdapter:
        task_count = int(manifest.defaults.get("probe_task_count", 10))
        # A RoboCasa work item is one task, so every worker needs items_per_worker
        # tasks: a prefix of one nested order that repeats the tasks of every smaller
        # probe. With three items per worker, the 24 tasks cover at most eight workers.
        items_per_worker = probe_items_per_worker(manifest.defaults)
        if items_per_worker > 0:
            indices = nested_task_prefix(
                len(ROBOCASA_TABLETOP_TASKS),
                max(task_count, items_per_worker * concurrency),
            )
        else:
            indices = representative_indices(len(ROBOCASA_TABLETOP_TASKS), task_count)
        tasks = tuple(ROBOCASA_TABLETOP_TASKS[index] for index in indices)
        episodes = int(manifest.defaults.get("probe_episodes_per_task", 1))
        return self._create(request, manifest, tasks, episodes)

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        python = manifest.runtime_path("python")
        benchmark_root = manifest.runtime_path("benchmark_root")
        required = (
            python,
            benchmark_root,
            benchmark_root
            / "examples"
            / "simBenchmarks"
            / "Robocasa_tabletop"
            / "eval_files"
            / "simulation_env.py",
        )
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"RoboCasa runtime paths are missing: {', '.join(missing)}")
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "benchmark": "robocasa",
            "python": str(python),
            "benchmark_root": str(benchmark_root),
            "task_count": len(ROBOCASA_TABLETOP_TASKS),
        }

    def _create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        tasks: tuple[tuple[str, str], ...],
        episodes: int,
    ) -> RoboCasaBenchmarkAdapter:
        self.validate_suite(request.suite)
        return RoboCasaBenchmarkAdapter(
            RoboCasaRuntimeConfig(
                python=manifest.runtime_path("python"),
                benchmark_root=manifest.runtime_path("benchmark_root"),
                suite=request.suite,
                tasks=tasks,
                episodes_per_task=episodes,
                action_steps=int(manifest.defaults.get("action_steps", 12)),
                max_episode_steps=int(manifest.defaults.get("max_episode_steps", 720)),
                save_videos=bool(manifest.defaults.get("save_videos", False)) and not request.quick_test,
                cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
                render_backend=str(manifest.defaults.get("render_backend", "egl")),
            )
        )


__all__ = ["RoboCasaBenchmarkFactory"]
