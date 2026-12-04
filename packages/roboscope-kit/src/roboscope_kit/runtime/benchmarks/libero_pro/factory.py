# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the official LIBERO-Pro benchmark adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import (
    BenchmarkRunRequest,
    representative_indices,
)
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.rerun import RerunAdapter, select_rerun
from roboscope_kit.runtime.benchmark.selection import Selection, select

from .adapter import LIBERO_PRO_SUITES, LiberoProBenchmarkAdapter, LiberoProRuntimeConfig

# Every released LIBERO-Pro suite has the 10 tasks of its base suite, and every task ships this many
# initial states, one per episode.
LIBERO_PRO_TASKS_PER_SUITE = 10
LIBERO_PRO_INITIAL_STATES = 50


class LiberoProBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in LIBERO_PRO_SUITES:
            supported = ", ".join(sorted(LIBERO_PRO_SUITES))
            raise ValueError(f"libero_pro does not support suite {suite!r}; supported suites: {supported}")

    def create_rerun(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest,
        failed_record_ids: tuple[str, ...],
    ) -> RerunAdapter:
        adapter = self.create(request, manifest)
        rerun = select_rerun(adapter, failed_record_ids, lambda item: [
            (f"task-{item.payload['task_id']:04d}-episode-{index:04d}",
             {**item.payload, "start_episode": index, "num_trials": 1})
            for index in range(item.payload["start_episode"],
                               item.payload["start_episode"] + item.payload["num_trials"])
        ])
        adapter.task_ids = list(dict.fromkeys(item.payload["task_id"] for item in rerun.items))
        return rerun

    def create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
    ) -> LiberoProBenchmarkAdapter:
        selection = self.selection(request, manifest)
        task_ids = None
        if request.quick_test or request.tasks is not None:
            task_ids = tuple(int(task) for task in selection.tasks)
        return self._create(request, manifest, task_ids=task_ids, episodes=selection.episodes)

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        # Task names exist only in the simulator environment, so tasks are selected by id.
        count = LIBERO_PRO_TASKS_PER_SUITE
        return select(
            request,
            {str(task_id): LIBERO_PRO_INITIAL_STATES for task_id in range(count)},
            default=manifest.defaults.get("episodes", LIBERO_PRO_INITIAL_STATES),
            available=f"0 to {count - 1}",
            inexact="an episode's start depends on the episodes its simulator ran before",
        )

    def create_probe(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        concurrency: int,
    ) -> LiberoProBenchmarkAdapter:
        task_ids = representative_indices(
            LIBERO_PRO_TASKS_PER_SUITE,
            int(manifest.defaults.get("probe_task_count", 10)),
        )
        episodes = int(manifest.defaults.get("probe_episodes_per_task", 1))
        # As for LIBERO: grow only episodes per task, so each probe repeats every smaller probe.
        items_per_worker = probe_items_per_worker(manifest.defaults)
        if items_per_worker > 0:
            chunk_size = int(manifest.defaults.get("chunk_size", 1))
            chunks_per_task = -(-items_per_worker * concurrency // len(task_ids))
            episodes = max(episodes, chunks_per_task * chunk_size)
        episodes = min(episodes, LIBERO_PRO_INITIAL_STATES)
        return self._create(request, manifest, task_ids=task_ids, episodes=episodes)

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        runtime = self._runtime(manifest)
        required = (runtime["python"], runtime["benchmark_root"], runtime["config_path"])
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"LIBERO-Pro runtime paths are missing: {', '.join(missing)}")
        files_root = runtime["benchmark_root"] / "libero" / "libero"
        incomplete = []
        for suite in sorted(LIBERO_PRO_SUITES):
            for folder, pattern in (("bddl_files", "*.bddl"), ("init_files", "*.pruned_init")):
                count = len(list((files_root / folder / suite).glob(pattern)))
                if count != LIBERO_PRO_TASKS_PER_SUITE:
                    incomplete.append(f"{folder}/{suite} ({count} {pattern})")
        if incomplete:
            raise RuntimeError(
                f"LIBERO-Pro task files are incomplete, expected {LIBERO_PRO_TASKS_PER_SUITE} per suite: "
                + ", ".join(incomplete)
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "benchmark": "libero_pro",
            "paths": [str(path) for path in required],
            "suites": sorted(LIBERO_PRO_SUITES),
        }

    def _create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        *,
        task_ids: tuple[int, ...] | None,
        episodes: int,
    ) -> LiberoProBenchmarkAdapter:
        self.validate_suite(request.suite)
        if episodes > LIBERO_PRO_INITIAL_STATES:
            raise ValueError(
                f"LIBERO-Pro tasks ship {LIBERO_PRO_INITIAL_STATES} initial states; got {episodes} episodes"
            )
        runtime = self._runtime(manifest)
        return LiberoProBenchmarkAdapter(
            LiberoProRuntimeConfig(
                python=runtime["python"],
                libero_home=runtime["benchmark_root"],
                libero_config_path=runtime["config_path"],
                suite=request.suite,
                num_tasks=LIBERO_PRO_TASKS_PER_SUITE,
                num_trials=episodes,
                task_ids=task_ids,
                sample_seed=int(manifest.defaults.get("sample_seed", 7)),
                chunk_size=int(manifest.defaults.get("chunk_size", 1)),
                seed=int(manifest.defaults.get("seed", 7)),
                settle_steps=int(manifest.defaults.get("settle_steps", 10)),
                render_backend=str(manifest.defaults.get("render_backend", "egl")),
                save_videos=bool(manifest.defaults.get("save_videos", False)) and not request.quick_test,
                cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
                policy_encoding=manifest.defaults.get("policy_encoding", "json"),
                chunk_camera_rendering=manifest.defaults.get("chunk_camera_rendering", False),
            )
        )

    @staticmethod
    def _runtime(manifest: BenchmarkManifest) -> dict[str, Path]:
        return {name: manifest.runtime_path(name) for name in ("python", "benchmark_root", "config_path")}


__all__ = ["LIBERO_PRO_INITIAL_STATES", "LIBERO_PRO_TASKS_PER_SUITE", "LiberoProBenchmarkFactory"]
