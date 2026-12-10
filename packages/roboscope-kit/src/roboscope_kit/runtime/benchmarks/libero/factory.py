# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the official LIBERO benchmark adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import (
    BenchmarkRunRequest,
    representative_indices,
)
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.selection import Selection, select
from roboscope_kit.runtime.benchmark.video import resolve_video_mode

from .adapter import LiberoBenchmarkAdapter, LiberoRuntimeConfig

LIBERO_TASK_COUNTS = {
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
    "libero_10": 10,
    "libero_90": 90,
}

# Every official LIBERO task ships this many initial states, one per episode.
LIBERO_INITIAL_STATES = 50

# The LIBERO Benchmark definition runs every official suite.
LIBERO_SUITES = frozenset(LIBERO_TASK_COUNTS)


class LiberoBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in LIBERO_SUITES:
            supported = ", ".join(sorted(LIBERO_SUITES))
            raise ValueError(f"libero does not support suite {suite!r}; supported suites: {supported}")

    def create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
    ) -> LiberoBenchmarkAdapter:
        selection = self.selection(request, manifest)
        task_ids = None
        if request.quick_test or request.tasks is not None:
            task_ids = tuple(int(task) for task in selection.tasks)
        manifest_trace = manifest.defaults.get("trace", False)
        if type(manifest_trace) is not bool:
            raise ValueError("LIBERO trace must be a boolean")
        manifest_repeats = manifest.defaults.get("repeats", 1)
        if type(manifest_repeats) is not int or manifest_repeats < 1:
            raise ValueError("LIBERO repeats must be a positive integer")
        if request.repeats is not None and (type(request.repeats) is not int or request.repeats < 1):
            raise ValueError("LIBERO repeats must be a positive integer")
        trace = True if request.trace else (False if request.quick_test else manifest_trace)
        repeats = (
            request.repeats
            if request.repeats is not None
            else (1 if request.quick_test else manifest_repeats)
        )
        return self._create(
            request,
            manifest,
            task_ids=task_ids,
            episodes=selection.episodes,
            record_videos=True,
            trace=trace,
            repeats=repeats,
        )

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        # Task names exist only in the simulator environment, so tasks are selected by id.
        count = LIBERO_TASK_COUNTS[request.suite]
        return select(
            request,
            {str(task_id): LIBERO_INITIAL_STATES for task_id in range(count)},
            default=manifest.defaults.get("episodes", 50),
            available=f"0 to {count - 1}",
            inexact="an episode's start depends on the episodes its simulator ran before",
        )

    def create_probe(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        concurrency: int,
    ) -> LiberoBenchmarkAdapter:
        task_ids = representative_indices(
            LIBERO_TASK_COUNTS[request.suite],
            int(manifest.defaults.get("probe_task_count", 10)),
        )
        episodes = int(manifest.defaults.get("probe_episodes_per_task", 1))
        # Grow only episodes per task, in chunk_size items, until every worker gets
        # items_per_worker items. The task set stays fixed, so each probe repeats the
        # episodes of every smaller probe.
        items_per_worker = probe_items_per_worker(manifest.defaults)
        if items_per_worker > 0:
            chunk_size = int(manifest.defaults.get("chunk_size", 1))
            chunks_per_task = -(-items_per_worker * concurrency // len(task_ids))
            episodes = max(episodes, chunks_per_task * chunk_size)
        episodes = min(episodes, LIBERO_INITIAL_STATES)
        return self._create(
            request,
            manifest,
            task_ids=task_ids,
            episodes=episodes,
        )

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        runtime = self._runtime(manifest)
        required = (runtime["python"], runtime["benchmark_root"], runtime["config_path"])
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"LIBERO runtime paths are missing: {', '.join(missing)}")
        output_dir.mkdir(parents=True, exist_ok=True)
        return {"benchmark": "libero", "paths": [str(path) for path in required]}

    def _create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        *,
        task_ids: tuple[int, ...] | None,
        episodes: int,
        record_videos: bool = False,
        trace: bool = False,
        repeats: int = 1,
    ) -> LiberoBenchmarkAdapter:
        self.validate_suite(request.suite)
        runtime = self._runtime(manifest)
        # Autotune probes never record: they measure the evaluation, not the video encoder.
        video_mode = "none"
        if record_videos:
            video_mode = resolve_video_mode(request.videos, request.quick_test, manifest.defaults)
        return LiberoBenchmarkAdapter(
            LiberoRuntimeConfig(
                python=runtime["python"],
                libero_home=runtime["benchmark_root"],
                libero_config_path=runtime["config_path"],
                suite=request.suite,
                num_tasks=LIBERO_TASK_COUNTS[request.suite],
                num_trials=episodes,
                task_ids=task_ids,
                sample_seed=int(manifest.defaults.get("sample_seed", 7)),
                chunk_size=int(manifest.defaults.get("chunk_size", 1)),
                seed=int(manifest.defaults.get("seed", 7)),
                settle_steps=int(manifest.defaults.get("settle_steps", 10)),
                render_backend=str(manifest.defaults.get("render_backend", "egl")),
                video_mode=video_mode,
                max_videos=request.max_videos if video_mode != "none" else None,
                trace=trace,
                repeats=repeats,
                cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
            )
        )

    @staticmethod
    def _runtime(manifest: BenchmarkManifest) -> dict[str, Path]:
        return {name: manifest.runtime_path(name) for name in ("python", "benchmark_root", "config_path")}


__all__ = ["LiberoBenchmarkFactory"]
