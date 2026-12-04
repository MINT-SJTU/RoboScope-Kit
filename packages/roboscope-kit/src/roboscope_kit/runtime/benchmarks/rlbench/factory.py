# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the RLBench PerAct 18-task adapter."""

from __future__ import annotations

import json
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

from .adapter import RLBenchBenchmarkAdapter, RLBenchRuntimeConfig
from .tasks import EPISODES_PER_TASK, PYTHON_HASH_SEED, QUICK_TEST_TASK, SUITES, TASK_NAMES


class RLBenchBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in SUITES:
            supported = ", ".join(SUITES)
            raise ValueError(f"rlbench does not support suite {suite!r}; supported suites: {supported}")

    def create_rerun(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest,
        failed_record_ids: tuple[str, ...],
    ) -> RerunAdapter:
        adapter = self.create(request, manifest)

        def episodes(item):
            segments = item.payload.get("segments", [item.payload])
            return [
                (f"{segment['task']}-episode-{index:02d}",
                 {"task": segment["task"], "episodes": [index]})
                for segment in segments for index in segment["episodes"]
            ]

        rerun = select_rerun(adapter, failed_record_ids, episodes)
        # Formal RLBench's single item is replaced with independent non-formal task episodes.
        rerun.items = tuple(replace(item, group_id=item.payload["task"]) for item in rerun.items)
        tasks = tuple(dict.fromkeys(item.payload["task"] for item in rerun.items))
        if tasks:
            adapter.config = replace(adapter.config, tasks=tasks)
        return rerun

    def create(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> RLBenchBenchmarkAdapter:
        selection = self.selection(request, manifest)
        return self._create(request, manifest, selection.tasks, selection.episodes)

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        return select(
            request,
            dict.fromkeys(TASK_NAMES, EPISODES_PER_TASK),
            default=manifest.defaults.get("episodes", EPISODES_PER_TASK),
            quick_task=QUICK_TEST_TASK,
            inexact="an episode depends on everything its simulator ran before",
        )

    def create_probe(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        concurrency: int,
    ) -> RLBenchBenchmarkAdapter:
        # Every task, a growing prefix of test episodes: each probe repeats the episodes of
        # every smaller probe and mixes the tasks in the formal run's proportions.
        episodes = int(manifest.defaults.get("probe_episodes_per_task", 1))
        items_per_worker = probe_items_per_worker(manifest.defaults)
        if items_per_worker > 0:
            episodes = max(episodes, -(-items_per_worker * concurrency // len(TASK_NAMES)))
        return self._create(request, manifest, TASK_NAMES, min(episodes, EPISODES_PER_TASK))

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        paths = self._runtime_paths(manifest)
        for name, path in paths.items():
            if not path.exists():
                raise RuntimeError(f"RLBench runtime {name} is missing: {path}")
        coppeliasim = str(paths["coppeliasim"])
        # Checks the quick-test task's test episodes against the frozen digest, then launches
        # CoppeliaSim headless and renders that task's first test episode; the build checks
        # every task's episodes.
        output_dir.mkdir(parents=True, exist_ok=True)
        report = output_dir / "rlbench-check.json"
        subprocess.run(
            (
                str(paths["python"]),
                "-m",
                "roboscope_kit.runtime.benchmarks.rlbench.check",
                "--test-set",
                str(paths["test_set"]),
                "--xvfb",
                str(paths["xvfb"]),
                "--task",
                QUICK_TEST_TASK,
                "--report",
                str(report),
            ),
            check=True,
            env={
                **os.environ,
                "PYTHONPATH": str(kit_import_root()),
                "COPPELIASIM_ROOT": coppeliasim,
                "LD_LIBRARY_PATH": ":".join((coppeliasim, os.environ.get("LD_LIBRARY_PATH", ""))),
                "QT_QPA_PLATFORM_PLUGIN_PATH": coppeliasim,
                "CUDA_VISIBLE_DEVICES": "",
                "LP_NUM_THREADS": "2",
                "PYTHONHASHSEED": str(PYTHON_HASH_SEED),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            stdout=subprocess.DEVNULL,
        )
        return {
            "benchmark": "rlbench",
            "python": str(paths["python"]),
            "suites": list(SUITES),
            "tasks": list(TASK_NAMES),
            "check": json.loads(report.read_text(encoding="utf-8")),
        }

    @staticmethod
    def _runtime_paths(manifest: BenchmarkManifest) -> dict[str, Path]:
        return {name: manifest.runtime_path(name) for name in ("python", "coppeliasim", "test_set", "xvfb")}

    def _create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        tasks: tuple[str, ...],
        episodes: int,
    ) -> RLBenchBenchmarkAdapter:
        self.validate_suite(request.suite)
        paths = self._runtime_paths(manifest)
        return RLBenchBenchmarkAdapter(
            RLBenchRuntimeConfig(
                python=paths["python"],
                coppeliasim=paths["coppeliasim"],
                test_set=paths["test_set"],
                xvfb=paths["xvfb"],
                suite=request.suite,
                tasks=tasks,
                episodes_per_task=episodes,
                chunk_size=int(manifest.defaults.get("chunk_size", 1)),
                cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
            )
        )


__all__ = ["RLBenchBenchmarkFactory"]
