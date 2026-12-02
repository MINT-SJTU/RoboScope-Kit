# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the BEHAVIOR Challenge 2026 adapter."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.selection import Selection, select

from .adapter import BehaviorBenchmarkAdapter, BehaviorRuntimeConfig
from .tasks import (
    INSTANCES_PER_TASK,
    PROBE_TASKS,
    PYTHON_HASH_SEED,
    QUICK_TEST_TASK,
    SUITES,
    TASK_NAMES,
)

# Probe tasks that take more instances before the probe adds tasks.
PROBE_BASE_TASKS = 3


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


class BehaviorBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in SUITES:
            supported = ", ".join(SUITES)
            raise ValueError(f"behavior does not support suite {suite!r}; supported suites: {supported}")

    def selection(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest
    ) -> Selection:
        self.validate_suite(request.suite)
        return select(
            request,
            {task: INSTANCES_PER_TASK for task in TASK_NAMES},
            default=manifest.defaults.get("episodes"),
            quick_task=QUICK_TEST_TASK,
            quick_episodes=1,
        )

    def create(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> BehaviorBenchmarkAdapter:
        selected = self.selection(request, manifest)
        return self._create(request, manifest, selected.tasks, selected.episodes)

    def create_probe(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        concurrency: int,
    ) -> BehaviorBenchmarkAdapter:
        items = max(
            int(manifest.defaults.get("probe_tasks", 1)),
            probe_items_per_worker(manifest.defaults) * concurrency,
        )
        instances = min(INSTANCES_PER_TASK, math.ceil(items / PROBE_BASE_TASKS))
        count = max(min(items, PROBE_BASE_TASKS), math.ceil(items / instances))
        return self._create(
            request, manifest, PROBE_TASKS[:count], instances, instances_per_worker_override=1
        )

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        paths = self._runtime_paths(manifest)
        for name, path in paths.items():
            if not path.exists():
                raise RuntimeError(f"BEHAVIOR runtime {name} is missing: {path}")
        output_dir.mkdir(parents=True, exist_ok=True)
        checks = {}
        for suite in SUITES:
            report = output_dir / f"behavior-check-{suite}.json"
            subprocess.run(
                (
                    str(paths["python"]),
                    "-m",
                    "roboscope_kit.runtime.benchmarks.behavior.check",
                    "--task",
                    QUICK_TEST_TASK,
                    "--suite",
                    suite,
                    "--report",
                    str(report),
                ),
                check=True,
                env={
                    **os.environ,
                    "PYTHONPATH": str(kit_import_root()),
                    "OMNIGIBSON_DATA_PATH": str(paths["data"]),
                    "OMNI_KIT_ACCEPT_EULA": "YES",
                    "PYTHONHASHSEED": str(PYTHON_HASH_SEED),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                stdout=subprocess.DEVNULL,
            )
            checks[suite] = json.loads(report.read_text(encoding="utf-8"))
        return {
            "benchmark": "behavior",
            "python": str(paths["python"]),
            "suites": list(SUITES),
            "tasks": len(TASK_NAMES),
            "checks": checks,
        }

    @staticmethod
    def _runtime_paths(manifest: BenchmarkManifest) -> dict[str, Path]:
        return {name: manifest.runtime_path(name) for name in ("python", "data")}

    def _create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        tasks: tuple[str, ...],
        instances: int,
        *,
        instances_per_worker_override: int | None = None,
    ) -> BehaviorBenchmarkAdapter:
        self.validate_suite(request.suite)
        paths = self._runtime_paths(manifest)
        defaults = manifest.defaults
        return BehaviorBenchmarkAdapter(
            BehaviorRuntimeConfig(
                python=paths["python"],
                data_path=paths["data"],
                suite=request.suite,
                tasks=tasks,
                instances_per_task=instances,
                write_video=bool(defaults.get("write_video", False)),
                cpu_threads=_env_int(
                    "ROBOSCOPE_BEHAVIOR_CPU_THREADS", int(defaults.get("client_cpu_threads", 1))
                ),
                kit_cpu_threads=_env_int(
                    "ROBOSCOPE_BEHAVIOR_KIT_THREADS", int(defaults.get("kit_cpu_threads", 3))
                ),
                physx_threads=_env_int(
                    "ROBOSCOPE_BEHAVIOR_PHYSX_THREADS", int(defaults.get("physx_threads", 2))
                ),
                envs_per_worker=_env_int(
                    "ROBOSCOPE_BEHAVIOR_ENVS_PER_WORKER", int(defaults.get("envs_per_worker", 1))
                ),
                instances_per_worker=(
                    instances_per_worker_override
                    if instances_per_worker_override is not None
                    else _env_int(
                        "ROBOSCOPE_BEHAVIOR_INSTANCES_PER_WORKER",
                        int(defaults.get("instances_per_worker", 1)),
                    )
                ),
                isaac_opt=_env_bool("ROBOSCOPE_BEHAVIOR_ISAAC_OPT", bool(defaults.get("isaac_opt", True))),
            )
        )

    @staticmethod
    def _instances(request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> int:
        if request.quick_test:
            return 1
        value = request.episodes or int(manifest.defaults.get("episodes", INSTANCES_PER_TASK))
        if not 1 <= value <= INSTANCES_PER_TASK:
            raise ValueError(
                f"BEHAVIOR episodes per task must be in [1, {INSTANCES_PER_TASK}]; received {value}"
            )
        return value


__all__ = ["BehaviorBenchmarkFactory"]
