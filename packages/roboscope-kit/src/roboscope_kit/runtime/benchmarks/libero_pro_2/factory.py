# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the LIBERO-Pro2.0 benchmark adapter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.selection import Selection, select
from roboscope_kit.runtime.benchmark.video import resolve_video_mode

from .adapter import LiberoPro2BenchmarkAdapter, LiberoPro2RuntimeConfig
from .protocol import CASES, EPISODES_PER_INSTANCE, MISSING_CASES, SUITES, TEST_TASKS, suite_instances

# SHA-256 of upstream assets/task_manifest.json and assets/benchmark_split_v1.json at the pinned commit.
TASK_MANIFEST_SHA256 = "989f61c5d178c499ec582281ac69ffa7478edc036f6036e938e46d61982c90bf"
BENCHMARK_SPLIT_SHA256 = "ea28c26259f92692c51e2f64b62253bbc1a6427aa9bd7357fea9fae77bb62335"
RUNTIME_PATHS = (
    "python",
    "benchmark_root",
    "simulator_root",
    "task_manifest",
    "benchmark_split",
    "config_path",
)


class LiberoPro2BenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in SUITES:
            raise ValueError(
                f"libero_pro_2 does not support suite {suite!r}; "
                f"supported suites: {', '.join(sorted(SUITES))}"
            )

    def create(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> LiberoPro2BenchmarkAdapter:
        if request.repeats not in (None, 1):
            raise ValueError("libero_pro_2 runs every episode once; --repeats is not supported")
        selection = self.selection(request, manifest)
        instances = None
        if request.quick_test or request.tasks is not None:
            instances = tuple(selection.tasks)
        trace = bool(request.trace) or (
            not request.quick_test and manifest.defaults.get("trace", False) is True
        )
        return self._create(
            request,
            manifest,
            instances=instances,
            episodes=selection.episodes,
            trace=trace,
            record_videos=True,
        )

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        return select(
            request,
            {instance.key: EPISODES_PER_INSTANCE for instance in suite_instances(request.suite)},
            default=manifest.defaults.get("episodes", EPISODES_PER_INSTANCE),
            available="<base task id>-<case>, for example "
            + ", ".join(f"{TEST_TASKS[request.suite][0]}-{case}" for case in ("BASE", "S01", "D01")),
        )

    def create_probe(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest, concurrency: int
    ) -> LiberoPro2BenchmarkAdapter:
        # Probe on every case of one base task, one episode each: the cases differ more than the tasks.
        instances = tuple(
            instance.key
            for instance in suite_instances(request.suite)
            if instance.task_id == TEST_TASKS[request.suite][0]
        )
        episodes = max(1, min(EPISODES_PER_INSTANCE, -(-concurrency // len(instances))))
        return self._create(request, manifest, instances=instances, episodes=episodes)

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        runtime = self._runtime(manifest)
        missing = [str(path) for path in runtime.values() if not path.exists()]
        if missing:
            raise RuntimeError(f"LIBERO-Pro2.0 runtime paths are missing: {', '.join(missing)}")
        for name, expected in (
            ("task_manifest", TASK_MANIFEST_SHA256),
            ("benchmark_split", BENCHMARK_SPLIT_SHA256),
        ):
            actual = hashlib.sha256(runtime[name].read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(f"LIBERO-Pro2.0 {runtime[name]} has SHA-256 {actual}, expected {expected}")
        tasks = json.loads(runtime["task_manifest"].read_text(encoding="utf-8"))["tasks"]
        split = json.loads(runtime["benchmark_split"].read_text(encoding="utf-8"))["splits"]["test"]
        published = {
            (task["suite"], int(task["base_task_id"]), task["case_id"])
            for task in tasks
            if int(task["base_task_id"]) in split[task["suite"]]
        }
        expected = {
            (suite, instance.task_id, instance.case_id)
            for suite in SUITES
            for instance in suite_instances(suite)
        }
        if {suite: tuple(ids) for suite, ids in split.items()} != TEST_TASKS or published != expected:
            raise RuntimeError("LIBERO-Pro2.0 test split does not match the frozen libero-pro-2-v1 instances")
        if any(case not in CASES for _suite, _task, case in published) or MISSING_CASES & published:
            raise RuntimeError("LIBERO-Pro2.0 task manifest has unexpected cases")
        missing_bddl = [
            task["bddl_path"]
            for task in tasks
            if not (runtime["task_manifest"].parent / task["bddl_path"]).is_file()
        ]
        if missing_bddl:
            raise RuntimeError(f"LIBERO-Pro2.0 BDDL files are missing: {missing_bddl[:3]}")
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "benchmark": "libero_pro_2",
            "paths": [str(path) for path in runtime.values()],
            "instances": {suite: len(suite_instances(suite)) for suite in SUITES},
        }

    def _create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        *,
        instances: tuple[str, ...] | None,
        episodes: int,
        trace: bool = False,
        record_videos: bool = False,
    ) -> LiberoPro2BenchmarkAdapter:
        self.validate_suite(request.suite)
        runtime = self._runtime(manifest)
        # Autotune probes never record: they measure the evaluation, not the video encoder.
        video_mode = (
            resolve_video_mode(request.videos, request.quick_test, manifest.defaults)
            if record_videos
            else "none"
        )
        return LiberoPro2BenchmarkAdapter(
            LiberoPro2RuntimeConfig(
                python=runtime["python"],
                simulator_root=runtime["simulator_root"],
                task_manifest=runtime["task_manifest"],
                libero_config_path=runtime["config_path"],
                suite=request.suite,
                num_trials=episodes,
                instances=instances,
                render_backend=str(manifest.defaults.get("render_backend", "egl")),
                video_mode=video_mode,
                max_videos=request.max_videos if video_mode != "none" else None,
                trace=trace,
                cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
                policy_encoding=str(manifest.defaults.get("policy_encoding", "json")),
            )
        )

    @staticmethod
    def _runtime(manifest: BenchmarkManifest) -> dict[str, Path]:
        return {name: manifest.runtime_path(name) for name in RUNTIME_PATHS}


__all__ = ["BENCHMARK_SPLIT_SHA256", "TASK_MANIFEST_SHA256", "LiberoPro2BenchmarkFactory"]
