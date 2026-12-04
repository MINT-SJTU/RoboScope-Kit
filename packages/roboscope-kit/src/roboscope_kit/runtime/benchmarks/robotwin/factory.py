# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the official RoboTwin benchmark adapter."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import (
    BenchmarkRunRequest,
    nested_task_order,
    representative_indices,
)
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.rerun import RerunAdapter, select_rerun
from roboscope_kit.runtime.benchmark.selection import Selection, select

from .adapter import ROBOTWIN_ALL_TASKS, RoboTwinBenchmarkAdapter, RoboTwinRuntimeConfig
from .seed_protocol import protocol_suite, validate_seed_cache_generation

# The 2026-10-13/14 demo_randomized generation started from candidate seed 0 and overlapped
# 3,762 / 5,000 episodes (75.2%) with the official RoboTwin 2.0 training seeds. Refuse it
# explicitly so existing runtimes do not evaluate against leaked seeds after upgrading the Kit.
RETIRED_DEMO_RANDOMIZED_GENERATION = (
    "6def2325fa12b2e932aab080ac5a218a38e5857b7ebf40c50aeab8811ce35892"
)


def _check_retired_generation(suite: str, generation_digest: str, manifest: BenchmarkManifest) -> None:
    if suite == "demo_randomized" and generation_digest == RETIRED_DEMO_RANDOMIZED_GENERATION:
        raise RuntimeError(
            "This RoboTwin runtime uses the retired demo_randomized seed generation "
            f"({generation_digest[:12]}...), whose seeds overlapped 75.2% with official "
            "RoboTwin training demonstrations. Refresh the runtime in place with "
            f"`roboscope build robotwin {manifest.path.parent}` (existing RoboTwin assets, "
            "conda environment, and cuRobo build are reused)."
        )


class RoboTwinBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in {"demo_clean", "demo_randomized"}:
            raise ValueError(f"robotwin does not support suite {suite!r}")

    def create_rerun(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest,
        failed_record_ids: tuple[str, ...],
    ) -> RerunAdapter:
        adapter = self.create(request, manifest)
        rerun = select_rerun(adapter, failed_record_ids, lambda item: [
            (f"{request.suite}-{item.payload['task']}-episode-{index:04d}",
             {**item.payload, "episode_start": index, "episodes": 1})
            for index in range(item.payload["episode_start"],
                               item.payload["episode_start"] + item.payload["episodes"])
        ])
        tasks = tuple(dict.fromkeys(item.payload["task"] for item in rerun.items))
        if tasks:
            adapter.config = replace(adapter.config, tasks=tasks)
        return rerun


    def create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
    ) -> RoboTwinBenchmarkAdapter:
        selection = self.selection(request, manifest)
        adapter = self._create(
            request,
            manifest,
            selection.tasks,
            selection.episodes,
            protocol_run=not request.quick_test,
        )
        if not request.quick_test:
            # The generation always holds every task with every formal episode; a reduced run takes the
            # first seeds of its tasks from it.
            formal_episodes = next(iter(selection.full.values()))
            self._validate_formal_generation(adapter, manifest, tuple(selection.full), formal_episodes)
        return adapter

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        tasks = self._tasks(manifest)
        protocol = manifest.benchmark_protocols[BenchmarkName.ROBOTWIN]
        default = manifest.defaults.get("episodes", 1)
        if request.quick_test:  # A quick test needs neither a complete protocol nor an episode default.
            suite_protocol = (protocol.get("suites") or {}).get(request.suite) or {}
            formal = int(suite_protocol.get("episodes_per_task") or default or 1)
            return select(request, dict.fromkeys(tasks, formal))
        formal = int(protocol_suite(protocol, request.suite)["episodes_per_task"])
        return select(request, dict.fromkeys(tasks, formal), default=default)

    @staticmethod
    def _validate_formal_generation(
        adapter: RoboTwinBenchmarkAdapter,
        manifest: BenchmarkManifest,
        tasks: tuple[str, ...],
        episodes: int,
    ) -> None:
        protocol = manifest.benchmark_protocols[BenchmarkName.ROBOTWIN]
        scanner_path = manifest.runtime_path("seed_scanner_path")
        evidence = validate_seed_cache_generation(
            generation_dir=adapter.config.seed_cache_dir,
            suite=adapter.config.suite,
            tasks=tasks,
            episodes=episodes,
            protocol=protocol,
            robotwin_root=adapter.config.robotwin_root,
            scanner_path=scanner_path,
        )
        if evidence["generation_digest"] != adapter.config.seed_generation_digest:
            raise RuntimeError("RoboTwin seed generation differs from benchmark manifest")

    def create_probe(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        concurrency: int,
    ) -> RoboTwinBenchmarkAdapter:
        tasks = self._tasks(manifest)
        task_count = int(manifest.defaults.get("probe_task_count", 10))
        episodes = int(manifest.defaults.get("probe_episodes_per_task", 1))
        # Give every worker items_per_worker items: first add tasks as a prefix of one
        # nested order, then whole items per task, so each probe repeats the episodes of
        # every smaller probe.
        items_per_worker = probe_items_per_worker(manifest.defaults)
        if items_per_worker > 0:
            needed = items_per_worker * concurrency
            order = nested_task_order(len(tasks))
            indices = tuple(sorted(order[: max(task_count, needed)]))
            items_per_task = -(-needed // len(indices))
            if items_per_task > 1:
                shard = int(manifest.defaults["episode_shard_size"])
                episodes = max(episodes, items_per_task * shard)
        else:
            indices = representative_indices(len(tasks), task_count)
        protocol = manifest.benchmark_protocols[BenchmarkName.ROBOTWIN]
        episodes = min(episodes, int(protocol_suite(protocol, request.suite)["episodes_per_task"]))
        selected = tuple(tasks[index] for index in indices)
        adapter = self._create(
            request,
            manifest,
            selected,
            episodes,
            protocol_run=True,
        )
        formal_episodes = int(protocol_suite(protocol, request.suite)["episodes_per_task"])
        self._validate_formal_generation(adapter, manifest, tasks, formal_episodes)
        return adapter

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        python = Path(sys.executable)
        benchmark_python = manifest.runtime_path("benchmark_python")
        root = manifest.runtime_path("benchmark_root")
        deploy_policy = manifest.runtime_path("deploy_policy_path")
        launcher = manifest.runtime_path("launcher_path")
        required = (
            python,
            benchmark_python,
            root,
            root / "script" / "eval_policy.py",
            deploy_policy,
            launcher,
        )
        seed_cache_dir = manifest.runtime_path("seed_cache_dir", required=False)
        if seed_cache_dir is not None:
            required += (seed_cache_dir,)
        render_service = manifest.runtime_path("render_service_path", required=False)
        if render_service is not None:
            required += (render_service,)
        elif manifest.defaults.get("render_mode", "native") == "central":
            raise RuntimeError("RoboTwin render_mode central needs runtime.render_service_path")
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"RoboTwin runtime paths are missing: {', '.join(missing)}")
        generations = manifest.runtime.get("seed_generations")
        if isinstance(generations, dict):
            _check_retired_generation(
                "demo_randomized",
                str(generations.get("demo_randomized") or ""),
                manifest,
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "benchmark": "robotwin",
            "python": str(python),
            "benchmark_root": str(root),
            "task_count": len(self._tasks(manifest)),
        }

    def _create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        tasks: tuple[str, ...],
        episodes: int,
        *,
        protocol_run: bool,
    ) -> RoboTwinBenchmarkAdapter:
        self.validate_suite(request.suite)
        # The Scanner cache is mandatory for a full evaluation run (it makes the
        # optimized skip-play_once path the only path). A quick-test is exempt: it
        # may run without a cache, falling back to the official expert play_once
        # path so a fresh manifest can still be smoke-tested before seeds are scanned.
        protocol = manifest.benchmark_protocols[BenchmarkName.ROBOTWIN]
        generations = manifest.runtime.get("seed_generations")
        if isinstance(generations, dict):
            _check_retired_generation(
                request.suite,
                str(generations.get(request.suite) or ""),
                manifest,
            )
        if not protocol_run:
            seed_cache_dir = manifest.runtime_path("seed_cache_dir", required=False)
            protocol_id = None
            generation_digest = None
            instruction_seed_limit = None
        else:
            suite_protocol = protocol_suite(protocol, request.suite)
            if not isinstance(generations, dict):
                raise ValueError("RoboTwin runtime seed_generations must be an object")
            generation_digest = str(generations.get(request.suite) or "")
            if not generation_digest:
                raise ValueError(f"RoboTwin runtime has no seed generation for {request.suite}")
            generation_root = manifest.runtime_path("seed_generation_root")
            seed_cache_dir = generation_root / generation_digest
            protocol_id = str(protocol["protocol_id"])
            instruction_seed_limit = int(suite_protocol["seed_selection"]["instruction_seed_limit"])
        return RoboTwinBenchmarkAdapter(
            RoboTwinRuntimeConfig(
                sdk_python=Path(sys.executable),
                benchmark_python=manifest.runtime_path("benchmark_python"),
                robotwin_root=manifest.runtime_path("benchmark_root"),
                checkpoint_path=request.checkpoint_path,
                deploy_policy_path=manifest.runtime_path("deploy_policy_path"),
                launcher_path=manifest.runtime_path("launcher_path"),
                suite=request.suite,
                tasks=tasks,
                episodes_per_task=episodes,
                episode_shard_size=int(manifest.defaults["episode_shard_size"]),
                seed=int(manifest.defaults.get("seed", 0)),
                save_videos=bool(manifest.defaults.get("save_videos", False)) and not request.quick_test,
                cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
                render_mode=str(manifest.defaults.get("render_mode", "native")),
                render_services_per_gpu=int(manifest.defaults.get("render_services_per_gpu", 2)),
                render_service_path=manifest.runtime_path("render_service_path", required=False),
                seed_cache_dir=seed_cache_dir,
                protocol_id=protocol_id,
                seed_generation_digest=generation_digest,
                instruction_seed_limit=instruction_seed_limit,
            )
        )

    @staticmethod
    def _tasks(manifest: BenchmarkManifest) -> tuple[str, ...]:
        raw = manifest.benchmark_protocols[BenchmarkName.ROBOTWIN].get("tasks")
        if not isinstance(raw, list):
            raise ValueError("RoboTwin benchmark protocol tasks must be an array")
        tasks = tuple(str(task) for task in raw)
        if tasks != ROBOTWIN_ALL_TASKS:
            raise ValueError("RoboTwin benchmark protocol tasks must match the official task order")
        return tasks


__all__ = ["RoboTwinBenchmarkFactory"]
