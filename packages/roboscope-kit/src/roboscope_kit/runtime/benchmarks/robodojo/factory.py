# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Build RoboDojo adapters from the pinned simulation manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest, nested_task_prefix
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.selection import Selection, select

from .adapter import RoboDojoBenchmarkAdapter, RoboDojoRuntimeConfig
from .tasks import SUITES, TASK_EPISODES

SOURCE_REVISION = "a2bf7a7e640eea2d9df9e8d8b967c809d079ad13"


class RoboDojoBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in SUITES:
            raise ValueError(f"unsupported RoboDojo suite: {suite!r}")

    @staticmethod
    def _validate_manifest(manifest: BenchmarkManifest) -> None:
        protocol = manifest.benchmark_protocols.get(BenchmarkName.ROBODOJO, {})
        if protocol.get("source_revision") != SOURCE_REVISION or protocol.get("tasks") != TASK_EPISODES:
            raise ValueError("RoboDojo manifest does not match the pinned task protocol")

    def create(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> RoboDojoBenchmarkAdapter:
        selection = self.selection(request, manifest)
        return self._create(
            manifest, request.suite, selection.tasks, dict(selection.counts),
            int(manifest.defaults["episode_shard_size"]),
        )

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        return select(request, {task: TASK_EPISODES[task] for task in SUITES[request.suite]})

    def create_probe(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest, concurrency: int
    ) -> RoboDojoBenchmarkAdapter:
        self.validate_suite(request.suite)
        if concurrency < 1:
            raise ValueError("RoboDojo probe concurrency must be positive")
        shard_size = (
            max(1, int(manifest.defaults.get("fast_envs_per_worker", 1)))
            if request.eval_mode == "fast"
            else 1
        )
        if request.episodes is not None:
            shard_size = min(shard_size, max(1, int(request.episodes)))
        available = SUITES[request.suite]
        wanted = max(
            int(manifest.defaults.get("probe_task_count", 3)),
            max(1, probe_items_per_worker(manifest.defaults)) * concurrency,
        )
        indices = nested_task_prefix(len(available), wanted)
        tasks = tuple(available[index] for index in indices)
        per_task_shards = max(1, -(-wanted // len(tasks)))
        counts = {task: min(per_task_shards * shard_size, TASK_EPISODES[task]) for task in tasks}
        return self._create(
            manifest, request.suite, tasks, counts, shard_size, max_episodes_per_launch=shard_size,
        )

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        self._validate_manifest(manifest)
        python = manifest.runtime_path("python")
        root = manifest.runtime_path("benchmark_root")
        required = (
            python,
            root / "src/eval_client/main.py",
            root / "XPolicyLab/policy/RoboScopeKit/deploy.py",
        )
        missing = [str(path) for path in required if not path.exists()]
        seed = int(manifest.defaults.get("seed", 1))
        layouts = root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed)
        for task, count in TASK_EPISODES.items():
            missing.extend(str(layouts / f"{task}_{i}.json") for i in range(count)
                           if not (layouts / f"{task}_{i}.json").is_file())
        if missing:
            raise RuntimeError(f"RoboDojo runtime or layouts are missing: {', '.join(missing[:10])}")
        output_dir.mkdir(parents=True, exist_ok=True)
        return {"benchmark": "robodojo", "task_count": len(TASK_EPISODES), "seed": seed}

    def _create(
        self, manifest: BenchmarkManifest, suite: str, tasks: tuple[str, ...],
        counts: dict[str, int], shard_size: int, *, max_episodes_per_launch: int | None = None,
    ) -> RoboDojoBenchmarkAdapter:
        self._validate_manifest(manifest)
        launch_cap = (
            max_episodes_per_launch
            if max_episodes_per_launch is not None
            else int(manifest.defaults.get("max_episodes_per_launch", 1))
        )
        return RoboDojoBenchmarkAdapter(RoboDojoRuntimeConfig(
            python=manifest.runtime_path("python"),
            benchmark_root=manifest.runtime_path("benchmark_root"),
            suite=suite,
            tasks=tasks,
            episodes=counts,
            episode_shard_size=shard_size,
            seed=int(manifest.defaults.get("seed", 1)),
            cpu_threads=int(manifest.defaults.get("client_cpu_threads", 2)),
            unpaced_render=manifest.defaults.get("unpaced_render", False),
            control_state_reuse=manifest.defaults.get("control_state_reuse", False),
            physics_threads=manifest.defaults.get("physics_threads"),
            observation_queue_size=manifest.defaults.get("observation_queue_size", 0),
            deferred_batch_planner=manifest.defaults.get("deferred_batch_planner", False),
            compact_physx_buffers=manifest.defaults.get("compact_physx_buffers", False),
            headless_experience=manifest.defaults.get("headless_experience", False),
            simulator_start_slots=manifest.defaults.get("simulator_start_slots", 4),
            simulator_start_free_gpu_mib=manifest.defaults.get("simulator_start_free_gpu_mib", 0),
            simulator_cuda_mps=manifest.defaults.get("simulator_cuda_mps", False),
            fast_envs_per_worker=manifest.defaults.get("fast_envs_per_worker", 1),
            fast_reset=manifest.defaults.get("fast_reset", False),
            fast_render_warmup_frames=manifest.defaults.get("fast_render_warmup_frames", -1),
            max_episodes_per_launch=launch_cap,
            fast_rigid_physics=manifest.defaults.get("fast_rigid_physics", False),
            persistent_simulator=manifest.defaults.get("persistent_simulator", False),
        ))
