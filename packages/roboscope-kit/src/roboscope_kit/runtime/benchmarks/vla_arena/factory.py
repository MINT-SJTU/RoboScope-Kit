# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the official VLA-Arena benchmark adapter."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import (
    BenchmarkRunRequest,
    representative_indices,
)
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.selection import Selection, select
from roboscope_kit.runtime.benchmark.video import resolve_video_mode

from .adapter import VlaArenaBenchmarkAdapter, VlaArenaRuntimeConfig
from .protocol import (
    VLA_ARENA_DEFAULT_EPISODES,
    VLA_ARENA_DEFAULT_SAFETY_COST_THRESHOLD,
    VLA_ARENA_DEFAULT_SEED,
    VLA_ARENA_DEFAULT_SETTLE_STEPS,
    VLA_ARENA_SUITES,
    verify_upstream_tree,
)


class VlaArenaBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in VLA_ARENA_SUITES:
            supported = ", ".join(sorted(VLA_ARENA_SUITES))
            raise ValueError(f"vla_arena does not support suite {suite!r}; supported suites: {supported}")

    def create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
    ) -> VlaArenaBenchmarkAdapter:
        selection = self.selection(request, manifest)
        task_keys = None
        if request.quick_test or request.tasks is not None:
            task_keys = tuple(selection.tasks)
        return self._create(
            request,
            manifest,
            task_keys=task_keys,
            episodes=selection.episodes,
            record_videos=True,
        )

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        spec = VLA_ARENA_SUITES[request.suite]
        available_tasks = {task.key: VLA_ARENA_DEFAULT_EPISODES for task in spec.tasks()}
        return select(
            request,
            available_tasks,
            default=manifest.defaults.get("episodes", VLA_ARENA_DEFAULT_EPISODES),
            available=", ".join(available_tasks),
        )

    def create_probe(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        concurrency: int,
    ) -> VlaArenaBenchmarkAdapter:
        self.validate_suite(request.suite)
        spec = VLA_ARENA_SUITES[request.suite]
        all_tasks = spec.tasks()
        probe_count = int(manifest.defaults.get("probe_task_count", min(6, len(all_tasks))))
        indices = representative_indices(len(all_tasks), probe_count)
        task_keys = tuple(all_tasks[idx].key for idx in indices)
        episodes = int(manifest.defaults.get("probe_episodes_per_task", 1))
        items_per_worker = probe_items_per_worker(manifest.defaults)
        if items_per_worker > 0:
            chunk_size = int(manifest.defaults.get("chunk_size", 1))
            chunks_per_task = -(-items_per_worker * concurrency // len(task_keys))
            episodes = max(episodes, chunks_per_task * chunk_size)
        default_episodes = int(manifest.defaults.get("episodes") or VLA_ARENA_DEFAULT_EPISODES)
        episodes = min(episodes, default_episodes)
        return self._create(request, manifest, task_keys=task_keys, episodes=episodes)

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        runtime = self._runtime(manifest)
        required = (runtime["python"], runtime["benchmark_root"], runtime["upstream_checksums"])
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"VLA-Arena runtime paths are missing: {', '.join(missing)}")
        verified_files = verify_upstream_tree(runtime["benchmark_root"], runtime["upstream_checksums"])
        output_dir.mkdir(parents=True, exist_ok=True)
        backend = str(manifest.defaults.get("render_backend", "egl"))
        py_path = f"{runtime['benchmark_root']}:{kit_import_root()}:{os.environ.get('PYTHONPATH', '')}"
        env = {
            **os.environ,
            "PYTHONPATH": py_path,
            "MUJOCO_GL": backend,
            "PYOPENGL_PLATFORM": backend,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        subprocess.run(
            [
                str(runtime["python"]),
                "-m",
                "roboscope_kit.runtime.benchmarks.vla_arena.worker",
                "--self-test",
                "--suite",
                "safety_static_obstacles",
                "--benchmark-root",
                str(runtime["benchmark_root"]),
                "--sdk-import-root",
                str(kit_import_root()),
                "--upstream-checksums",
                str(runtime["upstream_checksums"]),
                "--seed",
                str(int(manifest.defaults.get("seed", VLA_ARENA_DEFAULT_SEED))),
            ],
            check=True,
            env=env,
        )
        return {
            "benchmark": "vla_arena",
            "paths": [str(path) for path in required],
            "suites": sorted(VLA_ARENA_SUITES),
            "render_backend": backend,
            "verified_upstream_files": verified_files,
        }

    def _create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        *,
        task_keys: tuple[str, ...] | None,
        episodes: int,
        record_videos: bool = False,
    ) -> VlaArenaBenchmarkAdapter:
        self.validate_suite(request.suite)
        runtime = self._runtime(manifest)
        video_mode = "none"
        if record_videos:
            video_mode = resolve_video_mode(request.videos, request.quick_test, manifest.defaults)
        return VlaArenaBenchmarkAdapter(
            VlaArenaRuntimeConfig(
                python=runtime["python"],
                benchmark_root=runtime["benchmark_root"],
                upstream_checksums=runtime["upstream_checksums"],
                suite=request.suite,
                num_trials=episodes,
                task_keys=task_keys,
                chunk_size=int(manifest.defaults.get("chunk_size", 1)),
                seed=int(manifest.defaults.get("seed", VLA_ARENA_DEFAULT_SEED)),
                settle_steps=int(manifest.defaults.get("settle_steps", VLA_ARENA_DEFAULT_SETTLE_STEPS)),
                safety_cost_threshold=float(
                    manifest.defaults.get("safety_cost_threshold", VLA_ARENA_DEFAULT_SAFETY_COST_THRESHOLD)
                ),
                safety_cost_gating=manifest.defaults.get("safety_cost_gating", False),
                render_backend=str(manifest.defaults.get("render_backend", "egl")),
                video_mode=video_mode,
                max_videos=request.max_videos if video_mode != "none" else None,
                cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
                policy_encoding=str(manifest.defaults.get("policy_encoding", "msgpack")),
                chunk_camera_rendering=bool(manifest.defaults.get("chunk_camera_rendering", True)),
            )
        )

    @staticmethod
    def _runtime(manifest: BenchmarkManifest) -> dict[str, Path]:
        return {
            name: manifest.runtime_path(name) for name in ("python", "benchmark_root", "upstream_checksums")
        }


__all__ = ["VLA_ARENA_DEFAULT_EPISODES", "VlaArenaBenchmarkFactory"]
