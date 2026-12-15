# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Official VLA-Arena work manifest and SDK-native evaluator process adapter."""

from __future__ import annotations

import importlib
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roboscope_kit.protocol import ENCODINGS
from roboscope_kit.runtime.benchmark import (
    ProcessSpec,
    WorkerContext,
    WorkItem,
    WorkResult,
)
from roboscope_kit.runtime.benchmark.kit_path import KIT_PACKAGE, kit_import_root
from roboscope_kit.runtime.benchmark.video import VIDEOS_DIR, validate_video_options

from .protocol import (
    VLA_ARENA_DEFAULT_EPISODES,
    VLA_ARENA_DEFAULT_SAFETY_COST_THRESHOLD,
    VLA_ARENA_DEFAULT_SEED,
    VLA_ARENA_DEFAULT_SETTLE_STEPS,
    VLA_ARENA_SUITES,
    VlaArenaTaskSpec,
    compute_level_summary,
    episode_success,
    safe_success,
    verify_upstream_tree,
)


def validate_vla_arena_runtime(benchmark_root: Path, sdk_import_root: Path, checksums: Path) -> None:
    verify_upstream_tree(benchmark_root, checksums)
    expected_sdk_root = sdk_import_root.resolve()
    if kit_import_root().resolve() != expected_sdk_root:
        raise RuntimeError(f"SDK imported from {kit_import_root()}, expected {expected_sdk_root}")

    arena_pkg = importlib.import_module("vla_arena.vla_arena")
    sdk_worker = importlib.import_module("roboscope_kit.runtime.benchmarks.vla_arena.worker")
    expected_root = benchmark_root.resolve()
    pkg_path = Path(str(arena_pkg.__file__)).resolve()
    if expected_root not in pkg_path.parents:
        raise RuntimeError(f"VLA-Arena imported from {pkg_path}, expected under {expected_root}")
    worker_path = Path(str(sdk_worker.__file__)).resolve()
    if KIT_PACKAGE not in worker_path.parents:
        raise RuntimeError(f"SDK worker imported from {worker_path}, expected {KIT_PACKAGE}")
    bddl_dir = Path(str(arena_pkg.get_vla_arena_path("bddl_files"))).resolve()
    init_dir = Path(str(arena_pkg.get_vla_arena_path("init_states"))).resolve()
    for label, directory in (("bddl_files", bddl_dir), ("init_states", init_dir)):
        if not directory.is_dir():
            raise RuntimeError(f"VLA-Arena runtime directory is missing ({label}): {directory}")


@dataclass(frozen=True)
class VlaArenaRuntimeConfig:
    python: Path
    benchmark_root: Path
    upstream_checksums: Path
    suite: str
    num_trials: int = VLA_ARENA_DEFAULT_EPISODES
    task_keys: tuple[str, ...] | None = None
    chunk_size: int = 1
    seed: int = VLA_ARENA_DEFAULT_SEED
    settle_steps: int = VLA_ARENA_DEFAULT_SETTLE_STEPS
    safety_cost_threshold: float = VLA_ARENA_DEFAULT_SAFETY_COST_THRESHOLD
    safety_cost_gating: bool = False
    render_backend: str = "egl"
    video_mode: str = "none"
    max_videos: int | None = None
    cpu_threads: int = 1
    policy_encoding: str = "msgpack"
    chunk_camera_rendering: bool = True

    def __post_init__(self) -> None:
        if self.suite not in VLA_ARENA_SUITES:
            raise ValueError(f"unsupported VLA-Arena suite: {self.suite}")
        if self.num_trials < 1:
            raise ValueError("VLA-Arena trial count must be positive")
        if self.chunk_size < 1 or self.settle_steps < 0:
            raise ValueError("VLA-Arena chunk_size must be positive and settle_steps cannot be negative")
        if not math.isfinite(self.safety_cost_threshold) or self.safety_cost_threshold < 0:
            raise ValueError("VLA-Arena safety_cost_threshold must be finite and non-negative")
        if self.cpu_threads < 1:
            raise ValueError("VLA-Arena cpu_threads must be positive")
        if self.render_backend not in {"egl", "osmesa"}:
            raise ValueError(f"unsupported VLA-Arena render backend: {self.render_backend}")
        if self.policy_encoding not in ENCODINGS:
            raise ValueError(f"VLA-Arena policy_encoding must be one of {ENCODINGS}")
        if type(self.chunk_camera_rendering) is not bool:
            raise ValueError("VLA-Arena chunk_camera_rendering must be a boolean")
        if type(self.safety_cost_gating) is not bool:
            raise ValueError("VLA-Arena safety_cost_gating must be a boolean")
        validate_video_options(self.video_mode, self.max_videos)


class VlaArenaBenchmarkAdapter:
    """Run the official VLA-Arena protocol against an SDK Policy process."""

    def __init__(self, config: VlaArenaRuntimeConfig) -> None:
        self.config = config
        self.suite_spec = VLA_ARENA_SUITES[config.suite]
        all_tasks = {task.key: task for task in self.suite_spec.tasks()}
        if config.task_keys is None:
            self.tasks: tuple[VlaArenaTaskSpec, ...] = self.suite_spec.tasks()
        else:
            if len(config.task_keys) != len(set(config.task_keys)):
                raise ValueError("VLA-Arena task_keys must be unique")
            missing = [key for key in config.task_keys if key not in all_tasks]
            if missing:
                raise ValueError(f"unknown VLA-Arena tasks for {config.suite}: {', '.join(missing)}")
            self.tasks = tuple(all_tasks[key] for key in config.task_keys)

    def work_items(self) -> Sequence[WorkItem]:
        items: list[WorkItem] = []
        ordinal = 0
        # Longest horizons first so multi-worker runs minimize tail latency on long_horizon L1/L2.
        ordered = sorted(self.tasks, key=lambda task: (-task.max_steps, task.level, task.task_id))
        for start_episode in range(0, self.config.num_trials, self.config.chunk_size):
            count = min(self.config.chunk_size, self.config.num_trials - start_episode)
            for task in ordered:
                items.append(
                    WorkItem(
                        ordinal=ordinal,
                        item_id=(f"{task.key}-episodes-{start_episode:04d}-{start_episode + count:04d}"),
                        group_id=task.key,
                        payload={
                            "suite": self.config.suite,
                            "level": task.level,
                            "task_id": task.task_id,
                            "task_key": task.key,
                            "max_steps": task.max_steps,
                            "start_episode": start_episode,
                            "num_trials": count,
                        },
                        expected_results=count,
                    )
                )
                ordinal += 1
        return items

    def worker_process(self, context: WorkerContext) -> ProcessSpec:
        command = (
            str(self.config.python),
            "-m",
            "roboscope_kit.runtime.benchmarks.vla_arena.worker",
            "--worker-id",
            str(context.worker_id),
            "--policy-socket",
            str(context.replica_socket),
            "--suite",
            self.config.suite,
            "--seed",
            str(self.config.seed),
            "--settle-steps",
            str(self.config.settle_steps),
            "--safety-cost-threshold",
            str(self.config.safety_cost_threshold),
            "--benchmark-root",
            str(self.config.benchmark_root),
            "--sdk-import-root",
            str(kit_import_root()),
            "--upstream-checksums",
            str(self.config.upstream_checksums),
            "--action-representation",
            context.execution_contract.action_representation,
            "--queue-dir",
            str(context.queue_dir),
            "--worker-state-dir",
            str(context.state_dir),
        )
        if self.config.chunk_camera_rendering:
            command += ("--chunk-camera-rendering",)
        if self.config.safety_cost_gating:
            command += ("--safety-cost-gating",)
        if self.config.video_mode != "none":
            command += (
                "--video-mode",
                self.config.video_mode,
                "--video-dir",
                str(context.output_dir / VIDEOS_DIR),
            )
            if self.config.max_videos is not None:
                command += ("--max-videos", str(self.config.max_videos))
        image_sizes = context.execution_contract.image_sizes
        for feature, flag in (("images.primary", "--primary-size"), ("images.wrist", "--wrist-size")):
            if feature in image_sizes:
                height, width = image_sizes[feature]
                command += (flag, f"{height}x{width}")

        threads = str(self.config.cpu_threads)
        py_path = f"{self.config.benchmark_root}:{kit_import_root()}:{os.environ.get('PYTHONPATH', '')}"
        env = {
            "PYTHONPATH": py_path,
            "MUJOCO_GL": self.config.render_backend,
            "PYOPENGL_PLATFORM": self.config.render_backend,
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "ROBOSCOPE_POLICY_ENCODING": self.config.policy_encoding,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if self.config.render_backend == "egl":
            env["CUDA_VISIBLE_DEVICES"] = context.gpu_device
        return ProcessSpec(command=command, env=env)

    def aggregate(self, results: Sequence[WorkResult]) -> dict[str, Any]:
        tasks: dict[str, dict[str, Any]] = {}
        expected_keys = {task.key: task for task in self.tasks}
        inference_wait_s = 0.0
        episode_elapsed_s = 0.0
        camera_renders = 0
        camera_renders_skipped = 0

        for result in results:
            inference_wait_s += float(result.metadata.get("inference_wait_s", 0.0))
            camera_renders += int(result.metadata.get("camera_renders", 0))
            camera_renders_skipped += int(result.metadata.get("camera_renders_skipped", 0))
            episode_elapsed_s += sum(record.elapsed_s for record in result.records)
            tkey = str(result.metadata["task_key"])
            if tkey not in expected_keys:
                raise ValueError(f"unexpected VLA-Arena task_key in result: {tkey!r}")
            spec = expected_keys[tkey]
            row = tasks.setdefault(
                tkey,
                {
                    "task_key": tkey,
                    "level": spec.level,
                    "task_id": spec.task_id,
                    "task_description": str(result.metadata.get("task_description", "")),
                    "episodes": 0,
                    "successes": 0,
                    "raw_successes": 0,
                    "safe_successes": 0,
                    "cost_sum": 0.0,
                },
            )
            if not row["task_description"] and result.metadata.get("task_description"):
                row["task_description"] = str(result.metadata["task_description"])
            for record in result.records:
                if type(record.success) is not bool:
                    raise ValueError(f"non-boolean success for VLA-Arena record {record.record_id!r}")
                raw_success = record.metadata.get("env_success_raw", record.success)
                if type(raw_success) is not bool:
                    raise ValueError(f"non-boolean env_success_raw for {record.record_id!r}")
                cost = float(record.metadata.get("cost", 0.0))
                if not math.isfinite(cost) or cost < 0:
                    raise ValueError(f"invalid safety cost {cost!r} for {record.record_id!r}")
                cost_reported = record.metadata.get("cost_reported")
                if type(cost_reported) is not bool:
                    raise ValueError(f"non-boolean cost_reported for {record.record_id!r}")
                expected_success = episode_success(
                    raw_success,
                    cost=cost,
                    cost_reported=cost_reported,
                    gating=self.config.safety_cost_gating,
                    threshold=self.config.safety_cost_threshold,
                )
                if record.success != expected_success:
                    raise ValueError(
                        f"success mismatch on {record.record_id!r}: success={record.success}, "
                        f"raw={raw_success}, cost={cost}, gating={self.config.safety_cost_gating}"
                    )
                row["episodes"] += 1
                row["successes"] += int(record.success)
                row["raw_successes"] += int(raw_success)
                row["safe_successes"] += int(
                    safe_success(
                        raw_success,
                        cost=cost,
                        cost_reported=cost_reported,
                        threshold=self.config.safety_cost_threshold,
                    )
                )
                row["cost_sum"] += cost

        rows = []
        for task in self.tasks:
            row = tasks.get(
                task.key,
                {
                    "task_key": task.key,
                    "level": task.level,
                    "task_id": task.task_id,
                    "task_description": "",
                    "episodes": 0,
                    "successes": 0,
                    "raw_successes": 0,
                    "safe_successes": 0,
                    "cost_sum": 0.0,
                },
            )
            episodes = row["episodes"]
            row["success_rate"] = row["successes"] / episodes if episodes else 0.0
            row["raw_success_rate"] = row["raw_successes"] / episodes if episodes else 0.0
            row["safe_success_rate"] = row["safe_successes"] / episodes if episodes else 0.0
            row["mean_cost"] = row["cost_sum"] / episodes if episodes else 0.0
            rows.append(row)

        levels, suite_success_rate = compute_level_summary(rows)
        return {
            "tasks": rows,
            "levels": levels,
            "suite_success_rate": suite_success_rate,
            "safety_constrained": self.suite_spec.safety_constrained,
            "safety_cost_threshold": self.config.safety_cost_threshold,
            "safety_cost_gating": self.config.safety_cost_gating,
            "runtime_metrics": {
                "inference_wait_s": inference_wait_s,
                "episode_elapsed_s": episode_elapsed_s,
                "inference_wait_ratio": inference_wait_s / max(episode_elapsed_s, 1e-9),
                "camera_renders": camera_renders,
                "camera_renders_skipped": camera_renders_skipped,
            },
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "adapter": type(self).__name__,
            "benchmark": "vla_arena",
            "suite": self.config.suite,
            "dimension": self.suite_spec.dimension,
            "safety_constrained": self.suite_spec.safety_constrained,
            "safety_cost_threshold": self.config.safety_cost_threshold,
            "safety_cost_gating": self.config.safety_cost_gating,
            "protocol": "vla-arena-v1",
            "bound_hint": "gpu_infer",
            "task_keys": [task.key for task in self.tasks],
            "episodes_per_task": self.config.num_trials,
            "seed": self.config.seed,
            "settle_steps": self.config.settle_steps,
            "render_backend": self.config.render_backend,
            "policy_encoding": self.config.policy_encoding,
            "chunk_camera_rendering": self.config.chunk_camera_rendering,
        }


__all__ = [
    "VlaArenaBenchmarkAdapter",
    "VlaArenaRuntimeConfig",
    "validate_vla_arena_runtime",
]
