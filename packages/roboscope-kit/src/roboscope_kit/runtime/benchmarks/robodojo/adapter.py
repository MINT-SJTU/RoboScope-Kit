# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Work scheduling and result aggregation for RoboDojo simulation."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark import ProcessSpec, WorkerContext, WorkItem, WorkResult

from .tasks import SUITES, TASK_EPISODES, TASK_STEP_LIMITS


@dataclass(frozen=True)
class RoboDojoRuntimeConfig:
    python: Path
    benchmark_root: Path
    suite: str
    tasks: tuple[str, ...]
    episodes: Mapping[str, int]
    episode_shard_size: int
    seed: int
    cpu_threads: int
    unpaced_render: bool = False
    control_state_reuse: bool = False
    physics_threads: int | None = None
    observation_queue_size: int = 0
    deferred_batch_planner: bool = False
    compact_physx_buffers: bool = False
    headless_experience: bool = False
    simulator_start_slots: int = 4
    simulator_start_free_gpu_mib: int = 0
    simulator_cuda_mps: bool = False
    fast_envs_per_worker: int = 1
    fast_reset: bool = False
    fast_render_warmup_frames: int = -1
    max_episodes_per_launch: int = 1
    fast_rigid_physics: bool = False
    persistent_simulator: bool = False

    def __post_init__(self) -> None:
        if self.suite not in SUITES:
            raise ValueError(f"unsupported RoboDojo suite: {self.suite}")
        if not self.tasks or len(self.tasks) != len(set(self.tasks)):
            raise ValueError("RoboDojo tasks must be nonempty and unique")
        if set(self.tasks) - set(SUITES[self.suite]) or set(self.episodes) != set(self.tasks):
            raise ValueError("RoboDojo tasks and episode counts do not match the suite")
        if self.episode_shard_size < 1 or self.cpu_threads < 1 or self.seed < 0:
            raise ValueError("RoboDojo shard size and CPU threads must be positive; seed must be nonnegative")
        if any(type(value) is not bool for value in (
            self.unpaced_render, self.control_state_reuse, self.deferred_batch_planner,
            self.compact_physx_buffers, self.headless_experience, self.simulator_cuda_mps,
            self.fast_reset, self.fast_rigid_physics, self.persistent_simulator,
        )):
            raise ValueError("RoboDojo runtime switches must be booleans")
        if type(self.fast_envs_per_worker) is not int or self.fast_envs_per_worker < 1:
            raise ValueError("RoboDojo fast_envs_per_worker must be a positive integer")
        if type(self.fast_render_warmup_frames) is not int or self.fast_render_warmup_frames < -1:
            raise ValueError("RoboDojo fast_render_warmup_frames must be an integer >= -1")
        if type(self.max_episodes_per_launch) is not int or self.max_episodes_per_launch < 1:
            raise ValueError("RoboDojo max_episodes_per_launch must be a positive integer")
        for name in ("simulator_start_slots", "simulator_start_free_gpu_mib"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"RoboDojo {name} must be a nonnegative integer")
        if self.simulator_start_free_gpu_mib and not self.simulator_start_slots:
            raise ValueError("RoboDojo simulator_start_free_gpu_mib requires simulator_start_slots")
        if self.physics_threads is not None and (
            type(self.physics_threads) is not int or self.physics_threads not in (1, 4, 8)
        ):
            raise ValueError("RoboDojo physics_threads must be null, 1, 4 or 8")
        if type(self.observation_queue_size) is not int or not 0 <= self.observation_queue_size <= 10:
            raise ValueError("RoboDojo observation_queue_size must be an integer from 0 to 10")
        for task, count in self.episodes.items():
            if type(count) is not int or not 1 <= count <= TASK_EPISODES[task]:
                raise ValueError(f"invalid episode count for RoboDojo task {task!r}: {count!r}")


class RoboDojoBenchmarkAdapter:
    def __init__(self, config: RoboDojoRuntimeConfig) -> None:
        self.config = config

    @property
    def simulator_cuda_mps(self) -> bool:
        """Whether ``--cuda-mps`` also runs this run's simulators under the MPS session."""
        return self.config.simulator_cuda_mps

    def work_items(self) -> Sequence[WorkItem]:
        shards: list[tuple[int, int, str, int, int]] = []
        shard_size = self.config.episode_shard_size
        for start in range(0, max(self.config.episodes.values()), shard_size):
            for task in self.config.tasks:
                count = min(shard_size, self.config.episodes[task] - start)
                if count <= 0:
                    continue
                shards.append((-TASK_STEP_LIMITS.get(task, 0) * count, start, task, count, start))
        shards.sort()
        items: list[WorkItem] = []
        for _, _, task, count, start in shards:
            item_id = f"{self.config.suite}-{task}-layouts-{start:04d}-{start + count:04d}"
            items.append(WorkItem(
                ordinal=len(items),
                item_id=item_id,
                group_id=task,
                payload={"task": task, "seed": self.config.seed, "start": start, "count": count},
                expected_results=count,
            ))
        return tuple(items)

    def worker_process(self, context: WorkerContext) -> ProcessSpec:
        threads = str(self.config.cpu_threads)
        if self.config.observation_queue_size and not context.execution_contract.step_observation_updates:
            raise ValueError("RoboDojo observation overlap requires a Policy that declares step updates")
        fast_mode = getattr(context.execution_contract, "eval_mode", "strict") == "fast"
        interactive = getattr(context.execution_contract, "interactive", False)
        if interactive and self.config.observation_queue_size:
            raise ValueError("interactive RoboDojo policies do not support observation overlap")
        envs_per_worker = 1 if interactive else (self.config.fast_envs_per_worker if fast_mode else 1)
        max_batch = max(1, self.config.max_episodes_per_launch // self.config.episode_shard_size)
        return ProcessSpec(
            command=(
                sys.executable, "-I", "-m", "roboscope_kit.runtime.benchmarks.robodojo.worker",
                "--worker-id", str(context.worker_id),
                "--gpu-id", context.gpu_device,
                "--policy-socket", str(context.replica_socket),
                "--action-representation", context.execution_contract.action_representation,
                "--observation-queue-size", str(self.config.observation_queue_size),
                "--observation-stride", str(context.execution_contract.observation_stride),
                *(("--step-observation-updates",)
                  if context.execution_contract.step_observation_updates else ()),
                *(("--interactive-policy",) if interactive else ()),
                "--benchmark-python", str(self.config.python),
                "--benchmark-root", str(self.config.benchmark_root),
                "--queue-dir", str(context.queue_dir),
                "--worker-state-dir", str(context.state_dir),
                "--output-dir", str(context.output_dir),
                *(("--unpaced-render",) if self.config.unpaced_render else ()),
                *(("--control-state-reuse",) if self.config.control_state_reuse else ()),
                *(("--physics-threads", str(self.config.physics_threads))
                  if self.config.physics_threads is not None else ()),
                *(("--deferred-batch-planner",) if self.config.deferred_batch_planner else ()),
                *(("--compact-physx-buffers",) if self.config.compact_physx_buffers else ()),
                *(("--headless-experience",) if self.config.headless_experience else ()),
                "--simulator-start-slots", str(self.config.simulator_start_slots),
                "--simulator-start-free-gpu-mib", str(self.config.simulator_start_free_gpu_mib),
                *(("--envs-per-worker", str(envs_per_worker)) if envs_per_worker > 1 else ()),
                *(("--fast-reset",) if fast_mode and self.config.fast_reset else ()),
                *(("--fast-rigid-physics",) if fast_mode and self.config.fast_rigid_physics else ()),
                *(("--render-warmup-frames", str(self.config.fast_render_warmup_frames))
                  if fast_mode and self.config.fast_render_warmup_frames >= 0 else ()),
                *(("--max-batch-size", str(max_batch)) if max_batch > 1 else ()),
                *(("--persistent-simulator",) if self.config.persistent_simulator else ()),
                *(
                    argument
                    for feature, (height, width) in sorted(context.execution_contract.image_sizes.items())
                    for argument in ("--camera-size", f"{feature}={height}x{width}")
                ),
            ),
            cwd=self.config.benchmark_root,
            env={
                # The Worker passes this on to its simulator; under CUDA MPS the runtime replaces it with
                # the GPU's slot in the MPS session.
                "CUDA_VISIBLE_DEVICES": context.gpu_device,
                "OMP_NUM_THREADS": threads,
                "MKL_NUM_THREADS": threads,
                "OPENBLAS_NUM_THREADS": threads,
                "TOKENIZERS_PARALLELISM": "false",
            },
        )

    def aggregate(self, results: Sequence[WorkResult]) -> dict[str, Any]:
        rows: dict[str, dict[str, Any]] = {
            task: {"task": task, "episodes": 0, "successes": 0, "score_sum": 0.0}
            for task in self.config.tasks
        }
        for result in results:
            task = str(result.metadata["task"])
            row = rows[task]
            for record in result.records:
                row["episodes"] += 1
                row["successes"] += int(record.success)
                row["score_sum"] += float(record.metadata["score"])
        for row in rows.values():
            count = row["episodes"]
            row["success_rate"] = row["successes"] / count if count else 0.0
            row["mean_score"] = row["score_sum"] / count if count else 0.0
        return {"tasks": list(rows.values())}

    def metadata(self) -> dict[str, Any]:
        return {
            "adapter": type(self).__name__,
            "benchmark": "robodojo",
            "suite": self.config.suite,
            "protocol": "robodojo-v1",
            "tasks": list(self.config.tasks),
            "episodes_per_task": dict(self.config.episodes),
            "episode_shard_size": self.config.episode_shard_size,
            "seed": self.config.seed,
            "runtime_options": {
                "unpaced_render": self.config.unpaced_render,
                "control_state_reuse": self.config.control_state_reuse,
                "physics_threads": self.config.physics_threads,
                "observation_queue_size": self.config.observation_queue_size,
                "deferred_batch_planner": self.config.deferred_batch_planner,
                "compact_physx_buffers": self.config.compact_physx_buffers,
                "headless_experience": self.config.headless_experience,
                "simulator_start_slots": self.config.simulator_start_slots,
                "simulator_start_free_gpu_mib": self.config.simulator_start_free_gpu_mib,
                "simulator_cuda_mps": self.config.simulator_cuda_mps,
                "fast_envs_per_worker": self.config.fast_envs_per_worker,
                "fast_reset": self.config.fast_reset,
                "fast_render_warmup_frames": self.config.fast_render_warmup_frames,
                "max_episodes_per_launch": self.config.max_episodes_per_launch,
                "fast_rigid_physics": self.config.fast_rigid_physics,
                "persistent_simulator": self.config.persistent_simulator,
            },
            "bound_hint": "gpu_infer",
        }
