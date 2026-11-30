# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""BEHAVIOR Challenge 2026 work manifest and SDK-native worker process adapter."""

from __future__ import annotations

import math
import os
import shutil
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark import ProcessSpec, WorkerContext, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root

from .tasks import (
    ACTION_DIM,
    ACTION_REPRESENTATION,
    BEHAVIOR_1K_COMMIT,
    CAMERAS,
    CONTROL_HZ,
    EVAL_SEED,
    EVAL_TIMEOUT_MULTIPLIER,
    INSTANCES_PER_TASK,
    MAX_STEPS,
    PROTOCOL_VERSION,
    PYTHON_HASH_SEED,
    ROBOT,
    ROLLOUT_ID,
    SUITE_OBSERVATIONS,
    SUITES,
    TASK_IDS,
    TASK_NAMES,
    TASK_SCENES,
    TERMINATIONS,
    episode_id_for,
    instance_id,
)


@dataclass(frozen=True)
class BehaviorRuntimeConfig:
    python: Path
    data_path: Path
    suite: str
    tasks: tuple[str, ...]
    instances_per_task: int
    write_video: bool = False
    cpu_threads: int = 1
    kit_cpu_threads: int = 3
    physx_threads: int = 2
    envs_per_worker: int = 1
    instances_per_worker: int = 1
    isaac_opt: bool = True

    def __post_init__(self) -> None:
        if self.suite not in SUITES:
            raise ValueError(f"unsupported BEHAVIOR suite: {self.suite}")
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("BEHAVIOR tasks must be unique and non-empty")
        unknown = sorted(set(self.tasks) - set(TASK_NAMES))
        if unknown:
            raise ValueError(f"unknown BEHAVIOR tasks: {', '.join(unknown)}")
        if not 1 <= self.instances_per_task <= INSTANCES_PER_TASK:
            raise ValueError(
                f"BEHAVIOR instances per task must be in [1, {INSTANCES_PER_TASK}] "
                "(instance index i is public test instance 301 + i)"
            )
        if self.cpu_threads < 1:
            raise ValueError("BEHAVIOR cpu_threads must be positive")
        if self.kit_cpu_threads < 1:
            raise ValueError("BEHAVIOR kit_cpu_threads must be positive")
        if self.physx_threads < 1:
            raise ValueError("BEHAVIOR physx_threads must be positive")
        if not 1 <= self.envs_per_worker <= INSTANCES_PER_TASK:
            raise ValueError(f"BEHAVIOR envs_per_worker must be in [1, {INSTANCES_PER_TASK}]")
        if not 1 <= self.instances_per_worker <= INSTANCES_PER_TASK:
            raise ValueError(f"BEHAVIOR instances_per_worker must be in [1, {INSTANCES_PER_TASK}]")

    @property
    def formal(self) -> bool:
        """Only all 100 tasks with instance indices 0-9 are the suite's full evaluation."""

        return self.tasks == TASK_NAMES and self.instances_per_task == INSTANCES_PER_TASK


def _split_task_batches(
    instances_per_task: int,
    envs_per_worker: int,
    instances_per_worker: int,
) -> list[tuple[list[int], int]]:
    """Partition ``range(instances_per_task)`` into ``(indices, num_envs)`` work items.

    Every emitted work item satisfies ``len(indices) % num_envs == 0`` so ``BatchedEvaluator``
    never allocates idle environments, while reusing one simulator load across up to
    ``max(envs_per_worker, instances_per_worker)`` instances of the same task.
    """

    all_indices = list(range(instances_per_task))
    if instances_per_task == 1 or (envs_per_worker == 1 and instances_per_worker == 1):
        return [([idx], 1) for idx in all_indices]

    epw = min(envs_per_worker, instances_per_task)
    ipw = max(instances_per_worker, epw)
    # Round ipw down to a multiple of epw when larger than epw so full items run evenly sized batches.
    full_item_size = (ipw // epw) * epw if ipw >= epw else epw

    batches: list[tuple[list[int], int]] = []
    pos = 0
    while pos < instances_per_task:
        chunk = all_indices[pos : pos + full_item_size]
        pos += len(chunk)
        full_count = (len(chunk) // epw) * epw
        if full_count > 0:
            batches.append((chunk[:full_count], epw))
        rem = chunk[full_count:]
        if rem:
            batches.append((rem, len(rem)))
    return batches


def _order_tasks_for_cache_and_balance(tasks: Sequence[str]) -> list[str]:
    """Order tasks with a two-scene rolling heavy/light frontier.

    Keeping at most two active scenes preserves per-scene RTX texture cache reuse and bounded disk
    usage while allowing two scenes to build cold caches in parallel, pairing heavy and light scenes
    to reduce peak VRAM concurrency, and pulling long tasks of secondary scenes away from the tail.
    """

    by_scene: dict[str, deque[str]] = {}
    scene_steps: dict[str, int] = {}
    for task in sorted(tasks, key=lambda t: (-MAX_STEPS[t], TASK_IDS[t])):
        scene = TASK_SCENES[task]
        by_scene.setdefault(scene, deque()).append(task)
        scene_steps[scene] = scene_steps.get(scene, 0) + MAX_STEPS[task]

    ordered_scenes = deque(sorted(by_scene, key=lambda s: (-scene_steps[s], s)))
    if len(ordered_scenes) <= 1:
        return [task for scene in ordered_scenes for task in by_scene[scene]]

    heavy = by_scene[ordered_scenes.popleft()]
    light = by_scene[ordered_scenes.pop()]
    result: list[str] = []
    while heavy or light:
        if heavy:
            result.append(heavy.popleft())
            if not heavy and ordered_scenes:
                heavy = by_scene[ordered_scenes.popleft()]
        if light:
            result.append(light.popleft())
            if not light and ordered_scenes:
                light = by_scene[ordered_scenes.pop()]
    return result


class BehaviorBenchmarkAdapter:
    """Run the BEHAVIOR Challenge 2026 public-test protocol against an SDK Policy."""

    def __init__(self, config: BehaviorRuntimeConfig) -> None:
        self.config = config
        self.texture_cache_dirs: set[Path] = set()

    def work_items(self) -> Sequence[WorkItem]:
        tasks = _order_tasks_for_cache_and_balance(self.config.tasks)
        items: list[WorkItem] = []
        for task in tasks:
            batches = _split_task_batches(
                self.config.instances_per_task,
                self.config.envs_per_worker,
                self.config.instances_per_worker,
            )
            for indices, num_envs in batches:
                if len(indices) == 1 and num_envs == 1:
                    idx = indices[0]
                    items.append(
                        WorkItem(
                            ordinal=len(items),
                            item_id=episode_id_for(task, idx),
                            group_id=task,
                            payload={"task": task, "instance_index": idx},
                            expected_results=1,
                        )
                    )
                else:
                    items.append(
                        WorkItem(
                            ordinal=len(items),
                            item_id=f"{task}__i{indices[0]}-{indices[-1]}",
                            group_id=task,
                            payload={"task": task, "instance_indices": indices, "num_envs": num_envs},
                            expected_results=len(indices),
                        )
                    )
        return items

    def worker_process(self, context: WorkerContext) -> ProcessSpec:
        threads = str(self.config.cpu_threads)
        texture_cache_dir = context.output_dir / "texture-cache"
        self.texture_cache_dirs.add(texture_cache_dir)
        command = (
            str(self.config.python),
            "-m",
            "roboscope_kit.runtime.benchmarks.behavior.worker",
            "--worker-id",
            str(context.worker_id),
            "--policy-socket",
            str(context.replica_socket),
            "--suite",
            self.config.suite,
            "--queue-dir",
            str(context.queue_dir),
            "--worker-state-dir",
            str(context.state_dir),
            "--output-dir",
            str(context.output_dir / "behavior"),
            "--texture-cache-dir",
            str(texture_cache_dir),
            "--kit-cpu-threads",
            str(self.config.kit_cpu_threads),
            "--physx-threads",
            str(self.config.physx_threads),
            "--torch-threads",
            threads,
        )
        if self.config.write_video:
            command += ("--write-video",)
        if not self.config.isaac_opt:
            command += ("--no-isaac-opt",)
        return ProcessSpec(
            command=command,
            env={
                "PYTHONPATH": ":".join((str(kit_import_root()), os.environ.get("PYTHONPATH", ""))),
                "OMNIGIBSON_DATA_PATH": str(self.config.data_path),
                "OMNI_KIT_ACCEPT_EULA": "YES",
                "OMNIGIBSON_ENABLE_TILED_RENDERING": "0",
                "CUDA_VISIBLE_DEVICES": context.gpu_device,
                "OMP_NUM_THREADS": threads,
                "MKL_NUM_THREADS": threads,
                "OPENBLAS_NUM_THREADS": threads,
                "PYTHONHASHSEED": str(PYTHON_HASH_SEED),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )

    def close(self) -> None:
        """Remove the scene texture caches once the pass's workers have stopped (see the worker)."""

        for path in self.texture_cache_dirs:
            shutil.rmtree(path, ignore_errors=True)

    def aggregate(self, results: Sequence[WorkResult]) -> dict[str, Any]:
        per_task = self._collect(results)
        rows = [self._row(task, per_task.get(task, [])) for task in self.config.tasks]
        missing = [row["task"] for row in rows if row["episodes"] != self.config.instances_per_task]
        if self.config.formal and missing:
            raise RuntimeError(f"BEHAVIOR formal result is incomplete: {', '.join(missing)}")
        return {
            "metric": "q_score",
            "formal": self.config.formal,
            "tasks": rows,
            "mean_q_score": sum(row["mean_q_score"] for row in rows) / len(rows),
            "mean_success_rate": sum(row["success_rate"] for row in rows) / len(rows),
            "diagnostics": {task: self._diagnostics(per_task.get(task, [])) for task in self.config.tasks},
        }

    def aggregate_partial(self, results: Sequence[WorkResult]) -> dict[str, Any]:
        """Keep episode identities for result-only merging; no shard is a formal result."""

        per_task = self._collect(results)
        return {
            "partial": True,
            "formal": False,
            "tasks": [self._row(task, per_task.get(task, [])) for task in self.config.tasks],
            "episodes": [
                {
                    "task": task,
                    "instance_id": int(record.metadata["instance_id"]),
                    "success": record.success,
                    "q_score": float(record.metadata["q_score"]),
                    "steps": record.steps,
                }
                for task in self.config.tasks
                for record in per_task.get(task, [])
            ],
        }

    @staticmethod
    def _row(task: str, records: list) -> dict[str, Any]:
        episodes = len(records)
        successes = sum(record.success for record in records)
        q_sum = sum(float(record.metadata["q_score"]) for record in records)
        return {
            "task": task,
            "task_id": TASK_IDS[task],
            "episodes": episodes,
            "successes": successes,
            "success_rate": successes / episodes if episodes else 0.0,
            "score_sum": q_sum,
            "mean_q_score": q_sum / episodes if episodes else 0.0,
        }

    @staticmethod
    def _diagnostics(records: list) -> dict[str, Any]:
        terminations = dict.fromkeys(TERMINATIONS, 0)
        for record in records:
            terminations[str(record.metadata["termination"])] += 1
        return {
            "actions": sum(record.steps for record in records),
            "terminations": terminations,
            "scene_load_s": sum(float(record.metadata["scene_load_s"]) for record in records),
            "inference_wait_s": sum(float(record.metadata["inference_wait_s"]) for record in records),
            "observation_s": sum(float(record.metadata["observation_s"]) for record in records),
        }

    def _collect(self, results: Sequence[WorkResult]) -> dict[str, list]:
        per_task: dict[str, list] = {}
        env_wrapper = SUITE_OBSERVATIONS[self.config.suite].env_wrapper
        seen: set[str] = set()
        for result in results:
            if result.group_id not in self.config.tasks:
                raise RuntimeError(f"unexpected BEHAVIOR task result {result.group_id!r}")
            for record in result.records:
                task = record.metadata.get("task")
                index = int(record.metadata["instance_index"])
                if task != result.group_id or not 0 <= index < self.config.instances_per_task:
                    raise RuntimeError(f"BEHAVIOR record {record.record_id} is outside the work manifest")
                if (
                    record.record_id != episode_id_for(task, index)
                    or int(record.metadata["instance_id"]) != instance_id(index)
                    or record.record_id in seen
                ):
                    raise RuntimeError(f"duplicate or malformed BEHAVIOR record {record.record_id}")
                if (
                    record.metadata.get("protocol") != PROTOCOL_VERSION
                    or record.metadata.get("behavior_1k_commit") != BEHAVIOR_1K_COMMIT
                    or record.metadata.get("python_hash_seed") != PYTHON_HASH_SEED
                    or int(record.metadata.get("max_steps", -1)) != MAX_STEPS[task]
                    or record.metadata.get("suite") != self.config.suite
                    or record.metadata.get("env_wrapper") != env_wrapper
                ):
                    raise RuntimeError(
                        f"BEHAVIOR record {record.record_id} has an unexpected execution contract"
                    )
                if not 1 <= record.steps <= MAX_STEPS[task] + 1:
                    raise RuntimeError(f"BEHAVIOR record {record.record_id} has invalid steps {record.steps}")
                termination = record.metadata.get("termination")
                if termination not in TERMINATIONS or record.success != (termination == "success"):
                    raise RuntimeError(f"BEHAVIOR record {record.record_id} has inconsistent termination")
                if termination == "max_steps" and record.steps != MAX_STEPS[task] + 1:
                    raise RuntimeError(f"BEHAVIOR record {record.record_id} hit max_steps early")
                q_score = float(record.metadata["q_score"])
                if (
                    not math.isfinite(q_score)
                    or not 0.0 <= q_score <= 1.0
                    or (record.success and q_score != 1.0)
                ):
                    raise RuntimeError(f"BEHAVIOR record {record.record_id} has invalid Q score {q_score}")
                seen.add(record.record_id)
                per_task.setdefault(task, []).append(record)
        return per_task

    def metadata(self) -> dict[str, Any]:
        observation = SUITE_OBSERVATIONS[self.config.suite]
        return {
            "adapter": type(self).__name__,
            "benchmark": "behavior",
            "suite": self.config.suite,
            "protocol": PROTOCOL_VERSION,
            "behavior_1k_commit": BEHAVIOR_1K_COMMIT,
            "python_hash_seed": PYTHON_HASH_SEED,
            "eval_seed": EVAL_SEED,
            "metric": "q_score",
            "full_profile": self.config.formal,
            "tasks": [
                {"task": task, "task_id": TASK_IDS[task], "max_steps": MAX_STEPS[task]}
                for task in self.config.tasks
            ],
            "instances_per_task": self.config.instances_per_task,
            "instance_ids": [instance_id(index) for index in range(self.config.instances_per_task)],
            "rollout_id": ROLLOUT_ID,
            "mode": "public_test",
            "robot": ROBOT,
            "env_wrapper": observation.env_wrapper,
            "observes_depth": observation.depth,
            "cameras": [
                {"role": role, "sensor": sensor, "resolution": list(observation.resolution[role])}
                for role, sensor in CAMERAS
            ],
            "control_hz": CONTROL_HZ,
            "eval_timeout_multiplier": EVAL_TIMEOUT_MULTIPLIER,
            "action_dim": ACTION_DIM,
            "action_representation": ACTION_REPRESENTATION,
            "write_video": self.config.write_video,
            "isaac_opt": self.config.isaac_opt,
            "envs_per_worker": self.config.envs_per_worker,
            "instances_per_worker": self.config.instances_per_worker,
        }


def complete_merged_result(official: dict[str, Any], partials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Finish the per-task table ``shard_reduce`` summed from BEHAVIOR shard partials."""

    episodes = [episode for partial in partials for episode in partial.get("episodes", [])]
    identities = [(episode["task"], int(episode["instance_id"])) for episode in episodes]
    if len(identities) != len(set(identities)):
        raise ValueError("BEHAVIOR shards report the same episode more than once")
    rows = official["tasks"]
    for row in rows:
        counted = sum(task == row["task"] for task, _ in identities)
        if counted != row["episodes"]:
            raise ValueError(
                f"BEHAVIOR shards list {counted} episodes of {row['task']}, not {row['episodes']}"
            )
        row["mean_q_score"] = row["score_sum"] / row["episodes"] if row["episodes"] else 0.0
    official.update(
        {
            "metric": "q_score",
            "formal": sorted(row["task"] for row in rows) == sorted(TASK_NAMES)
            and all(row["episodes"] == INSTANCES_PER_TASK for row in rows),
            "mean_q_score": sum(row["mean_q_score"] for row in rows) / len(rows),
            "mean_success_rate": sum(row["success_rate"] for row in rows) / len(rows),
            "episodes": sorted(episodes, key=lambda episode: (episode["task"], int(episode["instance_id"]))),
        }
    )
    return official


__all__ = ["BehaviorBenchmarkAdapter", "BehaviorRuntimeConfig", "complete_merged_result"]
