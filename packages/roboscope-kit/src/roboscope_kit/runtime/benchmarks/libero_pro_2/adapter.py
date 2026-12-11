# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""LIBERO-Pro2.0 work manifest and SDK-native evaluator process adapter."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roboscope_kit.protocol import ENCODINGS
from roboscope_kit.runtime.benchmark import ProcessSpec, WorkerContext, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
from roboscope_kit.runtime.benchmark.video import VIDEOS_DIR, validate_video_options
from roboscope_kit.runtime.benchmarks.libero.adapter import write_libero_config

from .protocol import (
    EPISODES_PER_INSTANCE,
    FIRST_SEED,
    INIT_STATE_ID,
    MAX_STEPS,
    PROTOCOL_VERSION,
    Instance,
    suite_instances,
)

GROUPS = ("base", "static", "dynamic")


def group_summary(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Instances, episodes and successes of the base, static and dynamic groups.

    The rate is pooled over the group's episodes; the LIBERO-Pro2.0 paper instead averages the success
    rates of suite-perturbation entries.
    """
    groups = {}
    for group in GROUPS:
        members = [row for row in rows if row["group"] == group]
        episodes = sum(row["episodes"] for row in members)
        successes = sum(row["successes"] for row in members)
        groups[group] = {
            "instances": len(members),
            "episodes": episodes,
            "successes": successes,
            "success_rate": successes / episodes if episodes else 0.0,
        }
    return groups


@dataclass(frozen=True)
class LiberoPro2RuntimeConfig:
    python: Path
    simulator_root: Path
    task_manifest: Path
    libero_config_path: Path
    suite: str
    num_trials: int
    instances: tuple[str, ...] | None = None
    render_backend: str = "egl"
    video_mode: str = "none"
    max_videos: int | None = None
    trace: bool = False
    cpu_threads: int = 1
    policy_encoding: str = "json"

    def __post_init__(self) -> None:
        if self.suite not in MAX_STEPS:
            raise ValueError(f"unsupported LIBERO-Pro2.0 suite: {self.suite}")
        if not 1 <= self.num_trials <= EPISODES_PER_INSTANCE:
            raise ValueError(f"LIBERO-Pro2.0 runs 1 to {EPISODES_PER_INSTANCE} episodes per instance")
        if self.instances is not None:
            known = {instance.key for instance in suite_instances(self.suite)}
            unknown = sorted(set(self.instances) - known)
            if unknown or len(set(self.instances)) != len(self.instances) or not self.instances:
                raise ValueError(f"invalid LIBERO-Pro2.0 {self.suite} instances: {unknown or self.instances}")
        if self.render_backend not in {"egl", "osmesa"}:
            raise ValueError(f"unsupported LIBERO-Pro2.0 render backend: {self.render_backend}")
        if type(self.trace) is not bool:
            raise ValueError("LIBERO-Pro2.0 trace must be a boolean")
        if self.cpu_threads < 1:
            raise ValueError("LIBERO-Pro2.0 cpu_threads must be positive")
        if self.policy_encoding not in ENCODINGS:
            raise ValueError(f"LIBERO-Pro2.0 policy_encoding must be one of {ENCODINGS}")
        validate_video_options(self.video_mode, self.max_videos)


class LiberoPro2BenchmarkAdapter:
    """Run the held-out LIBERO-Pro2.0 test split of one LIBERO suite against an SDK Policy process."""

    def __init__(self, config: LiberoPro2RuntimeConfig) -> None:
        self.config = config
        selected = None if config.instances is None else set(config.instances)
        self.instances: tuple[Instance, ...] = tuple(
            instance
            for instance in suite_instances(config.suite)
            if selected is None or instance.key in selected
        )

    def work_items(self) -> Sequence[WorkItem]:
        # One episode per item: every episode builds its own environment, so items are independent and
        # the queue balances across Workers by episode.
        items = []
        for episode_index in range(self.config.num_trials):
            for instance in self.instances:
                items.append(
                    WorkItem(
                        ordinal=len(items),
                        item_id=f"{instance.key}-episode-{episode_index:04d}",
                        group_id=instance.key,
                        payload={"instance": instance.key, "start_episode": episode_index, "num_trials": 1},
                        expected_results=1,
                    )
                )
        return items

    def worker_process(self, context: WorkerContext) -> ProcessSpec:
        runtime_config_path = context.state_dir / "libero-config" / self.config.libero_config_path.name
        write_libero_config(runtime_config_path, self.config.simulator_root)
        command = (
            str(self.config.python),
            "-m",
            "roboscope_kit.runtime.benchmarks.libero_pro_2.worker",
            "--worker-id",
            str(context.worker_id),
            "--policy-socket",
            str(context.replica_socket),
            "--suite",
            self.config.suite,
            "--task-manifest",
            str(self.config.task_manifest),
            "--action-representation",
            context.execution_contract.action_representation,
            "--queue-dir",
            str(context.queue_dir),
            "--worker-state-dir",
            str(context.state_dir),
        )
        if self.config.video_mode != "none":
            command += (
                "--video-mode",
                self.config.video_mode,
                "--video-dir",
                str(context.output_dir / VIDEOS_DIR),
            )
            if self.config.max_videos is not None:
                command += ("--max-videos", str(self.config.max_videos))
        if self.config.trace:
            command += ("--trace-dir", str(context.output_dir / "trace"))
        threads = str(self.config.cpu_threads)
        env = {
            "PYTHONPATH": ":".join(
                (str(self.config.simulator_root), str(kit_import_root()), os.environ.get("PYTHONPATH", ""))
            ),
            "LIBERO_CONFIG_PATH": str(runtime_config_path.parent),
            "MUJOCO_GL": self.config.render_backend,
            "PYOPENGL_PLATFORM": self.config.render_backend,
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "PYTHONDONTWRITEBYTECODE": "1",
            "ROBOSCOPE_POLICY_ENCODING": self.config.policy_encoding,
        }
        if self.config.render_backend == "egl":
            env["CUDA_VISIBLE_DEVICES"] = context.gpu_device
        return ProcessSpec(command=command, env=env)

    def aggregate(self, results: Sequence[WorkResult]) -> dict[str, Any]:
        rows: dict[str, dict[str, Any]] = {
            instance.key: {
                "task": instance.key,
                "task_id": instance.task_id,
                "case_id": instance.case_id,
                "group": instance.group,
                "task_description": "",
                "episodes": 0,
                "successes": 0,
            }
            for instance in self.instances
        }
        inference_wait_s = 0.0
        episode_elapsed_s = 0.0
        for result in results:
            key = str(result.metadata["instance"])
            if key not in rows:
                raise ValueError(f"result for unknown LIBERO-Pro2.0 instance {key!r}")
            row = rows[key]
            row["task_description"] = row["task_description"] or result.metadata.get("task_description", "")
            row["episodes"] += len(result.records)
            row["successes"] += sum(record.success for record in result.records)
            inference_wait_s += float(result.metadata.get("inference_wait_s", 0.0))
            episode_elapsed_s += sum(record.elapsed_s for record in result.records)
        tasks = []
        for row in rows.values():
            if row["episodes"] > self.config.num_trials:
                raise ValueError(f"LIBERO-Pro2.0 instance {row['task']} has {row['episodes']} episodes")
            row["success_rate"] = row["successes"] / row["episodes"] if row["episodes"] else 0.0
            tasks.append(row)
        return {
            "tasks": tasks,
            "groups": group_summary(tasks),
            "runtime_metrics": {
                "inference_wait_s": inference_wait_s,
                "episode_elapsed_s": episode_elapsed_s,
                "inference_wait_ratio": inference_wait_s / max(episode_elapsed_s, 1e-9),
            },
        }

    def metadata(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "adapter": type(self).__name__,
            "benchmark": "libero_pro_2",
            "suite": self.config.suite,
            "protocol": "roboscope-policy-v1",
            "protocol_version": PROTOCOL_VERSION,
            "bound_hint": "gpu_infer",
            "instances": [instance.key for instance in self.instances],
            "episodes_per_task": self.config.num_trials,
            "first_seed": FIRST_SEED,
            "init_state_id": INIT_STATE_ID,
            "max_steps": MAX_STEPS[self.config.suite],
            "render_backend": self.config.render_backend,
            "policy_encoding": self.config.policy_encoding,
        }
        if self.config.trace:
            info["trace"] = True
        return info


__all__ = ["GROUPS", "LiberoPro2BenchmarkAdapter", "LiberoPro2RuntimeConfig", "group_summary"]
