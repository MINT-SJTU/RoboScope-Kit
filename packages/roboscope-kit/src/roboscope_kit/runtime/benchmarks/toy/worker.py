# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Persistent toy ``reach`` worker using an SDK Policy replica."""

from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import numpy as np

from roboscope_kit import EpisodeContext, Observation
from roboscope_kit.client import PolicyClient
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkItem, WorkResult

from .tasks import (
    ACTION_DIM,
    INSTRUCTION,
    PROTOCOL_VERSION,
    SUCCESS_CRITERION,
    TASKS_BY_NAME,
    ReachEnv,
    ToyTask,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--policy-socket", type=Path, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--queue-dir", type=Path, required=True)
    parser.add_argument("--worker-state-dir", type=Path, required=True)
    parser.add_argument("--poll-interval", type=float, default=0.05)
    return parser.parse_args()


def build_observation(env: ReachEnv, episode_id: str, step: int) -> Observation:
    return Observation(
        episode_id=episode_id,
        step=step,
        timestamp_s=time.time(),
        features={
            "images.primary": env.render(),
            "state.proprioception": env.position.copy(),
            "state.target": env.target.copy(),
            "language.instruction": INSTRUCTION,
        },
    )


def run_episode(client: PolicyClient, task: ToyTask, seed: int) -> tuple[EvaluationRecord, float]:
    episode_id = f"{task.name}-seed-{seed:04d}"
    env = ReachEnv(task)
    env.reset(seed)
    start = env.position.tolist()
    client.reset(
        EpisodeContext(
            episode_id=episode_id,
            task_id=task.name,
            metadata={"protocol": PROTOCOL_VERSION, "seed": seed, "horizon": task.horizon},
        )
    )
    started = time.perf_counter()
    inference_wait_s = 0.0
    actions = np.empty((0, ACTION_DIM), dtype=np.float32)
    success = False
    steps = 0
    try:
        for step in range(task.horizon):
            if not actions.size:
                requested = time.perf_counter()
                chunk = np.asarray(client.act(build_observation(env, episode_id, step)).actions)
                inference_wait_s += time.perf_counter() - requested
                if chunk.ndim == 1:
                    chunk = chunk.reshape(1, -1)
                if chunk.ndim != 2 or chunk.shape[0] == 0 or chunk.shape[1] != ACTION_DIM:
                    raise RuntimeError(
                        f"toy Policy action shape is {chunk.shape}, expected (N, {ACTION_DIM})"
                    )
                actions = chunk
            success = env.step(actions[0])
            actions = actions[1:]
            steps = step + 1
            if success:
                break
    except BaseException:
        # Keep the Policy's own error: a failed Policy also refuses end_episode.
        with contextlib.suppress(Exception):
            client.end_episode(episode_id)
        raise
    client.end_episode(episode_id)
    record = EvaluationRecord(
        record_id=episode_id,
        success=success,
        steps=steps,
        elapsed_s=time.perf_counter() - started,
        metadata={
            "task": task.name,
            "seed": seed,
            "start": start,
            "target": env.target.tolist(),
            "horizon": task.horizon,
            "protocol": PROTOCOL_VERSION,
            "success_criterion": SUCCESS_CRITERION,
        },
    )
    return record, inference_wait_s


def main() -> None:
    args = parse_args()
    if args.worker_id < 0 or args.poll_interval <= 0:
        raise ValueError("toy worker numeric arguments must be positive")

    def evaluate(item: WorkItem, client: PolicyClient) -> WorkResult:
        task = TASKS_BY_NAME[str(item.payload["task"])]
        started = time.perf_counter()
        records = []
        inference_wait_s = 0.0
        for seed in item.payload["seeds"]:
            record, wait = run_episode(client, task, int(seed))
            records.append(record)
            inference_wait_s += wait
        return WorkResult(
            item_id=item.item_id,
            group_id=item.group_id,
            worker_id=args.worker_id,
            records=tuple(records),
            metadata={
                "suite": args.suite,
                "task": task.name,
                "elapsed_s": time.perf_counter() - started,
                "inference_wait_s": inference_wait_s,
            },
        )

    with PolicyClient(args.policy_socket) as client:
        WorkerLoop(
            worker_id=args.worker_id,
            queue_dir=args.queue_dir,
            state_dir=args.worker_state_dir,
            poll_interval_s=args.poll_interval,
        ).run(lambda item: evaluate(item, client))


if __name__ == "__main__":
    main()
