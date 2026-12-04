#!/usr/bin/env python3
"""Populate every RoboTwin task cache to the formal evaluation episode count."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parents[2]
SDK_SOURCE = KIT_ROOT / "packages/roboscope-kit/src"
ROBOTWIN_SOURCE = SDK_SOURCE / "roboscope_kit/runtime/benchmarks/robotwin"


def load_robotwin_tasks() -> tuple[str, ...]:
    module = ast.parse((ROBOTWIN_SOURCE / "adapter.py").read_text(encoding="utf-8"))
    for node in module.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "ROBOTWIN_ALL_TASKS"
            for target in node.targets
        ):
            return tuple(ast.literal_eval(node.value))
    raise RuntimeError("ROBOTWIN_ALL_TASKS is missing from the RoboTwin adapter")


def load_seed_cache_validator():
    module_path = ROBOTWIN_SOURCE / "seed_cache.py"
    spec = importlib.util.spec_from_file_location("roboscope_robotwin_seed_cache", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load RoboTwin seed cache validator: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_seed_cache


ROBOTWIN_ALL_TASKS = load_robotwin_tasks()
validate_seed_cache = load_seed_cache_validator()


# Upstream RoboTwin script/eval_policy.py:160 starts at st_seed = 100000 * (1 + seed)
# (100000 for seed=0); training demonstration collection starts at 0.
DEFAULT_SEED_START = 100000
DEFAULT_MAX_CANDIDATE_FACTOR = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--target-valid", type=int, default=100)
    parser.add_argument("--gpu-count", type=int, required=True)
    parser.add_argument("--max-workers", type=int, default=32)
    parser.add_argument("--seed-batch-size", type=int, default=256)
    parser.add_argument(
        "--seed-start",
        type=int,
        default=DEFAULT_SEED_START,
        help="first candidate seed of every task (default: %(default)s, matching upstream "
        "eval_policy.py for seed=0); existing partial caches must have all seeds >= --seed-start",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=0,
        help="maximum candidate seeds to test per task (default: 0, meaning "
        "max(target_valid * 50, seed_batch_size))",
    )
    parser.add_argument("--tasks", nargs="*")
    return parser.parse_args()


def load_existing(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("rb") as handle:
        entries = pickle.load(handle)
    if not isinstance(entries, list):
        raise RuntimeError(f"RoboTwin seed cache must contain a list: {path}")
    return entries


def existing_seeds(entries: list[dict]) -> list[int]:
    seeds = [entry.get("seed") for entry in entries if isinstance(entry, dict)]
    return [seed for seed in seeds if type(seed) is int]


def validate_existing_seeds(entries: list[dict], seed_start: int, path: Path) -> None:
    seeds = existing_seeds(entries)
    if seeds and min(seeds) < seed_start:
        raise ValueError(
            f"existing RoboTwin seed cache {path} contains seed {min(seeds)} < --seed-start "
            f"{seed_start}; remove it or scan into a clean directory"
        )


def next_seed(entries: list[dict], seed_start: int) -> int:
    valid_seeds = existing_seeds(entries)
    if valid_seeds and min(valid_seeds) < seed_start:
        raise ValueError(f"existing seed {min(valid_seeds)} precedes --seed-start {seed_start}")
    return max(max(valid_seeds, default=-1) + 1, seed_start)


def scanner_command(
    args: argparse.Namespace,
    task: str,
    seed_start: int,
    worker_index: int,
    seed_count: int | None = None,
    *,
    init_stagger_s: int | None = None,
) -> list[str]:
    if init_stagger_s is None:
        init_stagger_s = (worker_index // args.gpu_count) * 5 if worker_index < args.max_workers else 0
    return [
        sys.executable,
        str(Path(__file__).with_name("roboscope_robotwin_seed_scan.py")),
        "--robotwin-dir",
        str(args.robotwin_dir),
        "--task",
        task,
        "--task-config",
        args.task_config,
        "--out-dir",
        str(args.cache_dir),
        "--seed-start",
        str(seed_start),
        "--seed-count",
        str(args.seed_batch_size if seed_count is None else seed_count),
        "--max-valid",
        str(args.target_valid),
        "--instruction-seed-limit",
        str(args.target_valid),
        "--cpu-threads",
        "1",
        "--init-stagger-s",
        str(init_stagger_s),
    ]


def prepare_task(args: argparse.Namespace, task: str, worker_index: int) -> str:
    cache_path = args.cache_dir / args.task_config / f"{task}.pkl"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(worker_index % args.gpu_count)}
    entries = load_existing(cache_path)
    validate_existing_seeds(entries, args.seed_start, cache_path)
    cursor = next_seed(entries, args.seed_start)
    max_candidates = args.max_candidates or max(
        args.target_valid * DEFAULT_MAX_CANDIDATE_FACTOR,
        args.seed_batch_size,
    )
    scanned = 0
    while len(entries) < args.target_valid:
        remaining = max_candidates - scanned
        if remaining <= 0:
            raise RuntimeError(
                f"RoboTwin Scanner tested {scanned} candidates without finding "
                f"{args.target_valid} valid seeds for {args.task_config}/{task} "
                f"(found {len(entries)})"
            )
        batch_size = min(args.seed_batch_size, remaining)
        stagger_s = (
            (worker_index // args.gpu_count) * 5
            if worker_index < args.max_workers and scanned == 0
            else 0
        )
        subprocess.run(
            scanner_command(
                args,
                task,
                cursor,
                worker_index,
                seed_count=batch_size,
                init_stagger_s=stagger_s,
            ),
            env=env,
            check=True,
        )
        cursor += batch_size
        scanned += batch_size
        entries = load_existing(cache_path)
    validate_seed_cache(cache_path, args.target_valid)
    return f"{args.task_config}/{task}: {len(entries)}"


def validate_args(args: argparse.Namespace) -> tuple[str, ...]:
    if args.target_valid < 1 or args.gpu_count < 1 or args.max_workers < 1 or args.seed_batch_size < 1:
        raise ValueError("target-valid, gpu-count, max-workers, and seed-batch-size must be positive")
    if args.seed_start < 0:
        raise ValueError("seed-start must not be negative")
    if args.max_candidates < 0:
        raise ValueError("max-candidates must not be negative")
    tasks = tuple(args.tasks or ROBOTWIN_ALL_TASKS)
    unknown = sorted(set(tasks) - set(ROBOTWIN_ALL_TASKS))
    if not tasks or unknown or len(tasks) != len(set(tasks)):
        raise ValueError(f"invalid RoboTwin tasks: {', '.join(unknown)}")
    return tasks


def main() -> int:
    args = parse_args()
    tasks = validate_args(args)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=min(args.max_workers, len(tasks))) as executor:
        futures = {
            executor.submit(prepare_task, args, task, index): task
            for index, task in enumerate(tasks)
        }
        for future in as_completed(futures):
            print(future.result(), flush=True)
    print(
        f"RoboTwin seed cache ready: suite={args.task_config} tasks={len(tasks)} "
        f"episodes_per_task={args.target_valid}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
