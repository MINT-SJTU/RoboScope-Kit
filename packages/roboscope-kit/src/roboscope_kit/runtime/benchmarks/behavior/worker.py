# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""BEHAVIOR Challenge 2026 worker: evaluates public test instances using an SDK Policy replica.

The worker runs the pinned evaluator itself (BEHAVIOR-1K ``v3.9.3-post1``,
``omnigibson.eval.evaluator.BatchedEvaluator``) for one or more instances of a task:

1. headless OmniGibson without the unused viewer camera, ``seed_everything(0)``, the default R1Pro
   robot config, the suite's official observation wrapper (``RGBDFullResWrapper`` or
   ``DefaultWrapper``, see ``tasks.py``) and ``max_steps`` of 1.5x the task's mean human
   demonstration length;
2. ``BatchedEvaluator.run(instances)``: the evaluator resets each robot, loads each instance's
   stored object states and robot pose, settles physics, resets the environment, and then queries
   the policy once per control step (30 Hz) until the task succeeds, OmniGibson's task termination
   fires, or the timeout ends it (after ``max_steps + 1`` actions, see ``tasks.py``);
3. the evaluator's own metrics (``TaskMetric`` Q score, ``AgentMetric`` distance and time) and its
   per-rollout JSON are the record.

Only the policy and strictly lossless runtime optimizations differ from the native command:
- :class:`KitPolicyBridge` replays returned action chunks one action per control step while every
  step is still simulated and rendered;
- lossless Kit/PhysX/PyTorch thread budgeting, headless unused-viewport disable, empty-contact
  assisted-grasping raycast short-circuiting, skipping discarded non-query observations, and
  bit-exact Warp state kernels preserve physics and rendered frames.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import sys
import time
import traceback
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from roboscope_kit import EpisodeContext, Observation
from roboscope_kit.client import PolicyClient
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkItem, WorkResult

from .isaac_opt import (
    TEXTURE_CACHE_SETTING as TEXTURE_CACHE_SETTING,
)
from .isaac_opt import (
    configure_simulation_app,
    configure_torch_threads,
    install_assisted_grasping_shortcircuit,
    install_cuda_rgb_annotator,
    install_nonquery_obs_skip,
    install_warp_state_optimizations,
)
from .tasks import (
    ACTION_DIM,
    BEHAVIOR_1K_COMMIT,
    CAMERA_POSES_DIM,
    CAMERAS,
    EVAL_SEED,
    MAX_STEPS,
    PROPRIOCEPTION_DIM,
    PROTOCOL_VERSION,
    PYTHON_HASH_SEED,
    ROBOT_NAME,
    ROLLOUT_ID,
    SUITE_OBSERVATIONS,
    SUITES,
    TASK_IDS,
    TASK_SCENES,
    episode_id_for,
    instance_id,
    require_python_hash_seed,
)

# Actions kept in each record, from the first; enough to locate an early divergence.
RECORDED_ACTIONS = 30
# Under the cache root: the lock that serializes cache decisions, one file per process using a scene's
# cache, and a ``<scene>.ready`` marker once a scene's cache holds a complete scene load.
CACHE_LOCK = ".lock"
CACHE_HOLDERS = ".holders"
READY_SUFFIX = ".ready"
CACHE_POLL_S = 2.0
CACHE_WAIT_STAGGER_S = 10.0
CACHE_STAGGER_FILE = ".launch-stagger.json"


def process_start_time(pid: int) -> str | None:
    """The kernel start time of ``pid`` (``/proc/<pid>/stat`` field 22), or None if it is not running."""

    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()[19]


@contextlib.contextmanager
def cache_lock(root: Path) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / CACHE_LOCK, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def live_cache_holders(root: Path) -> list[dict[str, Any]]:
    """The scene caches of the running processes under ``root``; drops the entries of ended processes."""

    holders = []
    for path in (root / CACHE_HOLDERS).glob("*.json"):
        try:
            holder = json.loads(path.read_text(encoding="utf-8"))
            alive = process_start_time(int(holder["pid"])) == holder["start"]
        except (OSError, ValueError, KeyError, TypeError):
            alive = False
        if alive:
            holders.append(holder)
        else:
            path.unlink(missing_ok=True)
    return holders


def evict_texture_caches(root: Path, queue_dir: Path, keep: frozenset[str] = frozenset()) -> None:
    """Remove the caches under ``root`` that no pending or running item and no live process needs."""

    needed = set(keep) | {str(holder["scene"]) for holder in live_cache_holders(root)}
    for path in (*(queue_dir / "pending").glob("*.json"), *(queue_dir / "running").glob("*.json")):
        try:
            needed.add(TASK_SCENES[str(json.loads(path.read_text(encoding="utf-8"))["payload"]["task"])])
        except (OSError, ValueError, KeyError):
            return
    for cache in root.iterdir():
        if cache.is_dir() and not cache.name.startswith(".") and cache.name not in needed:
            (root / f"{cache.name}{READY_SUFFIX}").unlink(missing_ok=True)
            shutil.rmtree(cache, ignore_errors=True)


def claim_texture_cache(root: Path, queue_dir: Path, scene: str) -> tuple[Path, bool, float]:
    """The scene's texture cache for this process's simulator, whether it is cold, and the wait."""

    started = time.monotonic()
    while True:
        with cache_lock(root):
            evict_texture_caches(root, queue_dir, frozenset({scene}))
            cache = root / scene
            ready = (root / f"{scene}{READY_SUFFIX}").exists()
            if ready or all(holder["scene"] != scene for holder in live_cache_holders(root)):
                if not ready:
                    shutil.rmtree(cache, ignore_errors=True)
                cache.mkdir(exist_ok=True)
                holders = root / CACHE_HOLDERS
                holders.mkdir(exist_ok=True)
                pid = os.getpid()
                entry = holders / f"{pid}.json"
                partial = entry.with_suffix(".tmp")
                partial.write_text(
                    json.dumps({"pid": pid, "start": process_start_time(pid), "scene": scene}),
                    encoding="utf-8",
                )
                partial.replace(entry)
                waited = time.monotonic() - started
                stagger_delay = 0.0
                if ready and waited >= CACHE_POLL_S * 0.5 and CACHE_WAIT_STAGGER_S > 0:
                    now = time.time()
                    stagger_path = root / CACHE_STAGGER_FILE
                    last_slot = 0.0
                    try:
                        raw = json.loads(stagger_path.read_text(encoding="utf-8"))
                        last_slot = float(raw.get("next_slot", 0.0))
                    except (OSError, ValueError, TypeError, AttributeError):
                        last_slot = 0.0
                    my_slot = max(now, last_slot)
                    stagger_delay = max(0.0, my_slot - now)
                    stagger_tmp = stagger_path.with_suffix(".tmp")
                    stagger_tmp.write_text(
                        json.dumps({"next_slot": my_slot + CACHE_WAIT_STAGGER_S}), encoding="utf-8"
                    )
                    stagger_tmp.replace(stagger_path)
                break
        time.sleep(CACHE_POLL_S)
    if stagger_delay > 0.0:
        time.sleep(stagger_delay)
    return cache, not ready, time.monotonic() - started


def mark_texture_cache_ready(root: Path, scene: str) -> None:
    """Record that the scene's shared cache holds a complete scene load; later simulators share it."""

    with cache_lock(root):
        (root / f"{scene}{READY_SUFFIX}").touch()


def release_texture_caches(root: Path, queue_dir: Path) -> None:
    """Remove the caches nothing needs any more, after this worker's item has ended."""

    with cache_lock(root):
        evict_texture_caches(root, queue_dir)


def use_texture_cache(cache: Path) -> None:
    """Launch the simulator application with ``cache`` as its RTX texture cache directory."""

    configure_simulation_app(
        cache,
        kit_cpu_threads=None,
        physx_threads=None,
        disable_viewport_updates=False,
        unpaced_render_loop=False,
        compact_headless_window=False,
        trim_headless_kit=False,
        compact_rtx_vram=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--policy-socket", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--queue-dir", type=Path, required=True)
    parser.add_argument("--worker-state-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--texture-cache-dir", type=Path, required=True)
    parser.add_argument("--write-video", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=0.05)
    parser.add_argument("--kit-cpu-threads", type=int, default=3)
    parser.add_argument("--physx-threads", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--no-isaac-opt", action="store_true")
    return parser.parse_args()


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def observation_keys(suite: str) -> dict[str, str]:
    """Flattened evaluator observation key behind each SDK feature of ``suite``."""

    keys = {}
    for role, sensor in CAMERAS:
        keys[f"images.{role}"] = f"{ROBOT_NAME}::{sensor}::rgb"
        if SUITE_OBSERVATIONS[suite].depth:
            keys[f"state.{role}_depth"] = f"{ROBOT_NAME}::{sensor}::depth_linear"
    keys["state.proprioception"] = f"{ROBOT_NAME}::proprio"
    keys["state.camera_poses"] = f"{ROBOT_NAME}::cam_rel_poses"
    keys["state.task_id"] = "task_id"
    return keys


def build_observation(
    batched: dict[str, Any],
    suite: str,
    episode_id: str,
    step: int,
    *,
    env_idx: int = 0,
    expected_batch_size: int | None = None,
) -> Observation:
    """SDK observation of environment ``env_idx`` in an evaluator batch."""

    resolution = SUITE_OBSERVATIONS[suite].resolution
    features: dict[str, Any] = {}
    for feature, key in observation_keys(suite).items():
        if key not in batched:
            raise RuntimeError(f"BEHAVIOR evaluator observation lacks {key}")
        value = _numpy(batched[key])
        if expected_batch_size is not None and value.shape[0] != expected_batch_size:
            raise RuntimeError(
                f"BEHAVIOR evaluator batch of {key} has {value.shape[0]} environments, "
                f"expected {expected_batch_size}"
            )
        if not 0 <= env_idx < value.shape[0]:
            raise RuntimeError(
                f"BEHAVIOR env_idx {env_idx} is out of range for batch size {value.shape[0]} on {key}"
            )
        value = value[env_idx]
        if feature.startswith("images."):
            if value.ndim != 3 or value.shape[-1] not in (3, 4) or value.dtype != np.uint8:
                raise RuntimeError(f"BEHAVIOR {key} is {value.dtype} {value.shape}, expected uint8 RGB(A)")
            value = np.ascontiguousarray(value[..., :3])
        elif feature == "state.task_id":
            value = value.astype(np.int64).reshape(1)
        else:
            value = np.ascontiguousarray(value, dtype=np.float32)
        features[feature] = value
    for role, _ in CAMERAS:
        shapes = {features[f"images.{role}"].shape[:2]}
        if f"state.{role}_depth" in features:
            shapes.add(features[f"state.{role}_depth"].shape)
        if shapes != {resolution[role]}:
            raise RuntimeError(f"BEHAVIOR {role} camera rendered {shapes}, expected {resolution[role]}")
    if features["state.proprioception"].shape != (PROPRIOCEPTION_DIM,):
        raise RuntimeError(f"BEHAVIOR proprioception has shape {features['state.proprioception'].shape}")
    if features["state.camera_poses"].shape != (CAMERA_POSES_DIM,):
        raise RuntimeError(f"BEHAVIOR camera poses have shape {features['state.camera_poses'].shape}")
    return Observation(episode_id=episode_id, step=step, timestamp_s=time.time(), features=features)


class KitPolicyBridge:
    """The evaluator's policy object, backed by an SDK Policy replica (supports ``num_envs >= 1``).

    ``BatchedEvaluator`` calls ``reset()`` once after loading a batch and ``forward(obs=...)``
    once per control step with a batch of ``num_envs`` environments. Each active environment asks
    the replica for an action chunk when its local buffer empties, and replays buffered actions one
    per control step. Finished environments receive zero actions without further policy queries.
    """

    def __init__(self, client: PolicyClient, suite: str, num_envs: int = 1) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        self.client = client
        self.suite = suite
        self.num_envs = num_envs
        self.contexts: list[EpisodeContext | None] = [None] * num_envs
        self.eval_states: Sequence[Any] | None = None
        self.steps: list[int] = [0] * num_envs
        self.queries_per_env: list[int] = [0] * num_envs
        self.pending_per_env: list[list[np.ndarray]] = [[] for _ in range(num_envs)]
        self.inference_wait_per_env: list[float] = [0.0] * num_envs
        self.observation_per_env: list[float] = [0.0] * num_envs
        self.actions_per_env: list[list[list[float]]] = [[] for _ in range(num_envs)]
        self.skip_next_observation: bool = False

    # Backward-compatible single-env accessors.
    @property
    def context(self) -> EpisodeContext | None:
        return self.contexts[0]

    @property
    def step(self) -> int:
        return self.steps[0]

    @property
    def queries(self) -> int:
        return self.queries_per_env[0]

    @property
    def pending(self) -> list[np.ndarray]:
        return self.pending_per_env[0]

    @property
    def inference_wait_s(self) -> float:
        return self.inference_wait_per_env[0]

    @property
    def observation_s(self) -> float:
        return self.observation_per_env[0]

    @property
    def actions(self) -> list[list[float]]:
        return self.actions_per_env[0]

    def start(self, context: EpisodeContext) -> None:
        self.start_batch([context], eval_states=None)

    def start_batch(
        self, contexts: Sequence[EpisodeContext], eval_states: Sequence[Any] | None = None
    ) -> None:
        if len(contexts) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} contexts, got {len(contexts)}")
        self.contexts = list(contexts)
        self.eval_states = eval_states
        self.steps = [0] * self.num_envs
        self.queries_per_env = [0] * self.num_envs
        self.pending_per_env = [[] for _ in range(self.num_envs)]
        self.inference_wait_per_env = [0.0] * self.num_envs
        self.observation_per_env = [0.0] * self.num_envs
        self.actions_per_env = [[] for _ in range(self.num_envs)]
        self.skip_next_observation = False

    def set_action_dim(self, action_dim: int) -> None:
        if action_dim != ACTION_DIM:
            raise RuntimeError(f"BEHAVIOR robot action dimension is {action_dim}, expected {ACTION_DIM}")

    def reset(self) -> None:
        self.skip_next_observation = False
        for ctx in self.contexts:
            if ctx is None:
                raise RuntimeError("BEHAVIOR evaluator reset the policy before an episode started")
            self.client.reset(ctx)

    def _is_active(self, env_idx: int) -> bool:
        if self.eval_states is None:
            return True
        return bool(self.eval_states[env_idx].active)

    def forward(self, obs: dict[str, Any] | None, *args: Any, **kwargs: Any):
        import torch as th

        batch_actions = np.zeros((self.num_envs, ACTION_DIM), dtype=np.float32)
        all_active_still_pending = True
        any_active = False

        for env_idx in range(self.num_envs):
            ctx = self.contexts[env_idx]
            if ctx is None:
                raise RuntimeError("BEHAVIOR evaluator queried the policy outside an episode")
            if not self._is_active(env_idx):
                continue
            any_active = True
            pending = self.pending_per_env[env_idx]
            if not pending:
                if obs is None:
                    raise RuntimeError("BEHAVIOR observation was skipped on a policy query step")
                built = time.perf_counter()
                observation = build_observation(
                    obs,
                    self.suite,
                    ctx.episode_id,
                    self.steps[env_idx],
                    env_idx=env_idx,
                    expected_batch_size=self.num_envs,
                )
                self.observation_per_env[env_idx] += time.perf_counter() - built
                requested = time.perf_counter()
                chunk = np.asarray(self.client.act(observation).actions, dtype=np.float32)
                self.inference_wait_per_env[env_idx] += time.perf_counter() - requested
                if chunk.ndim == 1:
                    chunk = chunk[None]
                if chunk.ndim != 2 or chunk.shape[0] < 1 or chunk.shape[1] != ACTION_DIM:
                    raise RuntimeError(
                        f"BEHAVIOR Policy action shape is {chunk.shape}, not (n, {ACTION_DIM})"
                    )
                self.queries_per_env[env_idx] += 1
                pending.extend(chunk)

            action = pending.pop(0).reshape(ACTION_DIM)
            batch_actions[env_idx] = action
            if len(self.actions_per_env[env_idx]) < RECORDED_ACTIONS:
                self.actions_per_env[env_idx].append(action.tolist())
            self.steps[env_idx] += 1
            if not pending:
                all_active_still_pending = False

        self.skip_next_observation = any_active and all_active_still_pending
        return th.from_numpy(batch_actions)


def create_evaluator(task: str, suite: str, write_video: bool, *, num_envs: int = 1, isaac_opt: bool = True):
    """``omnigibson.eval.eval.main`` up to the evaluator, for one task and ``num_envs`` environments."""

    from omegaconf import OmegaConf
    from omnigibson.macros import gm

    gm.HEADLESS = True
    gm.RENDER_VIEWER_CAMERA = False
    gm.ENABLE_TILED_RENDERING = False

    from omnigibson.eval.evaluator import BatchedEvaluator
    from omnigibson.eval.utils.eval_utils import DEFAULT_EVAL_SEED, TASK_NAMES_TO_INDICES, seed_everything

    if DEFAULT_EVAL_SEED != EVAL_SEED or TASK_NAMES_TO_INDICES.get(task) != TASK_IDS[task]:
        raise RuntimeError("the installed BEHAVIOR evaluator does not match the frozen task table")
    seed = seed_everything(DEFAULT_EVAL_SEED)
    cfg = OmegaConf.create(
        {
            "env_wrapper": {"_target_": SUITE_OBSERVATIONS[suite].env_wrapper},
            "policy_name": "roboscope",
            "model": {"_target_": "omnigibson.eval.policies.LocalPolicy", "action_dim": None},
            "headless": True,
            "partial_scene_load": True,
            "max_steps": None,
            "write_video": write_video,
            "mode": "public_test",
            "seed": seed,
            "num_envs": int(num_envs),
            "task": {"name": task},
            "robot": None,
        }
    )
    if isaac_opt:
        install_cuda_rgb_annotator()
    evaluator = BatchedEvaluator(cfg)
    limit = episode_step_limit(evaluator)
    if limit != MAX_STEPS[task]:
        raise RuntimeError(f"BEHAVIOR {task} max_steps is {limit}, expected frozen {MAX_STEPS[task]}")
    if isaac_opt:
        install_assisted_grasping_shortcircuit(evaluator)
        install_warp_state_optimizations()
    return evaluator


def episode_step_limit(evaluator) -> int:
    """The task's ``Timeout`` termination: the evaluator's ``max_steps`` (1.5x human length)."""

    return int(evaluator.env.task._termination_conditions["timeout"]._max_steps)


def run_batch_instances(
    evaluator,
    bridge: KitPolicyBridge,
    suite: str,
    task: str,
    indices: Sequence[int],
    output_dir: Path,
    write_video: bool,
    scene_load_s: float,
) -> list[EvaluationRecord]:
    """Run one parallel batch of ``len(indices) == evaluator.num_envs`` instances of ``task``."""

    json_dir = output_dir / "json"
    video_dir = output_dir / "videos"
    json_dir.mkdir(parents=True, exist_ok=True)
    if write_video:
        video_dir.mkdir(parents=True, exist_ok=True)

    instances = [instance_id(idx) for idx in indices]
    contexts = [
        EpisodeContext(
            episode_id=episode_id_for(task, idx),
            task_id=task,
            metadata={
                "protocol": PROTOCOL_VERSION,
                "task_index": TASK_IDS[task],
                "instance_index": idx,
                "instance_id": instance_id(idx),
                "max_steps": MAX_STEPS[task],
            },
        )
        for idx in indices
    ]
    bridge.start_batch(contexts, eval_states=evaluator.instance_eval_states)
    started = time.perf_counter()
    try:
        results = evaluator.run(
            instances,
            write_video=write_video,
            video_path=str(video_dir),
            metrics_dir=str(json_dir),
            rollout_id=ROLLOUT_ID,
        )
    finally:
        bridge.skip_next_observation = False
        for ctx in contexts:
            bridge.client.end_episode(ctx.episode_id)
    elapsed_s = time.perf_counter() - started

    records: list[EvaluationRecord] = []
    for env_idx, (idx, inst, ctx) in enumerate(zip(indices, instances, contexts, strict=True)):
        native = json.loads(json.dumps(results[inst], default=float))
        steps = int(native["steps"])
        if steps != bridge.steps[env_idx]:
            raise RuntimeError(
                f"BEHAVIOR evaluator reports {steps} steps for {ctx.episode_id}; "
                f"the Policy stepped {bridge.steps[env_idx]} times"
            )
        success = bool(native["success"])
        if success:
            termination = "success"
        elif steps > MAX_STEPS[task]:
            termination = "max_steps"
        else:
            termination = "task_termination"
        records.append(
            EvaluationRecord(
                record_id=ctx.episode_id,
                success=success,
                steps=steps,
                elapsed_s=elapsed_s,
                metadata={
                    "task": task,
                    "task_index": TASK_IDS[task],
                    "instance_index": idx,
                    "instance_id": inst,
                    "rollout_id": ROLLOUT_ID,
                    "max_steps": MAX_STEPS[task],
                    "suite": suite,
                    "env_wrapper": SUITE_OBSERVATIONS[suite].env_wrapper,
                    "termination": termination,
                    "q_score": float(native["q_score"]["final"]),
                    "native_result": native,
                    "first_actions": bridge.actions_per_env[env_idx],
                    "scene_load_s": scene_load_s if env_idx == 0 else 0.0,
                    "inference_wait_s": bridge.inference_wait_per_env[env_idx],
                    "observation_s": bridge.observation_per_env[env_idx],
                    "policy_queries": bridge.queries_per_env[env_idx],
                    "protocol": PROTOCOL_VERSION,
                    "behavior_1k_commit": BEHAVIOR_1K_COMMIT,
                    "python_hash_seed": PYTHON_HASH_SEED,
                },
            )
        )
    return records


def run_instance(
    evaluator,
    bridge: KitPolicyBridge,
    suite: str,
    task: str,
    index: int,
    output_dir: Path,
    write_video: bool,
    scene_load_s: float,
) -> EvaluationRecord:
    return run_batch_instances(
        evaluator, bridge, suite, task, [index], output_dir, write_video, scene_load_s
    )[0]


def _item_instances(payload: dict[str, Any]) -> tuple[list[int], int]:
    if "instance_indices" in payload:
        indices = [int(i) for i in payload["instance_indices"]]
        num_envs = int(payload.get("num_envs", len(indices)))
        if num_envs < 1 or len(indices) % num_envs != 0:
            raise ValueError(
                f"BEHAVIOR work item has {len(indices)} instances, not divisible by num_envs={num_envs}"
            )
        return indices, num_envs
    return [int(payload["instance_index"])], 1


def main() -> None:
    args = parse_args()
    require_python_hash_seed()
    if args.worker_id < 0 or args.poll_interval <= 0:
        raise ValueError("BEHAVIOR worker numeric arguments must be positive")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    isaac_opt = not args.no_isaac_opt
    if isaac_opt:
        configure_torch_threads(args.torch_threads, interop_threads=1)
    state: dict[str, Any] = {"evaluator": None}

    def evaluate(item: WorkItem, client: PolicyClient) -> WorkResult:
        if state["evaluator"] is not None:
            raise RuntimeError("a BEHAVIOR worker process evaluates one work item")
        task = str(item.payload["task"])
        indices, num_envs = _item_instances(item.payload)
        started = time.perf_counter()
        scene = TASK_SCENES[task]
        cache, cold_cache, cache_wait_s = claim_texture_cache(args.texture_cache_dir, args.queue_dir, scene)
        if isaac_opt:
            configure_simulation_app(
                cache,
                kit_cpu_threads=args.kit_cpu_threads,
                physx_threads=args.physx_threads,
                disable_viewport_updates=True,
                unpaced_render_loop=True,
            )
        else:
            use_texture_cache(cache)
        evaluator = create_evaluator(
            task, args.suite, args.write_video, num_envs=num_envs, isaac_opt=isaac_opt
        )
        if cold_cache:
            mark_texture_cache_ready(args.texture_cache_dir, scene)
        state["evaluator"] = evaluator
        bridge = KitPolicyBridge(client, args.suite, num_envs=num_envs)
        evaluator.policy = bridge
        obs_skip_enabled = (
            install_nonquery_obs_skip(evaluator, bridge, write_video=args.write_video) if isaac_opt else False
        )
        scene_load_s = time.perf_counter() - started

        all_records: list[EvaluationRecord] = []
        for offset in range(0, len(indices), num_envs):
            batch_indices = indices[offset : offset + num_envs]
            batch_load_s = scene_load_s if offset == 0 else 0.0
            all_records.extend(
                run_batch_instances(
                    evaluator,
                    bridge,
                    args.suite,
                    task,
                    batch_indices,
                    args.output_dir,
                    args.write_video,
                    batch_load_s,
                )
            )
        return WorkResult(
            item_id=item.item_id,
            group_id=item.group_id,
            worker_id=args.worker_id,
            records=tuple(all_records),
            metadata={
                "suite": args.suite,
                "task": task,
                "num_envs": num_envs,
                "instances": len(indices),
                "isaac_opt": isaac_opt,
                "obs_skip_enabled": obs_skip_enabled,
                "elapsed_s": time.perf_counter() - started,
                "scene_load_s": scene_load_s,
                "inference_wait_s": sum(float(r.metadata["inference_wait_s"]) for r in all_records),
                "observation_s": sum(float(r.metadata["observation_s"]) for r in all_records),
                "policy_queries": sum(int(r.metadata["policy_queries"]) for r in all_records),
                "texture_cache": "cold" if cold_cache else "warm",
                "texture_cache_wait_s": cache_wait_s,
            },
        )

    exit_code = 0
    try:
        with PolicyClient(args.policy_socket) as client:
            WorkerLoop(
                worker_id=args.worker_id,
                queue_dir=args.queue_dir,
                state_dir=args.worker_state_dir,
                poll_interval_s=args.poll_interval,
                recycle_after_records=1,
            ).run(lambda item: evaluate(item, client))
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        release_texture_caches(args.texture_cache_dir, args.queue_dir)
        if state["evaluator"] is not None:
            if exit_code == 0:
                try:
                    state["evaluator"].__exit__(None, None, None)
                except BaseException:
                    traceback.print_exc()
            try:
                import omnigibson

                shutil.rmtree(omnigibson.tempdir, ignore_errors=True)
            except BaseException:
                pass
        os._exit(exit_code)


if __name__ == "__main__":
    main()
