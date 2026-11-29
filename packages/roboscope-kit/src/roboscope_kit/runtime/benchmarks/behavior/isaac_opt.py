# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Strictly lossless Isaac Sim / OmniGibson runtime optimizations for BEHAVIOR workers."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any

TEXTURE_CACHE_SETTING = "/rtx-transient/resourcemanager/localTextureCachePath"


def configure_torch_threads(intra_threads: int, interop_threads: int = 1) -> None:
    """Cap PyTorch CPU intra-op and inter-op thread pools before heavy runtime startup."""

    import torch as th

    if intra_threads > 0:
        th.set_num_threads(intra_threads)
    if interop_threads > 0:
        with contextlib.suppress(RuntimeError):
            th.set_num_interop_threads(interop_threads)


def configure_simulation_app(
    texture_cache: Path,
    *,
    kit_cpu_threads: int | None = None,
    physx_threads: int | None = None,
    disable_viewport_updates: bool = True,
    unpaced_render_loop: bool = True,
) -> None:
    """Wrap ``isaacsim.SimulationApp`` with the scene texture cache and lossless Kit/PhysX caps."""

    texture_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    # Never batch per-env cameras into a shared tiled render product: tiled rendering shares
    # DLSS temporal history and auto-exposure across tiles and shifts per-env RGB pixels.
    os.environ["OMNIGIBSON_ENABLE_TILED_RENDERING"] = "0"

    import isaacsim

    launch = isaacsim.SimulationApp
    extra_kit_args = [f"--{TEXTURE_CACHE_SETTING}={texture_cache}"]
    if physx_threads is not None and physx_threads > 0:
        extra_kit_args.append(f"--/persistent/physics/numThreads={physx_threads}")
    if unpaced_render_loop:
        extra_kit_args.append("--/app/runLoops/rendering_0/rateLimitEnabled=False")

    class SimulationApp(launch):
        def __init__(self, launch_config: dict | None = None, experience: str = "") -> None:
            config = dict(launch_config or {})
            config["extra_args"] = [*config.get("extra_args", []), *extra_kit_args]
            if kit_cpu_threads is not None and kit_cpu_threads > 0:
                config["limit_cpu_threads"] = int(kit_cpu_threads)
            if disable_viewport_updates:
                config["disable_viewport_updates"] = True
            super().__init__(config, experience)

    isaacsim.SimulationApp = SimulationApp


def install_assisted_grasping_shortcircuit(evaluator: Any, *, sim: Any = None) -> None:
    """Avoid redundant assisted-grasping raycasts and repeated contact lookups within a render step.

    ``Robot._calculate_in_hand_object`` intersects ``_find_gripper_contacts`` with
    ``_find_gripper_raycast_collisions``. When ``_find_gripper_contacts`` is empty, the intersection
    is guaranteed empty and the read-only raycast batch has no side effects. Furthermore,
    ``RigidContactAPI._CONTACT_MATRIX`` is refreshed once per ``og.sim._non_physics_step()`` rather
    than between physics substeps, so caching ``_find_gripper_contacts`` per render-step epoch is
    bit-exact.
    """

    if sim is None:
        import omnigibson as og

        sim = og.sim

    step_epoch = [0]
    orig_non_phys = sim._non_physics_step

    def tracked_non_phys() -> Any:
        try:
            return orig_non_phys()
        finally:
            step_epoch[0] += 1

    sim._non_physics_step = tracked_non_phys

    for state in evaluator.instance_eval_states:
        robot = state.env_accessor.robot
        orig_contacts = robot._find_gripper_contacts
        orig_raycast = robot._find_gripper_raycast_collisions

        def _make_wrappers(rob: Any, oc: Any, oray: Any) -> tuple[Any, Any]:
            last_empty: dict[str, bool] = {}
            contact_cache: dict[str, Any] = {}
            cache_epoch = [-1]

            def wrapped_contacts(arm: str = "default") -> Any:
                resolved = rob.default_arm if arm == "default" else arm
                ep = step_epoch[0]
                if cache_epoch[0] != ep:
                    contact_cache.clear()
                    cache_epoch[0] = ep
                cached = contact_cache.get(resolved)
                if cached is not None:
                    last_empty[resolved] = len(cached[0]) == 0
                    return cached
                result = oc(arm=resolved)
                contact_cache[resolved] = result
                last_empty[resolved] = len(result[0]) == 0
                return result

            def wrapped_raycast(arm: str = "default") -> Any:
                resolved = rob.default_arm if arm == "default" else arm
                if last_empty.get(resolved, False):
                    return set()
                return oray(arm=resolved)

            return wrapped_contacts, wrapped_raycast

        wc, wr = _make_wrappers(robot, orig_contacts, orig_raycast)
        robot._find_gripper_contacts = wc
        robot._find_gripper_raycast_collisions = wr


def install_nonquery_obs_skip(evaluator: Any, bridge: Any, *, write_video: bool) -> bool:
    """Skip unused ``get_obs`` + ``_preprocess_obs`` + ``_batch_obs`` on action-chunk replay steps."""

    if write_video or getattr(evaluator, "should_sync_lights", True):
        return False
    if getattr(evaluator.env, "_automatic_reset", True):
        return False

    orig_get_obs = evaluator.env.get_obs
    orig_preprocess = evaluator._preprocess_obs
    orig_batch_obs = evaluator._batch_obs
    num_envs = int(evaluator.num_envs)

    def should_skip() -> bool:
        return bool(bridge.skip_next_observation)

    def maybe_get_obs(env_indices: Any = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if should_skip():
            count = num_envs if env_indices is None else len(env_indices)
            return [{} for _ in range(count)], [{} for _ in range(count)]
        return orig_get_obs(env_indices=env_indices)

    def maybe_preprocess(obs: dict[str, Any], instance_eval_state: Any) -> Any:
        if should_skip():
            return instance_eval_state.obs
        return orig_preprocess(obs, instance_eval_state)

    def maybe_batch_obs() -> Any:
        if should_skip():
            return None
        return orig_batch_obs()

    evaluator.env.get_obs = maybe_get_obs
    evaluator._preprocess_obs = maybe_preprocess
    evaluator._batch_obs = maybe_batch_obs
    return True


def install_warp_state_optimizations() -> dict[str, Any]:
    """Install bit-exact Warp ``Adjacency`` AABB prefilter and GPU change-detection masks."""

    from .isaac_opt_warp import apply_warp_state_optimizations

    return apply_warp_state_optimizations()


__all__ = [
    "TEXTURE_CACHE_SETTING",
    "configure_simulation_app",
    "configure_torch_threads",
    "install_assisted_grasping_shortcircuit",
    "install_nonquery_obs_skip",
    "install_warp_state_optimizations",
]
