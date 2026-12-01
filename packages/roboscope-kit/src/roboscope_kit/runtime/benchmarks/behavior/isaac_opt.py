# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Strictly lossless Isaac Sim / OmniGibson runtime optimizations for BEHAVIOR workers."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any

TEXTURE_CACHE_SETTING = "/rtx-transient/resourcemanager/localTextureCachePath"

_HEADLESS_TRIMMED_KIT = """[package]
description = "Headless Trimmed OmniGibson"
title = "OmniGibson"
version = "3.9.3"

[dependencies]
"isaacsim.core.api" = {}
"isaacsim.core.cloner" = {}
"isaacsim.core.deprecation_manager" = { order = -100 }
"isaacsim.core.nodes" = {}
"isaacsim.core.simulation_manager" = {}
"isaacsim.core.throttling" = {}
"isaacsim.core.utils" = {}
"isaacsim.core.version" = {}
"isaacsim.sensors.camera" = {}
"isaacsim.sensors.physx" = {}
"isaacsim.simulation_app" = {}
"isaacsim.storage.native" = {}
"isaacsim.util.debug_draw" = {}
"omni.kit.loop-isaac" = {}
"omni.isaac.core" = {}
"omni.usd.schema.isaac" = {}
"omni.physx.tensors" = {}
"omni.replicator.core" = {}
"omni.syntheticdata" = {}
"omni.graph.action" = {}
"omni.graph.core" = {}
"omni.graph.nodes" = {}
"omni.hydra.engine.stats" = {}
"omni.hydra.rtx" = {}
"omni.hydra.usdrt_delegate" = {}
"omni.kit.material.library" = {}
"omni.kit.primitive.mesh" = {}
"omni.kit.raycast.query" = {}
"omni.kit.stage_template.core" = {}
"omni.kit.viewport.menubar.core" = {}
"omni.kit.viewport.window" = {}
"omni.physics.physx" = {}
"omni.physics.stageupdate" = {}
"omni.rtx.settings.core" = {}
"omni.usd.schema.flow" = {}
"omni.usd.schema.metrics.assembler" = {}
"omni.warp.core" = {}
"omni.flowusd" = {}

[settings]
exts."omni.kit.renderer.core".present.enabled = false
exts."omni.usd".locking.onClose = false
renderer.asyncInit = true
renderer.gpuEnumeration.glInterop.enabled = false
rtx-transient.dlssg.enabled = false
rtx.hydra.mdlMaterialWarmup = false
rtx.post.dlss.execMode = 0
omni.replicator.asyncRendering = false
foundation.verifyOsVersion.enabled = false
physics.autoPopupSimulationOutputWindow = false

[settings.app]
name = "OmniGibson"
version = "3.9.3"
content.emptyStageOnStart = true
fastShutdown = true
file.ignoreUnsavedOnExit = true
gatherRenderResults = true
hangDetector.enabled = true
hangDetector.timeout = 120
settings.fabricDefaultStageFrameHistoryCount = 3
settings.persistent = false
useFabricSceneDelegate = true
enableDeveloperWarnings = false
runLoops.main.rateLimitEnabled = false
runLoops.main.manualModeEnabled = true
player.useFixedTimeStepping = false
events.qualifiedNames = true
vulkan = true
asyncRendering = false
asyncRenderingLowLatency = false

[settings.app.renderer]
resolution.height = 64
resolution.width = 64
skipWhileMinimized = false
sleepMsOnFocus = 0
sleepMsOutOfFocus = 0

[settings.app.window]
hideUi = true
title = "OmniGibson"

[settings.rtx]
descriptorSets = 360000

[settings.crashreporter]
enabled = false
gatherUserStory = false

[settings.app.exts.folders]
'++' = [
    "${app}",
    "${app}/../exts",
    "${app}/../extscache",
    "${app}/../extsPhysics",
    "${app}/../extsUser",
    "${app}/../extsDeprecated",
]

[settings.app.extensions]
pathStatCacheEnabled = false

[settings.persistent]
app.primCreation.DefaultXformOpOrder = "xformOp:translate, xformOp:orient, xformOp:scale"
app.primCreation.DefaultXformOpType = "Scale, Orient, Translate"
app.primCreation.typedDefaults.camera.clippingRange = [0.01, 10000000.0]
app.primCreation.DefaultXformOpPrecision = "Double"
app.primCreation.DefaultRotationOrder = "ZYX"
app.primCreation.PrimCreationWithDefaultXformOps = true
app.stage.timeCodeRange = [0, 1000000]
app.stage.upAxis = "Z"
physics.visualizationDisplayJoints = false
physics.visualizationSimulationOutput = false
physics.resetOnStop = true
renderer.startupMessageDisplayed = true
resourcemonitor.timeBetweenQueries = 100
simulation.defaultMetersPerUnit = 1.0
omni.replicator.captureOnPlay = true
"""

_COMPACT_RTX_VRAM_ARGS = (
    "--/rtx/hydra/mdlMaterialWarmup=false",
    "--/rtx-transient/resourceallocator/gc/defer_release_ms=0",
    "--/rtx-transient/resourceallocator/gc/frequency_ms=200",
    "--/rtx/hydra/releaseUnusedInstanceTransformMemory=true",
    "--/rtx-transient/scenedb/geometryUploadMemoryLimit=268435456",
)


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
    compact_headless_window: bool = True,
    trim_headless_kit: bool = True,
    compact_rtx_vram: bool = True,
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
    if compact_headless_window:
        extra_kit_args.extend(
            [
                "--/app/renderer/resolution/width=64",
                "--/app/renderer/resolution/height=64",
                "--/app/window/hideUi=true",
            ]
        )
    if compact_rtx_vram:
        extra_kit_args.extend(_COMPACT_RTX_VRAM_ARGS)

    class SimulationApp(launch):
        def __init__(self, launch_config: dict | None = None, experience: str = "") -> None:
            config = dict(launch_config or {})
            config["extra_args"] = [*config.get("extra_args", []), *extra_kit_args]
            if kit_cpu_threads is not None and kit_cpu_threads > 0:
                config["limit_cpu_threads"] = int(kit_cpu_threads)
            if disable_viewport_updates:
                config["disable_viewport_updates"] = True
            if compact_headless_window:
                config["width"] = 64
                config["height"] = 64
                config["window_width"] = 64
                config["window_height"] = 64

            trimmed_path: Path | None = None
            resolved_experience = experience
            if trim_headless_kit and experience and Path(experience).name == "omnigibson_5_1_0.kit":
                exp_dir = Path(experience).parent
                if exp_dir.is_dir():
                    candidate = exp_dir / f"omnigibson_5_1_0_headless_{os.getpid()}.kit"
                    try:
                        candidate.write_text(_HEADLESS_TRIMMED_KIT, encoding="utf-8")
                        trimmed_path = candidate
                        resolved_experience = str(candidate.resolve())
                    except OSError:
                        trimmed_path = None
            try:
                super().__init__(config, resolved_experience)
            finally:
                if trimmed_path is not None:
                    with contextlib.suppress(OSError):
                        trimmed_path.unlink(missing_ok=True)

    isaacsim.SimulationApp = SimulationApp


def install_cuda_rgb_annotator(
    *,
    vision_sensor_cls: Any = None,
    sim: Any = None,
    annotator_registry: Any = None,
) -> bool:
    """Attach Replicator ``rgb`` annotators on CUDA to eliminate per-step ``OgnSdPostRenderVarToHost``.

    OmniGibson defaults ``AnnotatorRegistry.get_annotator("rgb")`` to ``device="cpu"``, which inserts
    ``OgnSdPostRenderVarToHost`` into the OmniGraph SDGPipeline and executes a synchronous GPU-to-CPU
    readback for every camera on every render step?even on action-chunk steps where observations are
    skipped. Attaching with ``device="cuda", do_array_copy=False`` keeps rendered frames in GPU memory
    (``LdrColorSDbuffPtr``) and performs the CPU readback on demand only when ``_get_obs`` runs,
    preserving the exact CPU ``torch.uint8`` tensor contract.
    """

    if vision_sensor_cls is None:
        from omnigibson.sensors.vision_sensor import VisionSensor

        vision_sensor_cls = VisionSensor

    if getattr(vision_sensor_cls, "_roboscope_cuda_rgb_patched", False):
        return True

    orig_add_modality = vision_sensor_cls._add_modality_to_backend

    def cuda_add_modality_to_backend(self: Any, modality: str) -> Any:
        if modality == "rgb" and self._annotators.get(modality, None) is None:
            active_sim = sim
            if active_sim is None:
                import omnigibson as og

                active_sim = og.sim
            registry = annotator_registry
            if registry is None:
                import omnigibson.lazy as lazy

                registry = lazy.omni.replicator.core.AnnotatorRegistry
            with active_sim.editing_usd():
                ann = registry.get_annotator(
                    self.raw_sensor_types[modality],
                    device="cuda",
                    do_array_copy=False,
                )
                ann.attach([self._render_product])
                self._annotators[modality] = ann
            return None
        return orig_add_modality(self, modality)

    vision_sensor_cls._add_modality_to_backend = cuda_add_modality_to_backend
    vision_sensor_cls._roboscope_cuda_rgb_patched = True
    return True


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
    "install_cuda_rgb_annotator",
    "install_nonquery_obs_skip",
    "install_warp_state_optimizations",
]
