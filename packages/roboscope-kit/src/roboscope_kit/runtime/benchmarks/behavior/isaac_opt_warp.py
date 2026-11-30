# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Top-level Warp kernels for bit-exact OmniGibson TensorizedState optimization.

Imported lazily only inside the BEHAVIOR simulator worker process where ``warp``, ``torch``,
and ``omnigibson`` are installed.
"""

from __future__ import annotations

from typing import Any

try:
    import torch as th
    import warp as wp
    from omnigibson.utils.usd_utils import RigidBodyViewAPI, rigid_inverse_mat44
except ImportError:  # pragma: no cover - optional simulator runtime dependencies
    th = None
    wp = None
    RigidBodyViewAPI = None
    rigid_inverse_mat44 = None

if wp is not None:

    @wp.kernel
    def _adjacency_ray_cast_aabb_kernel(
        aabb_values: wp.array3d(dtype=wp.float32),
        aabb_obj_idxs: wp.array(dtype=wp.int32),
        directions: wp.array2d(dtype=wp.float32),
        max_distances: wp.array(dtype=wp.float32),
        link_mesh_ids: wp.array(dtype=wp.uint64),
        link_pose_matrices: wp.array(dtype=wp.mat44),
        link_to_obj_idx: wp.array(dtype=wp.int32),
        scene_links: wp.array2d(dtype=wp.int32),
        output: wp.array4d(dtype=wp.int32),
    ):
        s, a, j, k = wp.tid()
        link_idx = scene_links[s, j]
        if link_idx < 0:
            return
        b = link_to_obj_idx[link_idx]
        if b < 0 or b == a:
            return
        aabb_a = aabb_obj_idxs[a]
        if aabb_a < 0:
            return

        ox = (aabb_values[s, aabb_a, 0] + aabb_values[s, aabb_a, 3]) * 0.5
        oy = (aabb_values[s, aabb_a, 1] + aabb_values[s, aabb_a, 4]) * 0.5
        oz = (aabb_values[s, aabb_a, 2] + aabb_values[s, aabb_a, 5]) * 0.5
        dx = directions[k, 0]
        dy = directions[k, 1]
        dz = directions[k, 2]
        t_max = max_distances[k]

        aabb_b = aabb_obj_idxs[b]
        if aabb_b >= 0:
            eps = wp.float32(1.0e-3)
            t0 = wp.float32(0.0)
            t1 = t_max

            lo_x = aabb_values[s, aabb_b, 0] - eps
            hi_x = aabb_values[s, aabb_b, 3] + eps
            if wp.abs(dx) < wp.float32(1.0e-8):
                if ox < lo_x or ox > hi_x:
                    return
            else:
                inv_d = wp.float32(1.0) / dx
                ta = (lo_x - ox) * inv_d
                tb = (hi_x - ox) * inv_d
                t0 = wp.max(t0, wp.min(ta, tb))
                t1 = wp.min(t1, wp.max(ta, tb))
                if t1 < t0:
                    return

            lo_y = aabb_values[s, aabb_b, 1] - eps
            hi_y = aabb_values[s, aabb_b, 4] + eps
            if wp.abs(dy) < wp.float32(1.0e-8):
                if oy < lo_y or oy > hi_y:
                    return
            else:
                inv_d = wp.float32(1.0) / dy
                ta = (lo_y - oy) * inv_d
                tb = (hi_y - oy) * inv_d
                t0 = wp.max(t0, wp.min(ta, tb))
                t1 = wp.min(t1, wp.max(ta, tb))
                if t1 < t0:
                    return

            lo_z = aabb_values[s, aabb_b, 2] - eps
            hi_z = aabb_values[s, aabb_b, 5] + eps
            if wp.abs(dz) < wp.float32(1.0e-8):
                if oz < lo_z or oz > hi_z:
                    return
            else:
                inv_d = wp.float32(1.0) / dz
                ta = (lo_z - oz) * inv_d
                tb = (hi_z - oz) * inv_d
                t0 = wp.max(t0, wp.min(ta, tb))
                t1 = wp.min(t1, wp.max(ta, tb))
                if t1 < t0:
                    return

        mesh_id = link_mesh_ids[link_idx]
        inv = rigid_inverse_mat44(link_pose_matrices[link_idx])
        origin_local = wp.transform_point(inv, wp.vec3(ox, oy, oz))
        dir_local = wp.transform_vector(inv, wp.vec3(dx, dy, dz))
        if wp.mesh_query_ray_anyhit(mesh_id, origin_local, dir_local, t_max):
            wp.atomic_max(output, s, a, b, k, wp.int32(1))


    @wp.kernel
    def _diff_and_update_u8_kernel(
        cur: wp.array3d(dtype=wp.uint8),
        prev: wp.array3d(dtype=wp.uint8),
        changed: wp.array2d(dtype=wp.uint8),
    ):
        s, i, j = wp.tid()
        v = cur[s, i, j]
        if v != prev[s, i, j]:
            prev[s, i, j] = v
            changed[s, i] = wp.uint8(1)

def apply_warp_state_optimizations() -> dict[str, Any]:
    """Patch ``Adjacency`` and bool ``TensorizedRelativeState`` subclasses in-process."""
    if wp is None or th is None or RigidBodyViewAPI is None:
        raise RuntimeError("warp, torch, and omnigibson are required for Warp state optimizations")

    from omnigibson.object_states.aabb import AABB
    from omnigibson.object_states.adjacency import (
        _ADJ_AXIS_COUNT,
        Adjacency,
        _adjacency_finalize_kernel,
    )
    from omnigibson.object_states.inside import Inside
    from omnigibson.object_states.next_to import NextTo
    from omnigibson.object_states.on_top import OnTop
    from omnigibson.object_states.tensorized_state import TensorizedState
    from omnigibson.object_states.touching import Touching
    from omnigibson.object_states.under import Under

    orig_adj_update = Adjacency._update_values.__func__
    orig_adj_init = Adjacency.initialize_view.__func__

    def build_scene_links(cls: Any) -> None:
        if (
            cls._link_to_scene_idx is None
            or cls._link_to_obj_idx is None
            or RigidBodyViewAPI.LINK_MESH_IDS is None
            or cls.VALUES is None
        ):
            cls._opt_scene_links = None
            cls._opt_scene_links_key = None
            return
        key = (id(cls._link_to_scene_idx), id(RigidBodyViewAPI.LINK_MESH_IDS), tuple(cls.VALUES.shape))
        if getattr(cls, "_opt_scene_links_key", None) == key:
            return
        n_scenes = cls.VALUES.shape[0]
        l2s = wp.to_torch(cls._link_to_scene_idx).cpu().tolist()
        l2o = wp.to_torch(cls._link_to_obj_idx).cpu().tolist()
        mids = wp.to_torch(RigidBodyViewAPI.LINK_MESH_IDS).cpu().tolist()
        per_scene: list[list[int]] = [[] for _ in range(n_scenes)]
        for link_idx, (sc, obj, mid) in enumerate(zip(l2s, l2o, mids, strict=True)):
            if mid != 0 and obj >= 0 and 0 <= sc < n_scenes:
                per_scene[sc].append(link_idx)
        max_links = max((len(lst) for lst in per_scene), default=0)
        if max_links == 0:
            cls._opt_scene_links = None
        else:
            tbl = th.full((n_scenes, max_links), -1, dtype=th.int32)
            for sc, lst in enumerate(per_scene):
                if lst:
                    tbl[sc, : len(lst)] = th.tensor(lst, dtype=th.int32)
            cls._opt_scene_links_torch = tbl.cuda().contiguous()
            cls._opt_scene_links = wp.from_torch(cls._opt_scene_links_torch)
        cls._opt_scene_links_key = key

    @classmethod
    def opt_adj_init(cls: Any) -> None:
        orig_adj_init(cls)
        build_scene_links(cls)

    @classmethod
    def opt_adj_update(cls: Any, values: Any) -> None:
        if (
            cls._output is None
            or cls.VALUES_WP is None
            or AABB.VALUES_WP is None
            or cls._aabb_obj_idxs is None
            or RigidBodyViewAPI.LINK_MESH_IDS is None
            or RigidBodyViewAPI.POSE_MATRICES is None
            or cls._link_to_obj_idx is None
            or cls._link_to_scene_idx is None
            or getattr(cls, "_opt_scene_links", None) is None
        ):
            return orig_adj_update(cls, values)

        n_scenes = values.shape[0]
        n_objs = values.shape[1]
        l_scene = cls._opt_scene_links.shape[1]
        if n_scenes == 0 or n_objs == 0 or l_scene == 0:
            return

        cls._output.zero_()
        wp.launch(
            kernel=_adjacency_ray_cast_aabb_kernel,
            dim=(n_scenes, n_objs, l_scene, _ADJ_AXIS_COUNT),
            inputs=[
                AABB.VALUES_WP,
                cls._aabb_obj_idxs,
                cls._directions,
                cls._max_distances,
                RigidBodyViewAPI.LINK_MESH_IDS,
                RigidBodyViewAPI.POSE_MATRICES,
                cls._link_to_obj_idx,
                cls._opt_scene_links,
                cls._output,
            ],
            device="cuda",
        )
        wp.launch(
            kernel=_adjacency_finalize_kernel,
            dim=(n_scenes, n_objs, n_objs, _ADJ_AXIS_COUNT),
            inputs=[cls._output, cls.VALUES_WP],
            device="cuda",
        )

    build_scene_links(Adjacency)
    Adjacency.initialize_view = opt_adj_init
    Adjacency._update_values = opt_adj_update

    patched_states: list[str] = []
    for st_cls in (Adjacency, Under, Touching, Inside, OnTop, NextTo):
        if (
            st_cls.pre_update.__func__ is not TensorizedState.pre_update.__func__
            or st_cls.post_update.__func__ is not TensorizedState.post_update.__func__
            or st_cls.global_update.__func__ is not TensorizedState.global_update.__func__
        ):
            continue

        def ensure_gpu_diff_buffers(cls: Any) -> None:
            if cls.VALUES is None or cls.VALUES.numel() == 0:
                cls._opt_diff_key = None
                return
            key = id(cls.VALUES)
            if getattr(cls, "_opt_diff_key", None) == key:
                return
            n_scenes, n_objs = cls.VALUES.shape[0], cls.VALUES.shape[1]
            k_inner = int(cls.VALUES.numel() // (n_scenes * n_objs))
            prev_u8 = cls.VALUES_CPU.view(th.uint8).cuda().contiguous().view(n_scenes, n_objs, k_inner)
            cls._opt_prev_gpu_t = prev_u8
            cls._opt_prev_gpu_wp = wp.from_torch(prev_u8, dtype=wp.uint8)
            cls._opt_cur_gpu_wp = wp.from_torch(
                cls.VALUES.view(th.uint8).view(n_scenes, n_objs, k_inner), dtype=wp.uint8
            )
            cls._opt_changed_gpu_t = th.zeros((n_scenes, n_objs), dtype=th.uint8, device="cuda")
            cls._opt_changed_gpu_wp = wp.from_torch(cls._opt_changed_gpu_t, dtype=wp.uint8)
            cls._opt_changed_cpu_t = th.zeros((n_scenes, n_objs), dtype=th.uint8, pin_memory=True)
            cls._opt_changed_cpu_wp = wp.from_torch(cls._opt_changed_cpu_t, dtype=wp.uint8)
            cls._opt_diff_dims = (n_scenes, n_objs, k_inner)
            cls._opt_diff_key = key

        @classmethod
        def opt_pre_update(cls: Any, dt: float = 0.0) -> None:
            if cls is Adjacency:
                build_scene_links(cls)
            if cls.VALUES is None or cls.VALUES.numel() == 0:
                return
            ensure_gpu_diff_buffers(cls)
            if cls._dt is not None:
                cls._dt.fill_(dt)

        @classmethod
        def opt_global_update(cls: Any) -> None:
            if cls.VALUES is None or cls.VALUES.numel() == 0:
                return
            cls._update_values(values=cls.VALUES)
            if cls.VALUES_WP is not None and cls.VALUES_CPU_WP is not None:
                wp.copy(cls.VALUES_CPU_WP, cls.VALUES_WP)
            else:
                cls.VALUES_CPU.copy_(cls.VALUES, non_blocking=True)
            if getattr(cls, "_opt_diff_key", None) == id(cls.VALUES):
                cls._opt_changed_gpu_wp.zero_()
                wp.launch(
                    kernel=_diff_and_update_u8_kernel,
                    dim=cls._opt_diff_dims,
                    inputs=[cls._opt_cur_gpu_wp, cls._opt_prev_gpu_wp, cls._opt_changed_gpu_wp],
                    device="cuda",
                )
                wp.copy(cls._opt_changed_cpu_wp, cls._opt_changed_gpu_wp)

        @classmethod
        def opt_post_update(cls: Any) -> None:
            if cls.VALUES_CPU is None or cls.VALUES_CPU.numel() == 0:
                return
            if getattr(cls, "_opt_diff_key", None) != id(cls.VALUES):
                return TensorizedState.post_update.__func__(cls)
            n_scenes = cls._opt_changed_cpu_t.shape[0]
            for s_idx in range(n_scenes):
                nz = th.nonzero(cls._opt_changed_cpu_t[s_idx], as_tuple=False).view(-1).tolist()
                for obj_idx in nz:
                    obj = cls.IDX_OBJS[s_idx][obj_idx]
                    if obj is not None:
                        obj.state_updated()

        ensure_gpu_diff_buffers(st_cls)
        st_cls.pre_update = opt_pre_update
        st_cls.global_update = opt_global_update
        st_cls.post_update = opt_post_update
        patched_states.append(st_cls.__name__)

    TensorizedState.graph_dirty = True
    staging = install_pinned_physx_staging()
    return {"adjacency_aabb_prefilter": True, "gpu_diff_states": patched_states, **staging}


def install_pinned_physx_staging(
    *,
    sim: Any = None,
    wp_mod: Any = None,
    th_mod: Any = None,
    contact_api: Any = None,
    articulated_api: Any = None,
    tensorized_state: Any = None,
) -> dict[str, Any]:
    """Stage PhysX contact/joint tensors in pinned CPU memory to cut per-step CUDA stream syncs.

    OmniGibson's ``_on_post_physics_step`` calls ``RigidContactAPI.read_from_physx()`` followed
    immediately by ``wp.synchronize_stream(wp.get_stream())`` on every physics substep (4x per
    render step), and ``_refresh_state_caches`` calls ``wp.synchronize_stream(wp.get_stream())``
    again after ``ArticulatedObjectViewAPI.read_from_physx()``. Copying into persistent pinned CPU
    staging buffers during physics substeps and issuing one stream-ordered async H2D batch right
    before ``_capture_warp_graph`` produces bit-identical GPU inputs while eliminating 5 redundant
    CPU-GPU stream synchronizations per render step.
    """

    wp_local = wp if wp_mod is None else wp_mod
    th_local = th if th_mod is None else th_mod
    if th_local is None:
        try:
            import torch as th_local  # noqa: PLC0415
        except ImportError:
            th_local = None
    if wp_local is None or th_local is None:
        raise RuntimeError("warp and torch are required for pinned PhysX staging")

    if sim is None or contact_api is None or articulated_api is None or tensorized_state is None:
        import omnigibson as og  # noqa: PLC0415
        from omnigibson.object_states.tensorized_state import TensorizedState  # noqa: PLC0415
        from omnigibson.utils.usd_utils import ArticulatedObjectViewAPI, RigidContactAPI  # noqa: PLC0415

        sim = og.sim if sim is None else sim
        contact_api = RigidContactAPI if contact_api is None else contact_api
        articulated_api = ArticulatedObjectViewAPI if articulated_api is None else articulated_api
        tensorized_state = TensorizedState if tensorized_state is None else tensorized_state

    if getattr(wp_local, "_roboscope_pinned_staging_installed", False):
        return {"pinned_physx_staging": True, "already_installed": True}

    orig_sync = wp_local.synchronize_stream
    suppress_next_sync = [False]
    contact_staging: dict[int, tuple[Any, ...]] = {}
    staged_steps = [0]
    n_steps_cpu_t = th_local.zeros(1, dtype=th_local.int32, pin_memory=True)
    n_steps_cpu_wp = wp_local.from_torch(n_steps_cpu_t, dtype=wp_local.int32)
    joint_staging: dict[str, Any] = {"key": None, "t": None, "wp": None}

    def wrapped_sync(stream: Any = None) -> Any:
        if suppress_next_sync[0]:
            suppress_next_sync[0] = False
            return None
        return orig_sync(stream)

    def _ensure_contact_staging(scene_idx: int) -> tuple[Any, ...]:
        p_imp = contact_api._PENDING_IMPULSES[scene_idx]
        p_nf = contact_api._PENDING_NET_FORCES[scene_idx]
        p_tr = contact_api._PENDING_TRANSFORMS[scene_idx]
        key = (id(p_imp), tuple(p_imp.shape), id(p_nf), id(p_tr))
        entry = contact_staging.get(scene_idx)
        if entry is not None and entry[0] == key:
            return entry
        imp_t = th_local.empty(p_imp.shape, dtype=th_local.float32, pin_memory=True)
        nf_t = th_local.empty(p_nf.shape, dtype=th_local.float32, pin_memory=True)
        tr_t = th_local.empty(p_tr.shape, dtype=th_local.float32, pin_memory=True)
        entry = (
            key,
            imp_t,
            wp_local.from_torch(imp_t, dtype=wp_local.float32),
            nf_t,
            wp_local.from_torch(nf_t, dtype=wp_local.float32),
            tr_t,
            wp_local.from_torch(tr_t, dtype=wp_local.float32),
        )
        contact_staging[scene_idx] = entry
        return entry

    def opt_contact_read_from_physx() -> None:
        assert sim.currently_stepping, "read_from_physx must be called during a physics step"
        pending = contact_api._PENDING_STEPS
        assert pending < sim.n_physics_timesteps_per_render, "Pending steps buffer is full"
        scene_idx_list = list(contact_api._CONTACT_VIEW.keys())
        dt = sim.get_physics_dt()
        step = contact_api._PENDING_STEPS
        for scene_idx in scene_idx_list:
            try:
                src_impulses = contact_api._CONTACT_VIEW[scene_idx].get_contact_force_matrix(dt=dt)
                src_net_forces = contact_api._CONTACT_VIEW[scene_idx].get_net_contact_forces(dt=dt)
                src_transforms = contact_api._RIGID_BODY_VIEW[scene_idx].get_transforms()
            except Exception:
                continue
            _, imp_t, _, nf_t, _, tr_t, _ = _ensure_contact_staging(scene_idx)
            imp_t[step].copy_(src_impulses)
            nf_t[step].copy_(src_net_forces)
            tr_t[step].copy_(src_transforms)
        if scene_idx_list:
            contact_api._PENDING_STEPS += 1
            staged_steps[0] = contact_api._PENDING_STEPS
        suppress_next_sync[0] = True

    def flush_staged_contacts() -> None:
        n = staged_steps[0]
        if n <= 0:
            return
        staged_steps[0] = 0
        for scene_idx in list(contact_api._CONTACT_VIEW.keys()):
            entry = contact_staging.get(scene_idx)
            if entry is None:
                continue
            _, _, imp_wp, _, nf_wp, _, tr_wp = entry
            p_imp = contact_api._PENDING_IMPULSES.get(scene_idx)
            if p_imp is None or id(p_imp) != entry[0][0]:
                continue
            max_n = int(p_imp.shape[0])
            if n >= max_n:
                wp_local.copy(contact_api._PENDING_IMPULSES_WP[scene_idx], imp_wp)
                wp_local.copy(contact_api._PENDING_NET_FORCES_WP[scene_idx], nf_wp)
                wp_local.copy(contact_api._PENDING_TRANSFORMS_WP[scene_idx], tr_wp)
            else:
                wp_local.copy(contact_api._PENDING_IMPULSES_WP[scene_idx][:n], imp_wp[:n])
                wp_local.copy(contact_api._PENDING_NET_FORCES_WP[scene_idx][:n], nf_wp[:n])
                wp_local.copy(contact_api._PENDING_TRANSFORMS_WP[scene_idx][:n], tr_wp[:n])
        if contact_api._N_STEPS_GPU is not None:
            n_steps_cpu_t[0] = n
            wp_local.copy(contact_api._N_STEPS_GPU, n_steps_cpu_wp)

    @classmethod
    def opt_art_read_from_physx(cls: Any) -> None:
        suppress_next_sync[0] = False
        if cls._VIEW is not None and cls._JOINT_POSITIONS is not None:
            positions = cls._VIEW.get_dof_positions()
            key = (id(cls._JOINT_POSITIONS), tuple(positions.shape), positions.dtype)
            if joint_staging["key"] != key:
                jt = th_local.empty(positions.shape, dtype=positions.dtype, pin_memory=True)
                joint_staging["key"] = key
                joint_staging["t"] = jt
                joint_staging["wp"] = wp_local.from_torch(jt)
            joint_staging["t"].copy_(positions)
            wp_local.copy(cls._JOINT_POSITIONS, joint_staging["wp"])
        flush_staged_contacts()
        if not tensorized_state.graph_dirty and getattr(sim, "_state_graph", None) is not None:
            suppress_next_sync[0] = True

    wp_local.synchronize_stream = wrapped_sync
    wp_local._roboscope_pinned_staging_installed = True
    contact_api.read_from_physx = opt_contact_read_from_physx
    articulated_api.read_from_physx = opt_art_read_from_physx
    return {"pinned_physx_staging": True}
