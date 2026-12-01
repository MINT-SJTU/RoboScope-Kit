# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for lossless BEHAVIOR Isaac Sim optimizations and batched multi-instance workers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roboscope_kit import ActionChunk, BenchmarkName, EpisodeContext
from roboscope_kit.runtime.benchmarks.behavior.adapter import (
    BehaviorBenchmarkAdapter,
    BehaviorRuntimeConfig,
    _split_task_batches,
)
from roboscope_kit.runtime.benchmarks.behavior.isaac_opt import (
    install_assisted_grasping_shortcircuit,
    install_nonquery_obs_skip,
)
from roboscope_kit.runtime.benchmarks.behavior.tasks import ACTION_DIM, CAMERA_POSES_DIM, PROPRIOCEPTION_DIM
from roboscope_kit.runtime.benchmarks.behavior.worker import (
    KitPolicyBridge,
    _item_instances,
    observation_keys,
)


def test_split_task_batches_single_and_multi() -> None:
    assert _split_task_batches(1, 1, 1) == [([0], 1)]
    assert _split_task_batches(4, 1, 1) == [([0], 1), ([1], 1), ([2], 1), ([3], 1)]
    assert _split_task_batches(4, 4, 4) == [([0, 1, 2, 3], 4)]
    assert _split_task_batches(10, 4, 8) == [([0, 1, 2, 3, 4, 5, 6, 7], 4), ([8, 9], 2)]
    assert _split_task_batches(10, 1, 10) == [(list(range(10)), 1)]
    assert _split_task_batches(5, 4, 5) == [([0, 1, 2, 3], 4), ([4], 1)]


def test_adapter_work_items_multi_env_and_single_env(tmp_path: Path) -> None:
    cfg_single = BehaviorRuntimeConfig(
        python=tmp_path / "python",
        data_path=tmp_path / "data",
        suite="challenge_2026_rgb224",
        tasks=("turning_on_radio",),
        instances_per_task=2,
        envs_per_worker=1,
        instances_per_worker=1,
    )
    items_single = BehaviorBenchmarkAdapter(cfg_single).work_items()
    assert len(items_single) == 2
    assert items_single[0].payload == {"task": "turning_on_radio", "instance_index": 0}
    assert _item_instances(items_single[0].payload) == ([0], 1)

    cfg_batched = BehaviorRuntimeConfig(
        python=tmp_path / "python",
        data_path=tmp_path / "data",
        suite="challenge_2026_rgb224",
        tasks=("turning_on_radio",),
        instances_per_task=4,
        envs_per_worker=4,
        instances_per_worker=4,
    )
    items_batched = BehaviorBenchmarkAdapter(cfg_batched).work_items()
    assert len(items_batched) == 1
    assert items_batched[0].expected_results == 4
    assert items_batched[0].payload == {
        "task": "turning_on_radio",
        "instance_indices": [0, 1, 2, 3],
        "num_envs": 4,
    }
    assert _item_instances(items_batched[0].payload) == ([0, 1, 2, 3], 4)


def test_assisted_grasping_shortcircuit_and_epoch_cache() -> None:
    contact_calls: list[str] = []
    raycast_calls: list[str] = []
    contact_state = {"left": (set(), {}), "right": ({"/obj/link"}, {"/obj/link": {"/robot/f"}})}

    class FakeRobot:
        default_arm = "left"

        def _find_gripper_contacts(self, arm: str = "default"):
            contact_calls.append(arm)
            return contact_state[arm]

        def _find_gripper_raycast_collisions(self, arm: str = "default"):
            raycast_calls.append(arm)
            return {"/obj/link"}

    robot = FakeRobot()
    sim = SimpleNamespace(_non_physics_step=lambda: None)
    evaluator = SimpleNamespace(
        instance_eval_states=[SimpleNamespace(env_accessor=SimpleNamespace(robot=robot))]
    )
    install_assisted_grasping_shortcircuit(evaluator, sim=sim)

    # Four substeps within the same render step: contacts queried once per arm; left raycast skipped!
    for _ in range(4):
        c_l, _ = robot._find_gripper_contacts("left")
        assert c_l == set()
        assert robot._find_gripper_raycast_collisions("left") == set()
        c_r, _ = robot._find_gripper_contacts("right")
        assert c_r == {"/obj/link"}
        assert robot._find_gripper_raycast_collisions("right") == {"/obj/link"}

    assert contact_calls == ["left", "right"]
    assert raycast_calls == ["right", "right", "right", "right"]

    # After _non_physics_step, epoch advances and contact cache refreshes.
    sim._non_physics_step()
    contact_state["left"] = ({"/mug/link"}, {"/mug/link": {"/robot/f"}})
    assert robot._find_gripper_contacts("left")[0] == {"/mug/link"}
    assert robot._find_gripper_raycast_collisions("left") == {"/obj/link"}
    assert contact_calls == ["left", "right", "left"]
    assert len(raycast_calls) == 5


def test_nonquery_obs_skip_respects_flags_and_bridge_state() -> None:
    calls = {"get_obs": 0, "preprocess": 0, "batch": 0}
    bridge = SimpleNamespace(skip_next_observation=False)

    def _make_ev(*, lights: bool = False, auto_reset: bool = False):
        def get_obs(env_indices=None):
            calls["get_obs"] += 1
            return [{"raw": 1}], [{}]

        def preproc(obs, st):
            calls["preprocess"] += 1
            return {"proc": 1}

        def batch():
            calls["batch"] += 1
            return {"batched": 1}

        return SimpleNamespace(
            num_envs=1,
            should_sync_lights=lights,
            env=SimpleNamespace(_automatic_reset=auto_reset, get_obs=get_obs),
            _preprocess_obs=preproc,
            _batch_obs=batch,
        )

    assert not install_nonquery_obs_skip(_make_ev(), bridge, write_video=True)
    assert not install_nonquery_obs_skip(_make_ev(lights=True), bridge, write_video=False)
    assert not install_nonquery_obs_skip(_make_ev(auto_reset=True), bridge, write_video=False)

    ev = _make_ev()
    assert install_nonquery_obs_skip(ev, bridge, write_video=False)
    st = SimpleNamespace(obs={"cached": 1})

    # Query step: runs real functions.
    bridge.skip_next_observation = False
    assert ev.env.get_obs()[0] == [{"raw": 1}]
    assert ev._preprocess_obs({}, st) == {"proc": 1}
    assert ev._batch_obs() == {"batched": 1}
    assert calls == {"get_obs": 1, "preprocess": 1, "batch": 1}

    # Replay step: skips all three.
    bridge.skip_next_observation = True
    assert ev.env.get_obs() == ([{}], [{}])
    assert ev._preprocess_obs({}, st) is st.obs
    assert ev._batch_obs() is None
    assert calls == {"get_obs": 1, "preprocess": 1, "batch": 1}


@dataclass
class _FakeEvalState:
    active: bool = True


def _fake_batched_obs(suite: str, num_envs: int) -> dict[str, np.ndarray]:
    keys = observation_keys(suite)
    out: dict[str, np.ndarray] = {}
    for feature, key in keys.items():
        if feature.startswith("images."):
            out[key] = np.zeros((num_envs, 224, 224, 4), dtype=np.uint8)
        elif feature == "state.task_id":
            out[key] = np.zeros((num_envs, 1), dtype=np.int64)
        elif feature == "state.proprioception":
            out[key] = np.zeros((num_envs, PROPRIOCEPTION_DIM), dtype=np.float32)
        elif feature == "state.camera_poses":
            out[key] = np.zeros((num_envs, CAMERA_POSES_DIM), dtype=np.float32)
    return out


def test_kit_policy_bridge_multi_env_chunking_and_early_finish() -> None:
    th = pytest.importorskip("torch")

    class FakeClient:
        def __init__(self) -> None:
            self.resets: list[str] = []
            self.acts: list[tuple[str, int]] = []

        def reset(self, ctx: EpisodeContext) -> None:
            self.resets.append(ctx.episode_id)

        def act(self, obs) -> ActionChunk:
            self.acts.append((obs.episode_id, obs.step))
            val = 1.0 if obs.episode_id.endswith("_0") else 2.0
            # Return 3-step action chunk
            return ActionChunk(actions=np.full((3, ACTION_DIM), val, dtype=np.float32))

    client = FakeClient()
    bridge = KitPolicyBridge(client, "challenge_2026_rgb224", num_envs=2)
    eval_states = [_FakeEvalState(active=True), _FakeEvalState(active=True)]
    ctxs = [
        EpisodeContext(episode_id="ep_0", task_id="turning_on_radio"),
        EpisodeContext(episode_id="ep_1", task_id="turning_on_radio"),
    ]
    bridge.start_batch(ctxs, eval_states=eval_states)
    bridge.reset()
    assert client.resets == ["ep_0", "ep_1"]

    obs = _fake_batched_obs("challenge_2026_rgb224", 2)

    # Step 0: both query (chunk size 3 -> 2 remaining -> skip_next_observation=True)
    act0 = bridge.forward(obs)
    assert isinstance(act0, th.Tensor) and tuple(act0.shape) == (2, ACTION_DIM)
    assert float(act0[0, 0]) == 1.0 and float(act0[1, 0]) == 2.0
    assert bridge.skip_next_observation is True

    # Step 1: obs can be None; pops 2nd action (1 remaining -> skip_next_observation=True)
    act1 = bridge.forward(None)
    assert float(act1[0, 0]) == 1.0 and float(act1[1, 0]) == 2.0
    assert bridge.skip_next_observation is True

    # Env 0 finishes early after step 1; step 2 pops env 1's last action (skip_next_observation=False).
    eval_states[0].active = False
    act2 = bridge.forward(None)
    assert float(act2[0, 0]) == 0.0 and float(act2[1, 0]) == 2.0
    assert bridge.skip_next_observation is False

    # Step 3: only env 1 queries again!
    act3 = bridge.forward(obs)
    assert float(act3[0, 0]) == 0.0 and float(act3[1, 0]) == 2.0
    assert bridge.steps == [2, 4]
    assert bridge.queries_per_env == [1, 2]
    assert client.acts == [("ep_0", 0), ("ep_1", 0), ("ep_1", 3)]


def test_order_tasks_for_cache_and_balance_interleaves_heavy_and_light() -> None:
    from roboscope_kit.runtime.benchmarks.behavior.adapter import _order_tasks_for_cache_and_balance
    from roboscope_kit.runtime.benchmarks.behavior.tasks import MAX_STEPS, TASK_NAMES, TASK_SCENES

    single = ("turning_on_radio", "sweeping_garage", "hanging_pictures")
    assert _order_tasks_for_cache_and_balance(single) == [
        "sweeping_garage",
        "hanging_pictures",
        "turning_on_radio",
    ]

    short8 = (
        "turning_on_radio",
        "hanging_pictures",
        "installing_smoke_detectors",
        "make_microwave_popcorn",
        "sweeping_garage",
        "installing_a_modem",
        "make_cabinet_doors",
        "composting_waste",
    )
    ordered = _order_tasks_for_cache_and_balance(short8)
    assert set(ordered) == set(short8)
    assert len(ordered) == len(short8)
    assert ordered[0] == "sweeping_garage"
    assert ordered[1] == "composting_waste"
    assert ordered[2] == "make_microwave_popcorn"
    assert ordered[3] == "make_cabinet_doors"

    full = _order_tasks_for_cache_and_balance(TASK_NAMES)
    assert set(full) == set(TASK_NAMES)
    assert len(full) == len(TASK_NAMES)
    seen_steps: dict[str, int] = {}
    remaining_per_scene: dict[str, int] = {}
    for task in full:
        scene = TASK_SCENES[task]
        remaining_per_scene[scene] = remaining_per_scene.get(scene, 0) + 1
    active: set[str] = set()
    for task in full:
        scene = TASK_SCENES[task]
        if scene in seen_steps:
            assert MAX_STEPS[task] <= seen_steps[scene]
        seen_steps[scene] = MAX_STEPS[task]
        active.add(scene)
        assert len(active) <= 2, f"Too many active scenes: {active}"
        remaining_per_scene[scene] -= 1
        if remaining_per_scene[scene] == 0:
            active.remove(scene)


def test_factory_uses_manifest_instances_per_worker_but_probe_forces_one(tmp_path: Path) -> None:
    import json

    from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
    from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
    from roboscope_kit.runtime.benchmarks.behavior.factory import BehaviorBenchmarkFactory

    py = tmp_path / "python"
    py.write_text("", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    manifest_file = tmp_path / "benchmark-manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "supported_benchmarks": ["behavior"],
                "protocol_versions": {"behavior": "behavior-challenge-2026-v1"},
                "supported_suites": {"behavior": ["challenge_2026_rgb224"]},
                "runtime": {"python": "python", "data": "data"},
                "defaults": {"episodes": 10, "instances_per_worker": 5},
                "benchmark_protocols": {},
            }
        ),
        encoding="utf-8",
    )
    manifest = load_benchmark_manifest(manifest_file)
    req = BenchmarkRunRequest(
        benchmark=BenchmarkName.BEHAVIOR,
        suite="challenge_2026_rgb224",
        checkpoint_path=tmp_path / "ckpt",
        output_dir=tmp_path / "out",
        episodes=None,
        quick_test=False,
    )
    factory = BehaviorBenchmarkFactory()
    full_adapter = factory.create(req, manifest)
    assert full_adapter.config.instances_per_worker == 5
    assert len(full_adapter.work_items()) == 200

    probe_adapter = factory.create_probe(req, manifest, concurrency=4)
    assert probe_adapter.config.instances_per_worker == 1
    assert all(item.expected_results == 1 for item in probe_adapter.work_items())


def test_pinned_physx_staging_suppresses_redundant_syncs_and_flushes_exact() -> None:
    th = pytest.importorskip("torch")
    from roboscope_kit.runtime.benchmarks.behavior.isaac_opt_warp import install_pinned_physx_staging

    sync_calls: list[str] = []

    class FakeWP:
        float32 = "f32"
        int32 = "i32"

        @staticmethod
        def from_torch(t, dtype=None):
            return t

        @staticmethod
        def copy(dst, src):
            dst.copy_(src)

        @staticmethod
        def synchronize_stream(stream=None):
            sync_calls.append("sync")

        @staticmethod
        def get_stream():
            return "s0"

    class FakeContactView:
        def __init__(self) -> None:
            self.step = 0

        def get_contact_force_matrix(self, dt: float):
            self.step += 1
            return th.full((2, 3, 3), float(self.step), dtype=th.float32)

        def get_net_contact_forces(self, dt: float):
            return th.full((2, 3), float(self.step) * 10.0, dtype=th.float32)

    class FakeBodyView:
        def __init__(self, cv: FakeContactView) -> None:
            self.cv = cv

        def get_transforms(self):
            return th.full((2, 7), float(self.cv.step) * 0.5, dtype=th.float32)

    cv = FakeContactView()
    p_imp = th.zeros((4, 2, 3, 3), dtype=th.float32)
    p_nf = th.zeros((4, 2, 3), dtype=th.float32)
    p_tr = th.zeros((4, 2, 7), dtype=th.float32)
    n_steps_gpu = th.zeros((1,), dtype=th.int32)
    contact_api = SimpleNamespace(
        _PENDING_STEPS=0,
        _CONTACT_VIEW={0: cv},
        _RIGID_BODY_VIEW={0: FakeBodyView(cv)},
        _PENDING_IMPULSES={0: p_imp},
        _PENDING_NET_FORCES={0: p_nf},
        _PENDING_TRANSFORMS={0: p_tr},
        _PENDING_IMPULSES_WP={0: p_imp},
        _PENDING_NET_FORCES_WP={0: p_nf},
        _PENDING_TRANSFORMS_WP={0: p_tr},
        _N_STEPS_GPU=n_steps_gpu,
    )

    class FakeArtAPI:
        _VIEW = SimpleNamespace(get_dof_positions=lambda: th.tensor([[1.5, -2.5]], dtype=th.float32))
        _JOINT_POSITIONS = th.zeros((1, 2), dtype=th.float32)

        @classmethod
        def read_from_physx(cls):
            raise AssertionError("should be wrapped")

    sim = SimpleNamespace(
        currently_stepping=True,
        n_physics_timesteps_per_render=4,
        get_physics_dt=lambda: 1.0 / 120.0,
        _state_graph=object(),
    )
    ts = SimpleNamespace(graph_dirty=False)
    wp_fake = FakeWP()

    orig_empty = th.empty
    orig_zeros = th.zeros

    def _cpu_empty(*a, **kw):
        kw.pop("pin_memory", None)
        return orig_empty(*a, **kw)

    def _cpu_zeros(*a, **kw):
        kw.pop("pin_memory", None)
        return orig_zeros(*a, **kw)

    th.empty, th.zeros = _cpu_empty, _cpu_zeros
    try:
        res = install_pinned_physx_staging(
            sim=sim,
            wp_mod=wp_fake,
            th_mod=th,
            contact_api=contact_api,
            articulated_api=FakeArtAPI,
            tensorized_state=ts,
        )
        assert res["pinned_physx_staging"] is True

        for _ in range(4):
            contact_api.read_from_physx()
            wp_fake.synchronize_stream(wp_fake.get_stream())
        assert sync_calls == []
        assert contact_api._PENDING_STEPS == 4

        FakeArtAPI.read_from_physx()
        wp_fake.synchronize_stream(wp_fake.get_stream())
        assert sync_calls == []
        assert int(n_steps_gpu[0]) == 4
        assert float(p_imp[3, 0, 0, 0]) == 4.0
        assert float(p_nf[2, 0, 0]) == 30.0
        assert float(p_tr[1, 0, 0]) == 1.0
        assert th.allclose(FakeArtAPI._JOINT_POSITIONS, th.tensor([[1.5, -2.5]]))

        wp_fake.synchronize_stream(wp_fake.get_stream())
        assert sync_calls == ["sync"]

        ts.graph_dirty = True
        contact_api._PENDING_STEPS = 0
        contact_api.read_from_physx()
        wp_fake.synchronize_stream(wp_fake.get_stream())
        FakeArtAPI.read_from_physx()
        wp_fake.synchronize_stream(wp_fake.get_stream())
        assert sync_calls == ["sync", "sync"]
    finally:
        th.empty, th.zeros = orig_empty, orig_zeros


def test_configure_simulation_app_trims_kit_and_sets_lossless_vram_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from roboscope_kit.runtime.benchmarks.behavior.isaac_opt import configure_simulation_app
    from roboscope_kit.runtime.benchmarks.behavior.worker import use_texture_cache

    captured: list[tuple[dict, str, bool]] = []

    class FakeSimApp:
        def __init__(self, launch_config: dict | None = None, experience: str = "") -> None:
            exp_exists = Path(experience).is_file() if experience else False
            captured.append((dict(launch_config or {}), experience, exp_exists))

    fake_mod = SimpleNamespace(SimulationApp=FakeSimApp)
    monkeypatch.setitem(sys.modules, "isaacsim", fake_mod)

    exp_dir = tmp_path / "apps"
    exp_dir.mkdir()
    og_kit = exp_dir / "omnigibson_5_1_0.kit"
    og_kit.write_text("[package]\n", encoding="utf-8")

    # Optimized worker path: 64x64 hidden window, VRAM GC args, trimmed .kit created & unlinked
    configure_simulation_app(tmp_path / "cache", kit_cpu_threads=3, physx_threads=2)
    fake_mod.SimulationApp({"headless": True}, str(og_kit))
    cfg, exp, existed_during_init = captured[-1]
    assert cfg["width"] == 64 and cfg["height"] == 64
    assert cfg["window_width"] == 64 and cfg["window_height"] == 64
    assert cfg["limit_cpu_threads"] == 3
    assert cfg["disable_viewport_updates"] is True
    assert "--/rtx/hydra/mdlMaterialWarmup=false" in cfg["extra_args"]
    assert "--/rtx-transient/resourceallocator/gc/defer_release_ms=0" in cfg["extra_args"]
    assert "--/rtx-transient/scenedb/geometryUploadMemoryLimit=268435456" in cfg["extra_args"]
    assert existed_during_init is True
    assert Path(exp).name.startswith("omnigibson_5_1_0_headless_")
    assert not Path(exp).exists(), "temporary headless .kit should be cleaned up after init"

    # Non-matching experience (e.g. VR kit) falls back untouched
    vr_kit = exp_dir / "omnigibson_5_1_0_vr.kit"
    vr_kit.write_text("[package]\n", encoding="utf-8")
    fake_mod.SimulationApp({"headless": True}, str(vr_kit))
    assert captured[-1][1] == str(vr_kit)

    # Unoptimized use_texture_cache leaves window/VRAM/kit trimming off
    fake_mod.SimulationApp = FakeSimApp
    use_texture_cache(tmp_path / "cache2")
    fake_mod.SimulationApp({"headless": True}, str(og_kit))
    raw_cfg, raw_exp, _ = captured[-1]
    assert "width" not in raw_cfg
    assert raw_exp == str(og_kit)
    assert "--/rtx/hydra/mdlMaterialWarmup=false" not in raw_cfg["extra_args"]


def test_install_cuda_rgb_annotator_wraps_rgb_only_and_is_idempotent() -> None:
    import contextlib

    from roboscope_kit.runtime.benchmarks.behavior.isaac_opt import install_cuda_rgb_annotator

    calls: list[tuple] = []

    class FakeAnn:
        def __init__(self, name: str, device: str, do_array_copy: bool) -> None:
            self.name = name
            self.device = device
            self.do_array_copy = do_array_copy
            self.attached = None

        def attach(self, products) -> None:
            self.attached = products

    class FakeRegistry:
        @staticmethod
        def get_annotator(name: str, *, device: str = "cpu", do_array_copy: bool = True) -> FakeAnn:
            calls.append(("get_annotator", name, device, do_array_copy))
            return FakeAnn(name, device, do_array_copy)

    class FakeVisionSensor:
        raw_sensor_types = {"rgb": "rgb", "depth": "distance_to_camera"}

        def __init__(self) -> None:
            self._annotators: dict[str, object] = {"rgb": None, "depth": None}
            self._render_product = "rp0"

        def _add_modality_to_backend(self, modality: str) -> None:
            calls.append(("orig", modality))
            self._annotators[modality] = f"orig:{modality}"

    fake_sim = SimpleNamespace(editing_usd=contextlib.nullcontext)
    assert install_cuda_rgb_annotator(
        vision_sensor_cls=FakeVisionSensor, sim=fake_sim, annotator_registry=FakeRegistry
    )
    # Calling again is idempotent (must not double-wrap).
    assert install_cuda_rgb_annotator(
        vision_sensor_cls=FakeVisionSensor, sim=fake_sim, annotator_registry=FakeRegistry
    )

    sensor = FakeVisionSensor()
    sensor._add_modality_to_backend("rgb")
    sensor._add_modality_to_backend("depth")

    assert isinstance(sensor._annotators["rgb"], FakeAnn)
    assert sensor._annotators["rgb"].device == "cuda"
    assert sensor._annotators["rgb"].do_array_copy is False
    assert sensor._annotators["rgb"].attached == ["rp0"]
    assert sensor._annotators["depth"] == "orig:depth"
    assert calls == [("get_annotator", "rgb", "cuda", False), ("orig", "depth")]
