# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for lossless BEHAVIOR Isaac Sim optimizations and batched multi-instance workers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roboscope_kit import ActionChunk, EpisodeContext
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
