# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the StarVLA SimplerEnv Policy example (bare-CI compatible)."""

from __future__ import annotations

import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from roboscope_kit import (
    BenchmarkName,
    EpisodeContext,
    Observation,
    SessionContext,
    get_benchmark_spec,
    validate_action_chunk,
    validate_observation,
    validate_policy_capabilities,
)

STARVLA_DIR = Path(__file__).resolve().parents[3] / "examples" / "starvla"
if str(STARVLA_DIR) not in sys.path:
    sys.path.insert(0, str(STARVLA_DIR))

import starvla_policy  # noqa: E402
import starvla_simpler_policy  # noqa: E402


def _simpler_config(
    *,
    inference_overrides: dict[str, Any] | None = None,
    simpler_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    inference: dict[str, Any] = {
        "dtype": "bfloat16",
        "execute_horizon": 1,
        "inputs": {
            "images": ["images.primary"],
            "language": "language.instruction",
        },
        "kwargs": {"do_sample": False, "use_ddim": True, "num_ddim_steps": 10},
    }
    if inference_overrides:
        inference.update(inference_overrides)
    cfg: dict[str, Any] = {
        "framework": {
            "action_model": {
                "action_dim": 7,
                "action_horizon": 16,
            }
        },
        "inference": inference,
    }
    if simpler_overrides is not None:
        cfg["simpler_env"] = simpler_overrides
    return cfg


def _make_fake_run_dir(root: Path, *, stats_keys: tuple[str, ...] = ("oxe_bridge", "oxe_rt1")) -> Path:
    run_dir = root / "simpler-run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "steps_20000_pytorch_model.pt").write_bytes(b"placeholder")
    (run_dir / "config.yaml").write_text("unused: true\n", encoding="utf-8")
    (run_dir / "dataset_statistics.json").write_text(
        json.dumps({key: {} for key in stats_keys}),
        encoding="utf-8",
    )
    return run_dir


def test_parse_simpler_config_defaults_and_validation() -> None:
    default_cfg = starvla_simpler_policy.parse_simpler_config({})
    assert default_cfg == starvla_simpler_policy.SimplerEnvConfig(
        action_scale=1.0,
        action_ensemble=True,
        action_ensemble_horizon=None,
        adaptive_ensemble_alpha=0.1,
    )

    custom_cfg = starvla_simpler_policy.parse_simpler_config(
        {
            "simpler_env": {
                "action_scale": 1.5,
                "action_ensemble": False,
                "action_ensemble_horizon": 5,
                "adaptive_ensemble_alpha": 0.2,
            }
        }
    )
    assert custom_cfg.action_scale == 1.5
    assert custom_cfg.action_ensemble is False
    assert custom_cfg.action_ensemble_horizon == 5
    assert custom_cfg.adaptive_ensemble_alpha == 0.2

    with pytest.raises(ValueError, match="mapping"):
        starvla_simpler_policy.parse_simpler_config({"simpler_env": "bad"})
    with pytest.raises(ValueError, match="unknown"):
        starvla_simpler_policy.parse_simpler_config({"simpler_env": {"bad_key": 1}})
    with pytest.raises(ValueError, match="action_scale"):
        starvla_simpler_policy.parse_simpler_config({"simpler_env": {"action_scale": 0.0}})
    with pytest.raises(ValueError, match="action_ensemble"):
        starvla_simpler_policy.parse_simpler_config({"simpler_env": {"action_ensemble": "yes"}})
    with pytest.raises(ValueError, match="action_ensemble_horizon"):
        starvla_simpler_policy.parse_simpler_config({"simpler_env": {"action_ensemble_horizon": 0}})


def test_euler_sxyz_to_axangle_matches_rotation_matrix() -> None:
    rng = np.random.default_rng(13)
    angles = [
        (0.0, 0.0, 0.0),
        (0.25, -0.4, 0.7),
        (-1.2, 0.9, -2.1),
        (np.pi, 0.0, 0.0),
        (0.0, np.pi * 0.5, -0.3),
        *[(float(r), float(p), float(y)) for r, p, y in rng.uniform(-np.pi, np.pi, size=(20, 3))],
    ]
    for roll, pitch, yaw in angles:
        axis, angle = starvla_simpler_policy.euler_sxyz_to_axangle(roll, pitch, yaw)
        c, s = np.cos(angle), np.sin(angle)
        kx, ky, kz = axis
        skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
        rot_ax = np.eye(3) + s * skew + (1.0 - c) * (skew @ skew)

        cx, sx = np.cos(roll), np.sin(roll)
        cy, sy = np.cos(pitch), np.sin(pitch)
        cz, sz = np.cos(yaw), np.sin(yaw)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(rot_ax, rz @ ry @ rx, atol=1e-12)


def test_adaptive_ensembler_weights_and_window_alignment() -> None:
    ensembler = starvla_simpler_policy.AdaptiveEnsembler(pred_action_horizon=3, adaptive_ensemble_alpha=0.1)
    c0 = np.full((16, 7), 1.0, dtype=np.float64)
    c0[1] = 2.0
    c0[2] = 3.0
    out0 = ensembler.ensemble_action(c0)
    np.testing.assert_allclose(out0, c0[0], atol=1e-12)

    c1 = np.full((16, 7), 4.0, dtype=np.float64)
    out1 = ensembler.ensemble_action(c1)
    # Parallel positive vectors have cos_similarity ~ 1.0 -> equal weights -> mean(c0[1], c1[0]) = 3.0.
    np.testing.assert_allclose(out1, np.full(7, 3.0), atol=1e-6)

    ensembler.reset()
    assert len(ensembler.action_history) == 0


def _recorded_chunk(step: int, horizon: int = 16) -> np.ndarray:
    """Deterministic non-parallel float32 chunks with nonzero rotations and gripper crossings."""
    i = np.arange(horizon, dtype=np.float64)[:, None]
    d = np.arange(7, dtype=np.float64)[None, :]
    actions = np.empty((horizon, 7), dtype=np.float64)
    actions[:, :3] = 0.02 * np.sin(0.37 * step + 0.21 * i + 0.9 * d[:, :3])
    actions[:, 3:6] = 0.15 * np.cos(0.5 * step + 0.3 * i + 1.7 * d[:, 3:6])
    actions[:, 6] = 0.5 + 0.45 * np.sin(0.8 * step + 0.4 * i[:, 0])
    return actions.astype(np.float32)


# ``[world_vector, rot_axangle, gripper]`` that StarVLA fcb0075's SimplerEnv ``ModelClient.step``
# (default ensembler horizon, alpha 0.1, action_scale 1.0, transforms3d 0.4.2, numpy 1.24.4)
# returned for ``_recorded_chunk(step)`` served as the policy server's float32 actions.
WIDOWX_BRIDGE_EXPECTED = [
    [0.0, 0.015666538849473, 0.01947695203125477, 0.06246604232610149,
     0.12773328802901388, -0.0938465486696962, -1.0],
    [0.005700873211026192, 0.01850804127752781, 0.017308693379163742, 0.11141465633326458,
     0.08376297046025435, -0.13376006057967144, 1.0],
    [0.010867379605770111, 0.01974804699420929, 0.013683785684406757, 0.13974178100123066,
     0.026982716510654616, -0.14916094962498694, 1.0],
    [0.015043542720377445, 0.01929205283522606, 0.008940721862018108, 0.1445091657260022,
     -0.03150988228923491, -0.13895539875436652, 1.0],
    [0.017871767282485962, 0.017203493043780327, 0.003515960881486535, 0.12730964745602377,
     -0.08205670145017072, -0.10728597215813057, 1.0],
    [0.019125383347272873, 0.013673362322151661, -0.002126387320458889, 0.0925126556097851,
     -0.1179978424899107, -0.061217089281029195, 1.0],
    [0.018690772354602814, 0.008989880792796612, -0.0075143733993172646, 0.045673312188073384,
     -0.1353481159525249, -0.008558637771838256, -1.0],
    [0.01626967079937458, 0.002443496137857437, -0.013231869786977768, -0.01687846342076034,
     -0.13344798193005053, 0.0533608654125255, -1.0],
    [0.011595567688345909, -0.004568188451230526, -0.017274830490350723, -0.07834250096150275,
     -0.10256963825602285, 0.10487658538062258, -1.0],
    [0.005347369238734245, -0.010957385413348675, -0.018969809636473656, -0.12363328485347624,
     -0.04778088882941705, 0.1339599175653333, -1.0],
    [-0.0015231705037876964, -0.01577776111662388, -0.01809205673635006, -0.13954744472967195,
     0.01931049847799459, 0.1323229332282312, 1.0],
    [-0.008242624811828136, -0.0185263492166996, -0.014789704233407974, -0.11998153923493936,
     0.08407883402571663, 0.09791632697346549, 1.0],
]
# The instruction changes at step 6, as in the long-horizon drawer task.
GOOGLE_ROBOT_INSTRUCTIONS = ["open top drawer"] * 6 + ["place apple into top drawer"] * 6
GOOGLE_ROBOT_EXPECTED = [
    [0.0, 0.015666538849473, 0.01947695203125477, 0.06246604232610149,
     0.12773328802901388, -0.0938465486696962, 0.0],
    [0.005700873211026192, 0.01850804127752781, 0.017308693379163742, 0.11141465633326458,
     0.08376297046025435, -0.13376006057967144, -0.2490299940109253],
    [0.01222315151244402, 0.019934874027967453, 0.012560280039906502, 0.14474147674292154,
     0.01211887488229261, -0.15058290300292082, -0.4346132278442383],
    [0.0170911755412817, 0.01866363361477852, 0.006111823953688145, 0.1421521239532225,
     -0.06012304155073903, -0.1287596350687306, -0.3565688133239746],
    [0.019646022468805313, 0.01486615277826786, -0.001164123648777604, 0.10765780823983932,
     -0.11625531834661411, -0.07726286880911654, -0.0622173547744751],
    [0.019540993496775627, 0.009053470566868782, -0.008285537362098694, 0.05057461146478028,
     -0.14583544336202844, -0.01041579035573345, 0.2700255811214447],
    [0.01593131013214588, 0.00043181952787563205, -0.015394463203847408, -0.031397504891093754,
     -0.14080712345301025, 0.06982071859001962, 0.0],
    [0.011766726151108742, -0.005291886627674103, -0.018345706164836884, -0.0834478046330059,
     -0.11164100551737277, 0.1123713867312121, -0.10764321684837341],
    [0.005154977552592754, -0.011880947276949883, -0.019925609230995178, -0.13252421079813959,
     -0.05332637793483056, 0.1439855536848863, -0.411679208278656],
    [-0.0021571277175098658, -0.01686563901603222, -0.018810570240020752, -0.15070669134121675,
     0.01970122877460947, 0.14300395298254645, -0.7380310893058777],
    [-0.0091779213398695, -0.01956823095679283, -0.015149692073464394, -0.1298776903501511,
     0.0901746761799181, 0.10616796163514476, -0.7380310893058777],
    [-0.014956646598875523, -0.01962239295244217, -0.009438304230570793, -0.07329430083261924,
     0.13803258449144243, 0.0399389744174075, -0.7380310893058777],
]


@pytest.mark.parametrize(
    ("policy_setup", "instructions", "expected"),
    [
        ("widowx_bridge", ["put the spoon on the towel"] * 12, WIDOWX_BRIDGE_EXPECTED),
        ("google_robot", GOOGLE_ROBOT_INSTRUCTIONS, GOOGLE_ROBOT_EXPECTED),
    ],
)
def test_postprocessor_matches_values_recorded_from_upstream_model_client(
    policy_setup: str, instructions: list[str], expected: list[list[float]]
) -> None:
    post = starvla_simpler_policy.SimplerEnvPostprocessor(
        default_policy_setup=policy_setup, action_horizon=16
    )
    post.reset_episode("ep", {"policy_setup": policy_setup})
    got = np.concatenate(
        [
            post.step(episode_id="ep", instruction=instruction, raw_actions=_recorded_chunk(step))[:, :7]
            for step, instruction in enumerate(instructions)
        ]
    )
    np.testing.assert_allclose(got, np.asarray(expected), rtol=1e-6, atol=1e-8)


def test_ensembler_keeps_float32_and_rejects_a_window_longer_than_the_chunk() -> None:
    ensembler = starvla_simpler_policy.AdaptiveEnsembler(pred_action_horizon=7, adaptive_ensemble_alpha=0.1)
    out = ensembler.ensemble_action(_recorded_chunk(0))
    assert out.dtype == np.float32

    with pytest.raises(ValueError, match=r"action_ensemble_horizon \(7\).*action_horizon \(4\)"):
        starvla_simpler_policy.SimplerEnvPostprocessor(default_policy_setup="widowx_bridge", action_horizon=4)
    with pytest.raises(ValueError, match=r"action_ensemble_horizon \(9\)"):
        starvla_simpler_policy.SimplerEnvPostprocessor(
            default_policy_setup="google_robot", action_horizon=8, action_ensemble_horizon=9
        )
    # Without ensembling only the first action of each chunk is used.
    starvla_simpler_policy.SimplerEnvPostprocessor(
        default_policy_setup="widowx_bridge", action_horizon=4, action_ensemble=False
    )


def test_postprocessor_widowx_google_sticky_gripper_and_episode_isolation() -> None:
    post = starvla_simpler_policy.SimplerEnvPostprocessor(
        default_policy_setup="widowx_bridge",
        action_horizon=16,
        action_scale=2.0,
        action_ensemble=False,
    )
    post.reset_episode("ep-w", {"policy_setup": "widowx_bridge"})
    post.reset_episode("ep-g", {"policy_setup": "google_robot"})

    raw_open = np.zeros((16, 7), dtype=np.float64)
    raw_open[0] = [0.1, -0.2, 0.3, 0.0, 0.0, 0.0, 0.8]
    out_w = post.step(episode_id="ep-w", instruction="put carrot on plate", raw_actions=raw_open)
    assert out_w.shape == (1, 8)
    assert out_w.dtype == np.float64
    np.testing.assert_allclose(out_w[0, :3], [0.2, -0.4, 0.6], atol=1e-12)
    assert out_w[0, 6] == 1.0
    assert out_w[0, 7] == 0.0

    raw_close = np.zeros((16, 7), dtype=np.float64)
    raw_close[0, 6] = 0.2
    out_w2 = post.step(episode_id="ep-w", instruction="put carrot on plate", raw_actions=raw_close)
    assert out_w2[0, 6] == -1.0

    # Google Robot: first step initializes previous_gripper_action and outputs 0.0.
    def _grip(val: float) -> np.ndarray:
        arr = np.zeros((16, 7), dtype=np.float64)
        arr[0, 6] = val
        return arr

    out_g0 = post.step(episode_id="ep-g", instruction="open top drawer", raw_actions=_grip(1.0))
    assert out_g0[0, 6] == pytest.approx(0.0, abs=1e-12)

    # Flip from 1.0 -> 0.0 triggers sticky gripper (+1.0) for 10 steps regardless of intermediate inputs.
    for step_idx in range(10):
        out_g = post.step(
            episode_id="ep-g",
            instruction="open top drawer",
            raw_actions=_grip(0.0 if step_idx == 0 else 0.9),
        )
        assert out_g[0, 6] == pytest.approx(1.0, abs=1e-12)

    # Step 11: sticky cleared; previous_gripper_action == 0.0 so raw 0.2 -> relative -0.2.
    out_g11 = post.step(episode_id="ep-g", instruction="open top drawer", raw_actions=_grip(0.2))
    assert out_g11[0, 6] == pytest.approx(-0.2, abs=1e-12)

    # Long-horizon instruction transition resets Google Robot gripper state.
    out_g_subtask = post.step(
        episode_id="ep-g",
        instruction="place apple into top drawer",
        raw_actions=_grip(0.9),
    )
    assert out_g_subtask[0, 6] == pytest.approx(0.0, abs=1e-12)

    post.end_episode("ep-w")
    assert "ep-w" not in post.episodes
    assert "ep-g" in post.episodes
    with pytest.raises(RuntimeError, match="unknown episode"):
        post.step(episode_id="ep-w", instruction="put carrot on plate", raw_actions=raw_open)


@pytest.mark.parametrize(
    ("suite", "expected_unnorm_key", "expected_setup", "image_shape"),
    [
        ("widowx_visual_matching", "oxe_bridge", "widowx_bridge", (480, 640, 3)),
        ("google_robot_visual_matching", "oxe_rt1", "google_robot", (512, 640, 3)),
        ("google_robot_variant_aggregation", "oxe_rt1", "google_robot", (512, 640, 3)),
    ],
)
def test_starvla_simpler_policy_lifecycle_across_all_suites(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    suite: str,
    expected_unnorm_key: str,
    expected_setup: str,
    image_shape: tuple[int, int, int],
) -> None:
    run_dir = _make_fake_run_dir(tmp_path)
    pred_chunk = np.zeros((1, 16, 7), dtype=np.float32)
    pred_chunk[0, :, :3] = [0.05, -0.02, 0.01]
    pred_chunk[0, :, 3:6] = [0.1, -0.1, 0.2]
    pred_chunk[0, :, 6] = 0.8

    class _FakeFramework:
        def predict_action(self, *, examples: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
            assert len(examples) == 1
            return {"normalized_actions": pred_chunk}

    class _FakeNormProcessor:
        def unapply_actions(self, normalized: np.ndarray) -> np.ndarray:
            assert normalized.shape == (16, 7)
            return normalized

    fake_cfg = _simpler_config(
        simpler_overrides={"action_scale": 1.0, "action_ensemble": True, "adaptive_ensemble_alpha": 0.1}
    )
    monkeypatch.setitem(
        sys.modules,
        "starvla_base_assets",
        SimpleNamespace(ensure_starvla_base_model=lambda path: path),
    )
    monkeypatch.setitem(
        sys.modules,
        "starvla_full_checkpoint",
        SimpleNamespace(
            load_full_checkpoint=lambda _path: SimpleNamespace(
                framework=_FakeFramework(),
                config=fake_cfg,
                norm_stats={"oxe_bridge": {}, "oxe_rt1": {}},
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            inference_mode=lambda: nullcontext(),
            cuda=SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
        ),
    )

    policy = starvla_simpler_policy.StarVLASimplerPolicy()
    resolved_unnorm_keys: list[str | None] = []

    def _fake_parent_init(self_obj: Any, _ckpt: Path, loaded: Any, config: Any) -> None:
        resolved_unnorm_keys.append(config.unnorm_key)
        self_obj.framework = loaded.framework
        self_obj.norm_processor = _FakeNormProcessor()
        self_obj.config = config

    monkeypatch.setattr(starvla_simpler_policy.StarVLAPolicy, "_initialize_runtime", _fake_parent_init)

    spec = get_benchmark_spec(BenchmarkName.SIMPLER_ENV, suite)
    caps = policy.load(SessionContext(session_id=f"s-{suite}", checkpoint_path=str(run_dir), benchmark=spec))
    try:
        policy.image_preprocessor = lambda image: image
        validate_policy_capabilities(spec, caps)
        assert resolved_unnorm_keys == [expected_unnorm_key]
        assert caps.supported_benchmarks == ("simpler_env",)
        assert caps.supported_suites == {"simpler_env": (suite,)}
        assert caps.required_features == ("images.primary", "language.instruction")
        assert caps.max_batch_size == 1
        assert caps.supported_action_chunk_sizes == (1,)
        assert caps.action_representations == {"simpler_env": "simpler_env.ee-delta-axangle-v1"}
        assert caps.observation_strides == {"simpler_env": 1}

        ep = EpisodeContext(
            episode_id=f"ep-{suite}-0",
            task_id="demo_task",
            metadata={"policy_setup": expected_setup},
        )
        policy.reset(ep)
        obs = Observation(
            episode_id=ep.episode_id,
            step=0,
            features={
                "images.primary": np.zeros(image_shape, dtype=np.uint8),
                "language.instruction": "put spoon on towel",
            },
        )
        validate_observation(obs, spec, caps)
        chunk = policy.act(obs)
        validate_action_chunk(chunk, spec)
        assert chunk.actions.shape == (1, 8)
        assert chunk.actions.dtype == np.float64
        assert chunk.actions[0, 7] == 0.0
        if expected_setup == "widowx_bridge":
            assert chunk.actions[0, 6] == 1.0
        else:
            assert chunk.actions[0, 6] == 0.0
        policy.end_episode(ep.episode_id)
    finally:
        policy.unload()
    assert policy.postprocessor is None


def test_starvla_simpler_policy_rejects_wrong_benchmark_and_bad_configs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    policy = starvla_simpler_policy.StarVLASimplerPolicy()
    libero_spec = get_benchmark_spec(BenchmarkName.LIBERO, "libero_10")
    with pytest.raises(ValueError, match="StarVLASimplerPolicy serves simpler_env"):
        policy.load(SessionContext(session_id="bad", checkpoint_path=str(tmp_path), benchmark=libero_spec))

    run_dir = _make_fake_run_dir(tmp_path)
    simpler_spec = get_benchmark_spec(BenchmarkName.SIMPLER_ENV, "widowx_visual_matching")
    monkeypatch.setitem(
        sys.modules,
        "starvla_base_assets",
        SimpleNamespace(ensure_starvla_base_model=lambda path: path),
    )

    bad_configs = [
        _simpler_config(inference_overrides={"execute_horizon": 4}),
        _simpler_config(inference_overrides={"max_batch_size": 2}),
        _simpler_config(
            inference_overrides={
                "inputs": {
                    "images": ["images.primary"],
                    "language": "language.instruction",
                    "state": "state.joints",
                }
            }
        ),
        _simpler_config(
            inference_overrides={
                "action_transforms": [
                    {"operation": "threshold", "index": 6, "threshold": 0.5, "below": -1.0, "above": 1.0}
                ]
            }
        ),
        # The ensembler window may not exceed the 16-step predicted chunk.
        _simpler_config(simpler_overrides={"action_ensemble_horizon": 17}),
    ]
    for idx, bad_cfg in enumerate(bad_configs):
        monkeypatch.setitem(
            sys.modules,
            "starvla_full_checkpoint",
            SimpleNamespace(
                load_full_checkpoint=lambda _path, cfg=bad_cfg: SimpleNamespace(
                    framework=SimpleNamespace(),
                    config=cfg,
                    norm_stats={"oxe_bridge": {}},
                )
            ),
        )
        with pytest.raises(ValueError):
            policy.load(
                SessionContext(
                    session_id=f"bad-{idx}",
                    checkpoint_path=str(run_dir),
                    benchmark=simpler_spec,
                )
            )


def test_starvla_simpler_policy_fails_fast_when_suite_unnorm_key_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_dir = _make_fake_run_dir(tmp_path, stats_keys=("oxe_bridge",))
    monkeypatch.setitem(
        sys.modules,
        "starvla_base_assets",
        SimpleNamespace(ensure_starvla_base_model=lambda path: path),
    )

    # Missing oxe_rt1 on a Bridge-only checkpoint must fail fast instead of falling back to None.
    monkeypatch.setitem(
        sys.modules,
        "starvla_full_checkpoint",
        SimpleNamespace(
            load_full_checkpoint=lambda _path: SimpleNamespace(
                framework=SimpleNamespace(),
                config=_simpler_config(),
                norm_stats={"oxe_bridge": {}},
            )
        ),
    )
    policy = starvla_simpler_policy.StarVLASimplerPolicy()
    google_spec = get_benchmark_spec(BenchmarkName.SIMPLER_ENV, "google_robot_visual_matching")
    with pytest.raises(ValueError, match=r"oxe_rt1.*google_robot_visual_matching.*oxe_bridge"):
        policy.load(
            SessionContext(
                session_id="missing-rt1",
                checkpoint_path=str(run_dir),
                benchmark=google_spec,
            )
        )

    # Missing oxe_bridge on an RT-1-only checkpoint also fails fast and lists available keys.
    monkeypatch.setitem(
        sys.modules,
        "starvla_full_checkpoint",
        SimpleNamespace(
            load_full_checkpoint=lambda _path: SimpleNamespace(
                framework=SimpleNamespace(),
                config=_simpler_config(),
                norm_stats={"oxe_rt1": {}},
            )
        ),
    )
    widowx_spec = get_benchmark_spec(BenchmarkName.SIMPLER_ENV, "widowx_visual_matching")
    with pytest.raises(ValueError, match=r"oxe_bridge.*widowx_visual_matching.*oxe_rt1"):
        policy.load(
            SessionContext(
                session_id="missing-bridge",
                checkpoint_path=str(run_dir),
                benchmark=widowx_spec,
            )
        )

    # Explicit inference.unnorm_key overrides automatic suite resolution.
    resolved: list[str | None] = []

    def _fake_parent_init(self_obj: Any, _ckpt: Path, loaded: Any, config: Any) -> None:
        resolved.append(config.unnorm_key)
        self_obj.framework = loaded.framework
        self_obj.norm_processor = SimpleNamespace()
        self_obj.config = config

    monkeypatch.setattr(starvla_simpler_policy.StarVLAPolicy, "_initialize_runtime", _fake_parent_init)
    monkeypatch.setitem(
        sys.modules,
        "starvla_full_checkpoint",
        SimpleNamespace(
            load_full_checkpoint=lambda _path: SimpleNamespace(
                framework=SimpleNamespace(),
                config=_simpler_config(inference_overrides={"unnorm_key": "custom_bridge"}),
                norm_stats={"custom_bridge": {}},
            )
        ),
    )
    policy.load(
        SessionContext(
            session_id="explicit-override",
            checkpoint_path=str(run_dir),
            benchmark=widowx_spec,
        )
    )
    try:
        assert resolved == ["custom_bridge"]
    finally:
        policy.unload()


def test_starvla_simpler_policy_passes_the_action_noise_seeds_of_the_base_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=lambda: nullcontext()))
    config = starvla_policy.parse_inference_config(
        _simpler_config(inference_overrides={"action_noise_seed": 7})
    )
    received: list[list[int] | None] = []

    class _Framework:
        def predict_action(
            self, *, examples: list[dict[str, Any]], action_noise_seeds: list[int] | None = None, **_: Any
        ) -> dict[str, Any]:
            received.append(action_noise_seeds)
            return {"normalized_actions": np.stack([_recorded_chunk(0)] * len(examples))}

    class _NormProcessor:
        def unapply_actions(self, normalized: np.ndarray) -> np.ndarray:
            return normalized

    observation = Observation(
        episode_id="ep-0",
        step=3,
        features={
            "images.primary": np.zeros((480, 640, 3), dtype=np.uint8),
            "language.instruction": "put the spoon on the towel",
        },
    )
    simpler = starvla_simpler_policy.StarVLASimplerPolicy()
    simpler.postprocessor = starvla_simpler_policy.SimplerEnvPostprocessor(
        default_policy_setup="widowx_bridge", action_horizon=16
    )
    simpler.postprocessor.reset_episode("ep-0", {"policy_setup": "widowx_bridge"})
    for policy in (starvla_policy.StarVLAPolicy(), simpler):
        policy.framework = _Framework()
        policy.norm_processor = _NormProcessor()
        policy.config = config
        policy.image_preprocessor = lambda image: image
        policy.act(observation)

    key = json.dumps([7, "ep-0", 3]).encode()
    expected = [int.from_bytes(hashlib.sha256(key).digest()[:8], "big")]
    assert received == [expected, expected]


def test_simpler_env_demo_yaml_and_policy_contract_are_well_formed() -> None:
    demo_path = STARVLA_DIR / "simpler_env" / "demo.yaml"
    contract_path = STARVLA_DIR / "simpler_env" / "roboscope-policy.json"
    assert demo_path.is_file()
    assert contract_path.is_file()

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    assert contract["schema_version"] == 2
    assert set(contract.keys()) == {"schema_version", "command", "cwd"}
    assert contract["command"][1].endswith("examples/starvla/starvla_simpler_policy.py")

    text = demo_path.read_text(encoding="utf-8")
    assert "benchmark: simpler_env" in text
    assert "StarVLA/Qwen3VL-GR00T-Bridge-RT-1" in text
    assert "policy: starvla_simpler_policy.py" in text
    try:
        import yaml
    except ModuleNotFoundError:
        return
    demo = yaml.safe_load(text)
    assert demo["benchmark"] == "simpler_env"
    assert demo["suites"] == ["widowx_visual_matching"]
    assert len(demo["checkpoint"]["revision"]) == 40
    assert len(demo["starvla_revision"]) == 40
    merged = {
        "framework": {"action_model": {"action_dim": 7, "action_horizon": 16}},
        "inference": dict(demo["config"]["inference"]),
        "simpler_env": dict(demo["config"]["simpler_env"]),
    }
    parsed = starvla_simpler_policy.parse_simpler_config(merged)
    assert parsed.action_scale == 1.0
    assert parsed.action_ensemble is True
    assert parsed.adaptive_ensemble_alpha == pytest.approx(0.1)
