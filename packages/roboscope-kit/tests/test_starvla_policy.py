# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the StarVLA Policy example (RoboDojo, RoboCasa365, and shared contracts)."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from roboscope_kit import BenchmarkName, Observation, SessionContext, get_benchmark_spec

STARVLA_DIR = Path(__file__).resolve().parents[3] / "examples" / "starvla"
if str(STARVLA_DIR) not in sys.path:
    sys.path.insert(0, str(STARVLA_DIR))

import starvla_policy  # noqa: E402


def _base_config(**inference_overrides: Any) -> dict[str, Any]:
    inference: dict[str, Any] = {
        "dtype": "bfloat16",
        "unnorm_key": "arx_x5",
        "inputs": {
            "images": ["images.head", "images.left_wrist", "images.right_wrist"],
            "language": "language.instruction",
            "state": "state.joints",
        },
        "kwargs": {"do_sample": False},
    }
    inference.update(inference_overrides)
    return {
        "framework": {
            "action_model": {
                "action_dim": 14,
                "action_horizon": 50,
            }
        },
        "inference": inference,
    }


def test_parse_inference_config_defaults_and_execute_horizon() -> None:
    default_cfg = starvla_policy.parse_inference_config(_base_config())
    assert default_cfg.action_horizon == 50
    assert default_cfg.execute_horizon == 50
    assert default_cfg.inputs.state == ("state.joints",)
    assert default_cfg.inputs.required_features == (
        "images.head",
        "images.left_wrist",
        "images.right_wrist",
        "language.instruction",
        "state.joints",
    )

    sliced_cfg = starvla_policy.parse_inference_config(_base_config(execute_horizon=16))
    assert sliced_cfg.action_horizon == 50
    assert sliced_cfg.execute_horizon == 16


@pytest.mark.parametrize("bad_horizon", [0, -1, 51, True, "16"])
def test_parse_inference_config_rejects_invalid_execute_horizon(bad_horizon: Any) -> None:
    with pytest.raises(ValueError, match="execute_horizon"):
        starvla_policy.parse_inference_config(_base_config(execute_horizon=bad_horizon))


def test_parse_inference_config_accepts_list_and_omitted_state() -> None:
    robocasa365_state = [
        "state.base_position",
        "state.base_rotation",
        "state.end_effector_position_relative",
        "state.end_effector_rotation_relative",
        "state.gripper_qpos",
    ]
    cfg_with_list = starvla_policy.parse_inference_config(
        _base_config(
            inputs={
                "images": ["images.agentview_left"],
                "language": "language.instruction",
                "state": robocasa365_state,
            },
            execute_horizon=8,
            max_batch_size=5,
        )
    )
    assert cfg_with_list.inputs.state == tuple(robocasa365_state)
    assert cfg_with_list.max_batch_size == 5
    assert cfg_with_list.inputs.required_features == (
        "images.agentview_left",
        "language.instruction",
        *robocasa365_state,
    )

    cfg_without_state = starvla_policy.parse_inference_config(
        _base_config(
            inputs={
                "images": ["images.agentview_left"],
                "language": "language.instruction",
            }
        )
    )
    assert cfg_without_state.inputs.state == ()


@pytest.mark.parametrize(
    "bad_state",
    [
        "",
        [],
        ["state.joints", ""],
        ["state.joints", "state.joints"],
        ["images.head"],
        123,
    ],
)
def test_parse_inference_config_rejects_invalid_state_specs(bad_state: Any) -> None:
    with pytest.raises(ValueError):
        starvla_policy.parse_inference_config(
            _base_config(
                inputs={
                    "images": ["images.head"],
                    "language": "language.instruction",
                    "state": bad_state,
                }
            )
        )


@pytest.mark.parametrize(
    "benchmark_name",
    [
        "libero",
        "libero_pro",
        "libero_plus",
        "robotwin",
        "robodojo",
        "robocasa",
        "robocasa365",
        "calvin",
        "metaworld",
    ],
)
def test_image_preprocessor_registers_all_supported_benchmarks(benchmark_name: str) -> None:
    assert callable(starvla_policy._image_preprocessor(benchmark_name))


def test_metaworld_crop_and_resize_match_the_camera_the_checkpoint_was_trained_on() -> None:
    pytest.importorskip("PIL")
    from roboscope_kit.runtime.benchmarks.metaworld.agent import process_image
    from roboscope_kit.runtime.benchmarks.metaworld.config import default_evaluation_config

    default = default_evaluation_config()["cameras"][0]
    trained = {**default, "center_crop_ratio": 2 / 3, "output_width": 224, "output_height": 224}
    rendered = np.random.default_rng(0).integers(0, 256, (480, 480, 3), dtype=np.uint8)
    preprocess = starvla_policy._image_preprocessor("metaworld")
    assert np.array_equal(preprocess(process_image(rendered, default)), process_image(rendered, trained))
    with pytest.raises(ValueError, match="expects the default"):
        preprocess(process_image(rendered, trained))


def test_image_preprocessor_rejects_unknown_benchmark() -> None:
    with pytest.raises(ValueError, match="does not support benchmark"):
        starvla_policy._image_preprocessor("unknown_bench")


def test_prepare_state_skips_unrelated_composed_subtransforms_and_preserves_per_key_sincos() -> None:
    called: list[str] = []

    class _SinCosTransform:
        apply_to = [
            "state.base_position",
            "state.base_rotation",
            "state.end_effector_position_relative",
            "state.end_effector_rotation_relative",
            "state.gripper_qpos",
        ]

        def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
            called.append("state_sincos")
            out = dict(data)
            for key in self.apply_to:
                arr = np.asarray(out[key], dtype=np.float32)
                out[key] = np.concatenate([np.sin(arr), np.cos(arr)], axis=-1)
            return out

    class _ActionOnlyTransform:
        apply_to = ["action.end_effector_position", "action.gripper_close"]

        def __call__(self, _data: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError("action-only sub-transform must not run on state-only dict")

    class _VideoOnlyTransform:
        apply_to = ["video.robot0_agentview_left"]

        def __call__(self, _data: dict[str, Any]) -> dict[str, Any]:
            raise AssertionError("video-only sub-transform must not run on state-only dict")

    norm_processor = SimpleNamespace(
        state_keys=[
            "state.base_position",
            "state.base_rotation",
            "state.end_effector_position_relative",
            "state.end_effector_rotation_relative",
            "state.gripper_qpos",
        ],
        _state_key_dims={
            "state.base_position": 3,
            "state.base_rotation": 4,
            "state.end_effector_position_relative": 3,
            "state.end_effector_rotation_relative": 4,
            "state.gripper_qpos": 2,
        },
        transform=SimpleNamespace(
            transforms=[_VideoOnlyTransform(), _SinCosTransform(), _ActionOnlyTransform()]
        ),
    )

    raw = np.arange(16, dtype=np.float32) * 0.1
    prepared = starvla_policy._prepare_state(raw, norm_processor)
    assert called == ["state_sincos"]
    assert prepared.shape == (1, 32)
    expected = np.concatenate(
        [
            np.concatenate([np.sin(raw[s:e]), np.cos(raw[s:e])], axis=-1)
            for s, e in ((0, 3), (3, 7), (7, 10), (10, 14), (14, 16))
        ],
        axis=-1,
    )[None, :]
    np.testing.assert_allclose(prepared, expected, rtol=0.0, atol=1e-6)


def test_build_example_selects_latest_temporal_frame_and_concatenates_state_in_order() -> None:
    seen_images: list[np.ndarray] = []

    def _capture_image(image: np.ndarray) -> np.ndarray:
        seen_images.append(image)
        return image

    class _IdentityTransform:
        def apply(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            return values

    norm_processor = SimpleNamespace(
        state_keys=["state.a", "state.b"],
        _state_key_dims={"state.a": 3, "state.b": 2},
        transform=_IdentityTransform(),
    )
    inputs = starvla_policy.InputConfig(
        images=("images.agentview_left",),
        language="language.instruction",
        state=("state.a", "state.b"),
    )
    older_img = np.zeros((16, 16, 3), dtype=np.uint8)
    latest_img = np.full((16, 16, 3), 200, dtype=np.uint8)
    features = {
        "images.agentview_left": np.stack([older_img, latest_img], axis=0),
        "language.instruction": "open the drawer",
        "state.a": np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]], dtype=np.float32),
        "state.b": np.array([[4.0, 5.0], [40.0, 50.0]], dtype=np.float32),
    }

    example = starvla_policy._build_example(features, inputs, norm_processor, _capture_image)
    assert len(seen_images) == 1
    np.testing.assert_array_equal(seen_images[0], latest_img)
    assert example["lang"] == "open the drawer"
    np.testing.assert_array_equal(
        example["state"],
        np.array([[10.0, 20.0, 30.0, 40.0, 50.0]], dtype=np.float32),
    )


def test_starvla_policy_robodojo_load_and_act_slices_execute_horizon(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_dir = tmp_path / "robodojo-run"
    (run_dir / "checkpoints").mkdir(parents=True)
    ckpt = run_dir / "checkpoints" / "steps_100000_pytorch_model.pt"
    ckpt.write_bytes(b"placeholder")
    (run_dir / "config.yaml").write_text("unused: true\n", encoding="utf-8")
    (run_dir / "dataset_statistics.json").write_text('{"arx_x5": {}}\n', encoding="utf-8")

    captured_examples: list[dict[str, Any]] = []
    full_pred = np.arange(50 * 14, dtype=np.float32).reshape(1, 50, 14) / 100.0

    class _FakeFramework:
        def predict_action(self, *, examples: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
            captured_examples.extend(examples)
            return {"normalized_actions": full_pred}

    class _ScaleStateTransform:
        apply_to = [
            "state.left_joints",
            "state.left_gripper",
            "state.right_joints",
            "state.right_gripper",
        ]

        def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
            return {k: v * 2.0 for k, v in data.items()}

    class _FakeNormProcessor:
        state_keys = [
            "state.left_joints",
            "state.left_gripper",
            "state.right_joints",
            "state.right_gripper",
        ]
        _state_key_dims = {
            "state.left_joints": 6,
            "state.left_gripper": 1,
            "state.right_joints": 6,
            "state.right_gripper": 1,
        }
        transform = SimpleNamespace(transforms=[_ScaleStateTransform()])

        def unapply_actions(self, normalized: np.ndarray) -> np.ndarray:
            assert normalized.shape == (50, 14)
            return normalized * 10.0

    fake_config = _base_config(execute_horizon=16)
    policy = starvla_policy.StarVLAPolicy()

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
                config=fake_config,
                norm_stats={},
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

    def _fake_init(_ckpt: Path, loaded: Any, config: starvla_policy.InferenceConfig) -> None:
        policy.framework = loaded.framework
        policy.norm_processor = _FakeNormProcessor()
        policy.config = config

    monkeypatch.setattr(policy, "_initialize_runtime", _fake_init)

    spec = get_benchmark_spec(BenchmarkName.ROBODOJO, "arx_x5")
    capabilities = policy.load(
        SessionContext(session_id="rd-1", checkpoint_path=str(run_dir), benchmark=spec)
    )
    try:
        policy.image_preprocessor = lambda image: image
        assert capabilities.supported_benchmarks == ("robodojo",)
        assert capabilities.supported_suites == {"robodojo": ("arx_x5",)}
        assert capabilities.supported_action_chunk_sizes == (16,)
        assert capabilities.observation_strides == {"robodojo": 16}
        assert capabilities.action_representations == {"robodojo": "robodojo.x5-joint-v1"}
        assert capabilities.required_features == (
            "images.head",
            "images.left_wrist",
            "images.right_wrist",
            "language.instruction",
            "state.joints",
        )

        joints = np.arange(14, dtype=np.float32)
        obs = Observation(
            episode_id="ep-0",
            step=0,
            features={
                "images.head": np.zeros((480, 640, 3), dtype=np.uint8),
                "images.left_wrist": np.ones((480, 640, 3), dtype=np.uint8),
                "images.right_wrist": np.full((480, 640, 3), 2, dtype=np.uint8),
                "state.joints": joints,
                "language.instruction": "align the blocks",
            },
        )
        chunk = policy.act(obs)
        assert chunk.actions.shape == (16, 14)
        assert chunk.actions.dtype == np.float32
        np.testing.assert_allclose(chunk.actions, full_pred[0, :16] * 10.0, rtol=0.0, atol=1e-6)
        assert len(captured_examples) == 1
        np.testing.assert_allclose(captured_examples[0]["state"], (joints * 2.0)[None, :])
    finally:
        policy.unload()


def test_starvla_policy_robocasa365_five_slot_act_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_dir = tmp_path / "rc365-run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "steps_50000_pytorch_model.pt").write_bytes(b"placeholder")
    (run_dir / "config.yaml").write_text("unused: true\n", encoding="utf-8")
    (run_dir / "dataset_statistics.json").write_text('{"new_embodiment": {}}\n', encoding="utf-8")

    state_features = [
        "state.base_position",
        "state.base_rotation",
        "state.end_effector_position_relative",
        "state.end_effector_rotation_relative",
        "state.gripper_qpos",
    ]
    fake_config = {
        "framework": {"action_model": {"action_dim": 12, "action_horizon": 16}},
        "inference": {
            "dtype": "bfloat16",
            "unnorm_key": "new_embodiment",
            "execute_horizon": 8,
            "max_batch_size": 5,
            "inputs": {
                "images": ["images.agentview_left"],
                "language": "language.instruction",
                "state": state_features,
            },
            "kwargs": {"do_sample": False},
        },
    }

    class _FakeFramework:
        def predict_action(self, *, examples: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
            assert len(examples) == 5
            assert all(ex["state"].shape == (1, 16) for ex in examples)
            out = np.zeros((5, 16, 12), dtype=np.float32)
            for idx in range(5):
                out[idx] = float(idx + 1)
            return {"normalized_actions": out}

    class _IdentityTransform:
        def apply(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            return values

    class _FakeNormProcessor:
        state_keys = state_features
        _state_key_dims = {
            "state.base_position": 3,
            "state.base_rotation": 4,
            "state.end_effector_position_relative": 3,
            "state.end_effector_rotation_relative": 4,
            "state.gripper_qpos": 2,
        }
        transform = _IdentityTransform()

        def unapply_actions(self, normalized: np.ndarray) -> np.ndarray:
            return normalized

    policy = starvla_policy.StarVLAPolicy()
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
                config=fake_config,
                norm_stats={},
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

    def _fake_init(_ckpt: Path, loaded: Any, config: starvla_policy.InferenceConfig) -> None:
        policy.framework = loaded.framework
        policy.norm_processor = _FakeNormProcessor()
        policy.config = config

    monkeypatch.setattr(policy, "_initialize_runtime", _fake_init)

    spec = get_benchmark_spec(BenchmarkName.ROBOCASA365, "target50")
    capabilities = policy.load(
        SessionContext(session_id="rc-1", checkpoint_path=str(run_dir), benchmark=spec)
    )
    try:
        policy.image_preprocessor = lambda image: image
        assert capabilities.max_batch_size == 5
        assert capabilities.coalesce_action_requests is False
        assert capabilities.supported_action_chunk_sizes == (8,)
        assert capabilities.action_representations == {
            "robocasa365": "robocasa365.panda-omron-hybrid-v1"
        }

        observations = tuple(
            Observation(
                episode_id=f"CloseBlenderLid-rollout-10000{slot}",
                step=0,
                features={
                    "images.agentview_left": np.zeros((2, 256, 256, 3), dtype=np.uint8),
                    "state.base_position": np.zeros((2, 3), dtype=np.float32),
                    "state.base_rotation": np.zeros((2, 4), dtype=np.float32),
                    "state.end_effector_position_relative": np.zeros((2, 3), dtype=np.float32),
                    "state.end_effector_rotation_relative": np.zeros((2, 4), dtype=np.float32),
                    "state.gripper_qpos": np.zeros((2, 2), dtype=np.float32),
                    "language.instruction": "close the blender lid",
                },
            )
            for slot in range(5)
        )
        chunks = policy.act_batch(observations)
        assert len(chunks) == 5
        for slot, chunk in enumerate(chunks):
            assert chunk.actions.shape == (8, 12)
            assert chunk.actions.dtype == np.float32
            assert float(chunk.actions[0, 0]) == float(slot + 1)
    finally:
        policy.unload()


def test_robodojo_demo_yaml_is_present_and_well_formed() -> None:
    demo_path = STARVLA_DIR / "robodojo" / "demo.yaml"
    assert demo_path.is_file()
    text = demo_path.read_text(encoding="utf-8")
    assert "benchmark: robodojo" in text
    assert "StarVLA/Qwen3vl4b-OFT-RoboDojo" in text
    assert "execute_horizon: 16" in text
    try:
        import yaml
    except ModuleNotFoundError:
        return
    demo = yaml.safe_load(text)
    assert demo["benchmark"] == "robodojo"
    assert demo["suites"] == ["arx_x5", "arx_x5_randomized"]
    assert len(demo["checkpoint"]["revision"]) == 40
    assert len(demo["starvla_revision"]) == 40
    merged = {
        "framework": {
            "action_model": {"action_dim": 14, "action_horizon": 50},
            "qwenvl": dict(demo["config"]["framework"]["qwenvl"]),
        },
        "inference": dict(demo["config"]["inference"]),
    }
    parsed = starvla_policy.parse_inference_config(merged)
    assert parsed.action_dim == 14
    assert parsed.action_horizon == 50
    assert parsed.execute_horizon == 16
    assert parsed.unnorm_key == "arx_x5"
    assert parsed.inputs.state == ("state.joints",)


def test_starvla_policy_enables_offline_env_before_loading_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_dir = tmp_path / "offline-run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "model.pt").write_bytes(b"placeholder")
    (run_dir / "config.yaml").write_text("unused: true\n", encoding="utf-8")
    (run_dir / "dataset_statistics.json").write_text('{"arx_x5": {}}\n', encoding="utf-8")

    fake_hf = SimpleNamespace(HF_HUB_OFFLINE=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_hf)
    monkeypatch.setitem(
        sys.modules,
        "starvla_base_assets",
        SimpleNamespace(ensure_starvla_base_model=lambda path: path),
    )

    observed: dict[str, Any] = {}

    def _fake_load(_path: Path) -> Any:
        import os

        observed["env"] = {name: os.environ.get(name) for name in starvla_policy.OFFLINE_ENVIRONMENT}
        observed["hf_offline"] = fake_hf.HF_HUB_OFFLINE
        observed["cwd"] = Path.cwd()
        return SimpleNamespace(framework=SimpleNamespace(), config=_base_config(), norm_stats={})

    monkeypatch.setitem(
        sys.modules,
        "starvla_full_checkpoint",
        SimpleNamespace(load_full_checkpoint=_fake_load),
    )

    policy = starvla_policy.StarVLAPolicy()
    monkeypatch.setattr(
        policy,
        "_initialize_runtime",
        lambda _ckpt, loaded, config: setattr(policy, "config", config),
    )

    spec = get_benchmark_spec(BenchmarkName.ROBODOJO, "arx_x5")
    policy.load(SessionContext(session_id="off-1", checkpoint_path=str(run_dir), benchmark=spec))
    try:
        assert observed["env"] == {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
        assert observed["hf_offline"] is True
        assert observed["cwd"] == run_dir.resolve()
    finally:
        policy.unload()
    assert fake_hf.HF_HUB_OFFLINE is False
