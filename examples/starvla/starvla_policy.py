"""Config-driven StarVLA Policy for RoboScope Kit."""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from roboscope_kit.policy import (
    ActionChunk,
    EpisodeContext,
    Observation,
    Policy,
    PolicyCapabilities,
    SessionContext,
)
from roboscope_kit.server import run

if TYPE_CHECKING:
    from starvla_full_checkpoint import LoadedStarVLA

    from roboscope_kit.contracts import BenchmarkSpec

CHECKPOINT_SUFFIXES = frozenset({".pt", ".safetensors"})
DTYPES = frozenset({"bfloat16", "float16", "float32"})
OFFLINE_ENVIRONMENT = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
# Pinned StarVLA training and native evaluation clients both use 224x224 inputs.
STARVLA_IMAGE_SIZE = (224, 224)
METAWORLD_DEFAULT_SHAPE = (480, 480, 3)
ImagePreprocessor = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class InputConfig:
    images: tuple[str, ...]
    language: str
    state: tuple[str, ...] = ()

    @property
    def required_features(self) -> tuple[str, ...]:
        names = (*self.images, self.language, *self.state)
        if len(names) != len(set(names)):
            raise ValueError("StarVLA inference input feature names must be unique")
        return names


@dataclass(frozen=True)
class ActionTransform:
    operation: str
    index: int
    parameters: tuple[float, ...]

    def apply(self, actions: np.ndarray) -> None:
        if self.operation == "threshold":
            threshold, below, above = self.parameters
            actions[:, self.index] = np.where(actions[:, self.index] > threshold, above, below)
            return
        scale, offset = self.parameters
        actions[:, self.index] = actions[:, self.index] * scale + offset


@dataclass(frozen=True)
class InferenceConfig:
    dtype: str
    unnorm_key: str | None
    inputs: InputConfig
    kwargs: dict[str, Any]
    transforms: tuple[ActionTransform, ...]
    action_dim: int
    action_horizon: int
    execute_horizon: int
    max_batch_size: int = 1
    action_noise_seed: int | None = None


class StarVLAPolicy(Policy):
    def __init__(self) -> None:
        self.framework = None
        self.norm_processor = None
        self.config: InferenceConfig | None = None
        self.image_preprocessor: ImagePreprocessor | None = None
        self.original_cwd: Path | None = None
        self.original_environment: dict[str, str | None] = {}
        self._original_hf_hub_offline: bool | None = None

    def load(self, context: SessionContext) -> PolicyCapabilities:
        from starvla_base_assets import ensure_starvla_base_model

        image_preprocessor = _image_preprocessor(context.benchmark.name)
        _require_declared_cameras(context.benchmark)
        checkpoint, run_dir = resolve_starvla_run_snapshot(context.checkpoint_path)
        ensure_starvla_base_model(run_dir)
        self._enter_offline_environment()
        try:
            # Import before chdir(run_dir) so STARVLA_ROOT still resolves from the
            # StarVLA checkout cwd, and after setting HF_HUB_OFFLINE so huggingface_hub
            # initializes in offline mode.
            from starvla_full_checkpoint import load_full_checkpoint

            os.chdir(run_dir)
            loaded = load_full_checkpoint(checkpoint)
            config = parse_inference_config(loaded.config)
            self._initialize_runtime(checkpoint, loaded, config)
            self.image_preprocessor = image_preprocessor
        except Exception:
            self.unload()
            raise
        return PolicyCapabilities(
            supported_benchmarks=(context.benchmark.name,),
            supported_suites={context.benchmark.name: (context.benchmark.suite,)},
            required_features=config.inputs.required_features,
            max_batch_size=config.max_batch_size,
            coalesce_action_requests=config.max_batch_size > 1 and config.action_noise_seed is not None,
            supported_action_chunk_sizes=(config.execute_horizon,),
            action_representations={
                context.benchmark.name: context.benchmark.default_action_representation
            },
            # A new chunk is requested every execute_horizon steps; the
            # observations in between are never sent to the Policy.
            observation_strides={context.benchmark.name: config.execute_horizon},
        )

    def _enter_offline_environment(self) -> None:
        if self.original_cwd is not None:
            raise RuntimeError("StarVLA Policy is already loaded")
        self.original_cwd = Path.cwd()
        self.original_environment = {name: os.environ.get(name) for name in OFFLINE_ENVIRONMENT}
        for name in OFFLINE_ENVIRONMENT:
            os.environ[name] = "1"
        hf_constants = sys.modules.get("huggingface_hub.constants")
        if hf_constants is not None and hasattr(hf_constants, "HF_HUB_OFFLINE"):
            self._original_hf_hub_offline = bool(hf_constants.HF_HUB_OFFLINE)
            hf_constants.HF_HUB_OFFLINE = True

    def _initialize_runtime(
        self,
        checkpoint: Path,
        loaded: LoadedStarVLA,
        config: InferenceConfig,
    ) -> None:
        import torch
        from deployment.model_server.policy_norm_processor import PolicyNormProcessor

        if (
            config.action_noise_seed is not None
            and "action_noise_seeds" not in inspect.signature(loaded.framework.predict_action).parameters
        ):
            raise ValueError(
                "StarVLA inference.action_noise_seed requires a framework with action_noise_seeds support. "
                "For the pinned CALVIN QwenGR00T demo, apply calvin/starvla-action-noise.patch."
            )
        self.framework = loaded.framework.to(dtype=getattr(torch, config.dtype), device="cuda").eval()
        self.norm_processor = PolicyNormProcessor(str(checkpoint), unnorm_key=config.unnorm_key)
        self.config = config

    def reset(self, _context: EpisodeContext) -> None:
        return None

    def act(self, observation: Observation) -> ActionChunk:
        return self.act_batch((observation,))[0]

    def act_batch(self, observations: tuple[Observation, ...]) -> tuple[ActionChunk, ...]:
        return tuple(self._action_chunk(row) for row in self._predict_normalized(observations))

    def _predict_normalized(self, observations: tuple[Observation, ...]) -> np.ndarray:
        """Run the framework on a batch and return its (batch, action_horizon, action_dim) prediction."""
        if (
            self.framework is None
            or self.norm_processor is None
            or self.config is None
            or self.image_preprocessor is None
        ):
            raise RuntimeError("StarVLA Policy is not loaded")
        if not observations or len(observations) > self.config.max_batch_size:
            raise ValueError("StarVLA observation batch is empty or exceeds inference.max_batch_size")
        import torch

        examples = [
            _build_example(
                observation.features,
                self.config.inputs,
                self.norm_processor,
                self.image_preprocessor,
            )
            for observation in observations
        ]
        kwargs = self.config.kwargs.copy()
        seed = self.config.action_noise_seed
        if seed is not None:
            action_noise_seeds = []
            for observation in observations:
                key = json.dumps([seed, observation.episode_id, observation.step]).encode()
                action_noise_seeds.append(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
            kwargs["action_noise_seeds"] = action_noise_seeds
        with torch.inference_mode():
            output = self.framework.predict_action(examples=examples, **kwargs)
        if not isinstance(output, Mapping) or "normalized_actions" not in output:
            raise TypeError("StarVLA predict_action() must return normalized_actions")
        normalized = np.asarray(output["normalized_actions"])
        expected = (len(observations), self.config.action_horizon, self.config.action_dim)
        if normalized.shape != expected:
            raise ValueError(
                f"StarVLA returned normalized action shape {normalized.shape}; expected {expected}"
            )
        return normalized

    def _unnormalize(self, normalized: np.ndarray) -> np.ndarray:
        """Invert the training normalization of one (action_horizon, action_dim) prediction."""
        expected = (self.config.action_horizon, self.config.action_dim)
        actions = np.asarray(self.norm_processor.unapply_actions(normalized))
        if actions.shape != expected:
            raise ValueError(
                f"StarVLA returned unnormalized action shape {actions.shape}; expected {expected}"
            )
        return actions

    def _action_chunk(self, normalized: np.ndarray) -> ActionChunk:
        """Unnormalize, slice, and transform one (action_horizon, action_dim) prediction."""
        actions = self._unnormalize(normalized)
        actions = np.array(actions[: self.config.execute_horizon], dtype=np.float32, copy=True, order="C")
        for transform in self.config.transforms:
            transform.apply(actions)
        if not np.isfinite(actions).all():
            raise ValueError("StarVLA returned non-finite actions")
        return ActionChunk(actions)

    def unload(self) -> None:
        self.framework = None
        self.norm_processor = None
        self.config = None
        self.image_preprocessor = None
        if self.original_cwd is not None:
            os.chdir(self.original_cwd)
        self.original_cwd = None
        for name, value in self.original_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self.original_environment = {}
        if self._original_hf_hub_offline is not None:
            hf_constants = sys.modules.get("huggingface_hub.constants")
            if hf_constants is not None and hasattr(hf_constants, "HF_HUB_OFFLINE"):
                hf_constants.HF_HUB_OFFLINE = self._original_hf_hub_offline
            self._original_hf_hub_offline = None
        gc.collect()
        try:
            import torch
        except ModuleNotFoundError:
            return

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def resolve_starvla_run_snapshot(source_path: str | Path) -> tuple[Path, Path]:
    source = Path(source_path).resolve(strict=True)
    if source.is_file():
        return _validate_checkpoint(source)
    if (source / "config.yaml").is_file():
        return _validate_run_directory(source)
    candidates = [path.parent for path in source.rglob("config.yaml") if path.is_file()]
    complete = [run_dir for run_dir in candidates if (run_dir / "dataset_statistics.json").is_file()]
    if len(complete) != 1:
        raise ValueError(f"expected one StarVLA run snapshot under {source}, found {len(complete)}")
    return _validate_run_directory(complete[0])


def _validate_run_directory(run_dir: Path) -> tuple[Path, Path]:
    statistics = run_dir / "dataset_statistics.json"
    checkpoint_dir = run_dir / "checkpoints"
    if not statistics.is_file() or not checkpoint_dir.is_dir():
        raise ValueError(f"incomplete StarVLA run snapshot: {run_dir}")
    checkpoints = sorted(
        path.resolve()
        for path in checkpoint_dir.iterdir()
        if path.is_file() and path.suffix.lower() in CHECKPOINT_SUFFIXES
    )
    if len(checkpoints) != 1:
        raise ValueError(f"StarVLA run snapshot must contain one selected checkpoint: {run_dir}")
    return checkpoints[0], run_dir.resolve()


def _validate_checkpoint(checkpoint: Path) -> tuple[Path, Path]:
    checkpoint = checkpoint.resolve()
    if checkpoint.suffix.lower() not in CHECKPOINT_SUFFIXES or checkpoint.parent.name != "checkpoints":
        raise ValueError("StarVLA checkpoint must be a .pt or .safetensors file inside checkpoints/")
    selected, run_dir = _validate_run_directory(checkpoint.parents[1])
    if selected != checkpoint:
        raise ValueError("StarVLA run snapshot selected a different checkpoint")
    return selected, run_dir


def parse_inference_config(config: Mapping[str, Any]) -> InferenceConfig:
    inference = _mapping(config, "inference")
    _require_keys(
        inference,
        required={"dtype", "inputs"},
        optional={
            "unnorm_key",
            "kwargs",
            "action_transforms",
            "execute_horizon",
            "max_batch_size",
            "action_noise_seed",
        },
        field="inference",
    )
    dtype = _required_string(inference, "dtype")
    if dtype not in DTYPES:
        raise ValueError(f"unsupported StarVLA inference dtype: {dtype}")
    inputs = _parse_inputs(_mapping(inference, "inputs"))
    action_model = _mapping(_mapping(config, "framework"), "action_model")
    action_dim = _positive_integer(action_model, "action_dim")
    action_horizon = _positive_integer(action_model, "action_horizon")
    execute_horizon = (
        _positive_integer(inference, "execute_horizon")
        if "execute_horizon" in inference
        else action_horizon
    )
    if execute_horizon > action_horizon:
        raise ValueError(
            f"StarVLA inference.execute_horizon ({execute_horizon}) cannot exceed "
            f"framework.action_model.action_horizon ({action_horizon})"
        )
    transforms = _parse_action_transforms(inference.get("action_transforms", ()), action_dim)
    kwargs = _optional_mapping(inference, "kwargs")
    if any(not isinstance(key, str) for key in kwargs):
        raise ValueError("StarVLA inference.kwargs keys must be strings")
    if {"examples", "action_noise_seeds"} & kwargs.keys():
        raise ValueError("StarVLA inference.kwargs cannot override examples or action_noise_seeds")
    action_noise_seed = inference.get("action_noise_seed")
    if action_noise_seed is not None and (type(action_noise_seed) is not int or action_noise_seed < 0):
        raise ValueError("StarVLA inference.action_noise_seed must be a nonnegative integer")
    return InferenceConfig(
        dtype=dtype,
        unnorm_key=_optional_string(inference, "unnorm_key"),
        inputs=inputs,
        kwargs=kwargs,
        transforms=transforms,
        action_dim=action_dim,
        action_horizon=action_horizon,
        execute_horizon=execute_horizon,
        max_batch_size=_positive_integer(inference, "max_batch_size") if "max_batch_size" in inference else 1,
        action_noise_seed=action_noise_seed,
    )


def _parse_inputs(config: Mapping[str, Any]) -> InputConfig:
    _require_keys(
        config,
        required={"images", "language"},
        optional={"state"},
        field="inference.inputs",
    )
    images = _string_list(config, "images")
    language = _required_string(config, "language")
    inputs = InputConfig(
        images=images,
        language=language,
        state=_optional_state_features(config, "state"),
    )
    _ = inputs.required_features
    return inputs


def _parse_action_transforms(value: Any, action_dim: int) -> tuple[ActionTransform, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("StarVLA inference.action_transforms must be a list")
    return tuple(_parse_action_transform(item, action_dim) for item in value)


def _parse_action_transform(value: Any, action_dim: int) -> ActionTransform:
    if not isinstance(value, Mapping):
        raise ValueError("each StarVLA action transform must be a mapping")
    if any(not isinstance(key, str) for key in value):
        raise ValueError("StarVLA action transform keys must be strings")
    operation = _required_string(value, "operation")
    index = _integer(value, "index")
    if index < 0 or index >= action_dim:
        raise ValueError(f"StarVLA action transform index is out of range: {index}")
    parameter_names = {
        "threshold": ("threshold", "below", "above"),
        "affine": ("scale", "offset"),
    }.get(operation)
    if parameter_names is None:
        raise ValueError(f"unsupported StarVLA action transform operation: {operation}")
    allowed = {"operation", "index", *parameter_names}
    unknown = set(value) - allowed
    missing = allowed - set(value)
    if unknown or missing:
        raise ValueError(
            f"invalid {operation} action transform fields; "
            f"missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    parameters = tuple(_finite_number(value, name) for name in parameter_names)
    return ActionTransform(operation=operation, index=index, parameters=parameters)


def _build_example(
    features: Mapping[str, Any],
    config: InputConfig,
    norm_processor: Any,
    image_preprocessor: ImagePreprocessor,
) -> dict[str, Any]:
    example: dict[str, Any] = {
        "image": [
            image_preprocessor(_latest_image_frame(_array_feature(features, name), name))
            for name in config.images
        ],
        "lang": _string_feature(features, config.language),
    }
    if config.state:
        example["state"] = _prepare_state(
            _concatenate_state_features(features, config.state),
            norm_processor,
        )
    return example


def _image_preprocessor(benchmark_name: str) -> ImagePreprocessor:
    preprocessors = {
        "robotwin": _resize_image_with_opencv,
        "robocasa": _resize_image_with_opencv,
        "robocasa365": _resize_image_with_opencv,
        "robodojo": _resize_image_with_opencv,
        "libero_plus": _resize_image_with_opencv,
        "libero": _resize_image_with_pil,
        "libero_pro": _resize_image_with_pil,
        "calvin": _resize_calvin_image,
        "metaworld": _resize_image_with_opencv,
        "simpler_env": _resize_image_with_opencv,
    }
    try:
        return preprocessors[benchmark_name]
    except KeyError:
        raise ValueError(f"StarVLA Policy does not support benchmark {benchmark_name!r}") from None


def _require_declared_cameras(benchmark: BenchmarkSpec) -> None:
    """Refuse the default MetaWorld camera when benchmark-config.json declares another image size."""

    path = Path(__file__).with_name("benchmark-config.json")
    declared = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    shapes = {feature.name: feature.shape for feature in benchmark.features}
    for camera in declared.get(benchmark.name, {}).get("cameras", ()):
        shape = (camera["output_height"], camera["output_width"], 3)
        if shapes[camera["feature"]] == METAWORLD_DEFAULT_SHAPE != shape:
            raise ValueError(
                f"{camera['feature']} is the default {METAWORLD_DEFAULT_SHAPE}, not the {shape} of "
                "benchmark-config.json, which was not applied: name starvla_policy.py in --policy"
            )


def _latest_image_frame(image: np.ndarray, name: str) -> np.ndarray:
    if image.ndim == 3:
        return image
    if image.ndim == 4 and image.shape[0] >= 1:
        return np.ascontiguousarray(image[-1])
    raise ValueError(
        f"StarVLA image input {name!r} must have shape (H, W, C) or (T, H, W, C); received {image.shape}"
    )


def _concatenate_state_features(features: Mapping[str, Any], names: tuple[str, ...]) -> np.ndarray:
    parts: list[np.ndarray] = []
    for name in names:
        value = _array_feature(features, name)
        if value.ndim == 1:
            parts.append(value[None, :])
        elif value.ndim == 2 and value.shape[0] >= 1:
            parts.append(value[-1:])
        else:
            raise ValueError(
                f"StarVLA state input {name!r} must have shape (D,) or (T, D); received {value.shape}"
            )
    if len(parts) == 1:
        return np.ascontiguousarray(parts[0])
    return np.ascontiguousarray(np.concatenate(parts, axis=-1))


def _resize_image_with_opencv(image: np.ndarray) -> np.ndarray:
    import cv2 as cv

    height, width = STARVLA_IMAGE_SIZE
    return np.ascontiguousarray(cv.resize(image, (width, height), interpolation=cv.INTER_AREA))


def _resize_image_with_pil(image: np.ndarray) -> np.ndarray:
    if image.shape[:2] == STARVLA_IMAGE_SIZE:
        return image
    from PIL import Image

    height, width = STARVLA_IMAGE_SIZE
    return np.ascontiguousarray(Image.fromarray(image).resize((width, height), Image.BILINEAR))


def _resize_calvin_image(image: np.ndarray) -> np.ndarray:
    from deployment.model_server.tools import image_tools

    height, width = STARVLA_IMAGE_SIZE
    resized = image_tools.resize_with_pad(image, height, width)
    return np.ascontiguousarray(image_tools.convert_to_uint8(resized))


def _apply_state_transform(transform: Any, values: dict[str, np.ndarray]) -> Mapping[str, Any]:
    sub_transforms = getattr(transform, "transforms", None)
    if isinstance(sub_transforms, Sequence):
        data: dict[str, Any] = dict(values)
        for sub_transform in sub_transforms:
            apply_to = getattr(sub_transform, "apply_to", None)
            if apply_to and not any(key in data for key in apply_to):
                continue
            data = sub_transform(data)
        return data
    return transform.apply(values)


def _prepare_state(state: np.ndarray, norm_processor: Any) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)
    if state.ndim == 1:
        state = state[None, :]
    if state.ndim != 2 or state.shape[0] != 1:
        raise ValueError(f"StarVLA state input must have shape (D,) or (1, D); received {state.shape}")

    state_keys = tuple(norm_processor.state_keys)
    state_key_dims = getattr(norm_processor, "_state_key_dims", None)
    if not isinstance(state_key_dims, Mapping):
        state_key_dims = getattr(norm_processor, "state_key_dims", None)
    if not state_keys or not isinstance(state_key_dims, Mapping):
        raise RuntimeError("StarVLA normalization processor does not expose state feature dimensions")

    ordered_dims = tuple(_state_key_dimension(state_key_dims, key) for key in state_keys)
    expected_dim = sum(ordered_dims)
    if state.shape[1] != expected_dim:
        raise ValueError(
            f"StarVLA raw state dimension is {state.shape[1]}; expected {expected_dim} "
            f"for configured state keys {state_keys}"
        )

    values: dict[str, np.ndarray] = {}
    cursor = 0
    for key, dimension in zip(state_keys, ordered_dims, strict=True):
        values[key] = np.ascontiguousarray(state[:, cursor : cursor + dimension], dtype=np.float32)
        cursor += dimension
    transformed = _apply_state_transform(norm_processor.transform, values)
    if "state" in transformed:
        prepared = _numpy_value(transformed["state"])
    else:
        missing = [key for key in state_keys if key not in transformed]
        if missing:
            raise RuntimeError(f"StarVLA state transform removed configured keys: {missing}")
        prepared = np.concatenate([_numpy_value(transformed[key]) for key in state_keys], axis=-1)
    if prepared.ndim != 2 or prepared.shape[0] != 1:
        raise ValueError(f"StarVLA transformed state must have shape (1, D); received {prepared.shape}")
    return np.ascontiguousarray(prepared)


def _state_key_dimension(state_key_dims: Mapping[str, Any], key: str) -> int:
    dimension = state_key_dims.get(key)
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise RuntimeError(f"StarVLA state feature {key!r} has invalid dimension {dimension!r}")
    return dimension


def _numpy_value(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _mapping(config: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"StarVLA config field {key} must be a mapping")
    return dict(value)


def _require_keys(
    config: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str],
    field: str,
) -> None:
    if any(not isinstance(key, str) for key in config):
        raise ValueError(f"StarVLA config field {field} keys must be strings")
    missing = required - set(config)
    unknown = set(config) - required - optional
    if missing or unknown:
        raise ValueError(
            f"invalid StarVLA config field {field}; missing={sorted(missing)}, unknown={sorted(unknown)}"
        )


def _optional_mapping(config: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"StarVLA config field {key} must be a mapping when provided")
    return dict(value)


def _string_list(config: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = config.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError(f"StarVLA config field {key} must be a non-empty list")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"StarVLA config field {key} must contain non-empty strings")
    return tuple(item.strip() for item in value)


def _required_string(config: Mapping[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"StarVLA config field {key} must be a non-empty string")
    return value.strip()


def _optional_string(config: Mapping[str, Any], key: str) -> str | None:
    value = config.get(key)
    if value is None:
        return None
    return _required_string(config, key)


def _optional_state_features(config: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = config.get(key)
    if value is None:
        return ()
    if isinstance(value, str):
        return (_required_string(config, key),)
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return _string_list(config, key)
    raise ValueError(f"StarVLA config field {key} must be a non-empty string or list of strings")


def _integer(config: Mapping[str, Any], key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"StarVLA config field {key} must be an integer")
    return value


def _positive_integer(config: Mapping[str, Any], key: str) -> int:
    value = _integer(config, key)
    if value < 1:
        raise ValueError(f"StarVLA config field {key} must be positive")
    return value


def _finite_number(config: Mapping[str, Any], key: str) -> float:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"StarVLA config field {key} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"StarVLA config field {key} must be finite")
    return number


def _array_feature(features: Mapping[str, Any], name: str) -> np.ndarray:
    value = features.get(name)
    if not isinstance(value, np.ndarray):
        raise TypeError(f"StarVLA input feature {name!r} must be a numpy array")
    return np.ascontiguousarray(value)


def _string_feature(features: Mapping[str, Any], name: str) -> str:
    value = features.get(name)
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"StarVLA input feature {name!r} must be a non-empty string")
    return value


def main() -> None:
    run(StarVLAPolicy())


if __name__ == "__main__":
    main()
