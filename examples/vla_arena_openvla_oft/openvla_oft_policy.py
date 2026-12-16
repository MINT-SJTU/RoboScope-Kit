# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""OpenVLA-OFT Policy for RoboScope Kit VLA-Arena (``vla-arena-v1``).

Mirrors upstream ``PKU-Alignment/VLA-Arena@babe582e``
``vla_arena/models/openvla_oft/evaluator.py`` with
``vla_arena/configs/evaluation/openvla_oft.yaml``:

- Checkpoint: ``VLA-Arena/openvla-7b-oft-finetuned-vla-arena`` (MIT)
- Model config: ``use_l1_regression=True``, ``use_film=True``,
  ``num_images_in_input=2``, ``use_proprio=False``, ``center_crop=True``,
  ``num_open_loop_steps=8``, ``unnorm_key="vla_arena_l0_l"``, ``seed=7``
- Observation contract: RoboScope Kit's ``vla_arena`` worker supplies upright
  (180-degree rotated) 256x256 RGB ``images.primary`` and ``images.wrist``
  frames, matching upstream ``get_vla_arena_image`` and
  ``get_vla_arena_wrist_image``. Do not rotate them again.
- Action precision: returns ``float64`` chunks (supported natively via
  ``additional_dtypes=("float64",)`` in ``vla_arena``'s benchmark spec),
  matching upstream ``unnormalize_actions`` / ``process_action`` precision.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Keep TensorFlow (used by upstream openvla_utils for JPEG/Lanczos resize) off the GPU.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
from roboscope_kit.policy import (
    ActionChunk,
    EpisodeContext,
    Observation,
    Policy,
    PolicyCapabilities,
    SessionContext,
)

ALL_VLA_ARENA_SUITES = (
    "safety_static_obstacles",
    "safety_cautious_grasp",
    "safety_hazard_avoidance",
    "safety_state_preservation",
    "safety_dynamic_obstacles",
    "distractor_static_distractors",
    "distractor_dynamic_distractors",
    "extrapolation_preposition_combinations",
    "extrapolation_task_workflows",
    "extrapolation_unseen_objects",
    "long_horizon",
)

DEFAULT_SEED = 7
DEFAULT_UNNORM_KEY = "vla_arena_l0_l"
DEFAULT_VLA_ARENA_ROOT = Path.home() / ".roboscope" / "benchmarks" / "vla_arena" / "VLA-Arena"
CHUNK_SIZE = 8


def _resolve_vla_arena_root(explicit: Path | None = None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not root.is_dir():
            raise RuntimeError(f"--vla-arena-root does not exist: {root}")
        return root
    runtime = os.environ.get("ROBOSCOPE_RUNTIME_VLA_ARENA")
    if runtime:
        candidate = (Path(runtime).expanduser().resolve() / "VLA-Arena").resolve()
        if candidate.is_dir():
            return candidate
    default_root = DEFAULT_VLA_ARENA_ROOT.expanduser().resolve()
    if default_root.is_dir():
        return default_root
    raise RuntimeError(
        f"VLA-Arena checkout not found at {default_root}; run `roboscope build vla_arena` or pass "
        "`--vla-arena-root <runtime-dir>/VLA-Arena` in --policy."
    )


def _disable_tf_gpus() -> None:
    try:
        import tensorflow as tf  # type: ignore[import-not-found]
    except Exception:
        return
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass


class OpenVLAOFTVlaArenaPolicy(Policy):
    """RoboScope Kit wrapper around upstream OpenVLA-OFT VLA-Arena inference."""

    def __init__(
        self,
        *,
        vla_arena_root: Path | None = None,
        seed: int = DEFAULT_SEED,
        unnorm_key: str = DEFAULT_UNNORM_KEY,
    ) -> None:
        self._vla_arena_root = vla_arena_root
        self._seed = seed
        self._unnorm_key = unnorm_key
        self._cfg: Any = None
        self._model: Any = None
        self._action_head: Any = None
        self._proprio_projector: Any = None
        self._noisy_action_projector: Any = None
        self._processor: Any = None
        self._resize_size: Any = None
        self._resize_fn: Any = None
        self._get_action_fn: Any = None
        self._process_action_fn: Any = None
        self._quat2axisangle_fn: Any = None

    def describe(self) -> PolicyCapabilities:
        return PolicyCapabilities(
            policy_name="openvla-oft-vla-arena",
            supported_benchmarks=("vla_arena",),
            supported_suites={"vla_arena": ALL_VLA_ARENA_SUITES},
            required_features=(
                "images.primary",
                "images.wrist",
                "state.proprioception",
                "language.instruction",
            ),
            action_representations={"vla_arena": "vla_arena.delta-eef-v1"},
            supported_action_chunk_sizes=(CHUNK_SIZE,),
            observation_strides={"vla_arena": CHUNK_SIZE},
            max_batch_size=1,
        )

    def load(self, ctx: SessionContext) -> PolicyCapabilities:
        if ctx.benchmark.name != "vla_arena" or ctx.benchmark.suite not in ALL_VLA_ARENA_SUITES:
            raise ValueError(
                f"OpenVLAOFTVlaArenaPolicy only supports vla_arena suites, got "
                f"{ctx.benchmark.name}/{ctx.benchmark.suite}"
            )
        _disable_tf_gpus()

        vla_arena_root = _resolve_vla_arena_root(self._vla_arena_root)
        if str(vla_arena_root) not in sys.path:
            sys.path.insert(0, str(vla_arena_root))

        from vla_arena.models.openvla_oft.evaluator import (  # type: ignore[import-not-found]
            GenerateConfig,
            initialize_model,
            process_action,
        )
        from vla_arena.models.openvla_oft.experiments.robot.openvla_utils import (  # type: ignore
            resize_image_for_policy,
        )
        from vla_arena.models.openvla_oft.experiments.robot.robot_utils import (  # type: ignore
            get_action,
            get_image_resize_size,
            set_seed_everywhere,
        )
        from vla_arena.models.openvla_oft.experiments.robot.vla_arena.vla_arena_utils import (  # noqa: E501
            quat2axisangle,
        )

        seed = self._seed
        unnorm_key = self._unnorm_key
        checkpoint = str(Path(ctx.checkpoint_path).expanduser().resolve())

        cfg = GenerateConfig(
            model_family="openvla",
            pretrained_checkpoint=checkpoint,
            use_l1_regression=True,
            use_diffusion=False,
            use_film=True,
            num_images_in_input=2,
            use_proprio=False,
            center_crop=True,
            num_open_loop_steps=CHUNK_SIZE,
            lora_rank=32,
            unnorm_key=unnorm_key,
            load_in_8bit=False,
            load_in_4bit=False,
            seed=seed,
        )
        set_seed_everywhere(cfg.seed)
        (
            self._model,
            self._action_head,
            self._proprio_projector,
            self._noisy_action_projector,
            self._processor,
        ) = initialize_model(cfg)
        self._cfg = cfg
        self._resize_size = get_image_resize_size(cfg)
        self._resize_fn = resize_image_for_policy
        self._get_action_fn = get_action
        self._process_action_fn = process_action
        self._quat2axisangle_fn = quat2axisangle
        return self.describe()

    def reset(self, ctx: EpisodeContext) -> None:
        del ctx

    def act(self, observation: Observation) -> ActionChunk:
        primary = np.asarray(observation.features["images.primary"], dtype=np.uint8)
        wrist = np.asarray(observation.features["images.wrist"], dtype=np.uint8)
        proprio = np.asarray(observation.features["state.proprioception"], dtype=np.float32)
        instruction = str(observation.features["language.instruction"])

        img_resized = self._resize_fn(primary, self._resize_size)
        wrist_resized = self._resize_fn(wrist, self._resize_size)
        state = np.concatenate(
            (
                proprio[:3],
                self._quat2axisangle_fn(proprio[3:7]),
                proprio[7:9],
            )
        )
        obs_dict = {
            "full_image": img_resized,
            "wrist_image": wrist_resized,
            "state": state,
        }
        raw_actions = self._get_action_fn(
            self._cfg,
            self._model,
            obs_dict,
            instruction,
            processor=self._processor,
            action_head=self._action_head,
            proprio_projector=self._proprio_projector,
            noisy_action_projector=self._noisy_action_projector,
            use_film=self._cfg.use_film,
        )
        processed = [
            np.asarray(
                self._process_action_fn(
                    np.asarray(action, dtype=np.float64),
                    self._cfg.model_family,
                ),
                dtype=np.float64,
            )
            for action in raw_actions[:CHUNK_SIZE]
        ]
        chunk = np.stack(processed, axis=0)
        if chunk.shape != (CHUNK_SIZE, 7) or not np.isfinite(chunk).all():
            raise ValueError(f"Expected finite ({CHUNK_SIZE}, 7) float64 action chunk, got {chunk.shape}")
        return ActionChunk(actions=chunk)

    def unload(self) -> None:
        import gc

        self._model = None
        self._action_head = None
        self._proprio_projector = None
        self._noisy_action_projector = None
        self._processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve OpenVLA-OFT on VLA-Arena via RoboScope Kit")
    parser.add_argument(
        "--vla-arena-root",
        type=Path,
        default=None,
        help="Path to the built VLA-Arena checkout (default: ~/.roboscope/benchmarks/vla_arena/VLA-Arena)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Model RNG seed (default: 7)")
    parser.add_argument(
        "--unnorm-key",
        default=DEFAULT_UNNORM_KEY,
        help="Action un-normalization key (default: vla_arena_l0_l)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    from roboscope_kit.server import run

    args = parse_args(argv)
    run(
        OpenVLAOFTVlaArenaPolicy(
            vla_arena_root=args.vla_arena_root,
            seed=args.seed,
            unnorm_key=args.unnorm_key,
        )
    )


if __name__ == "__main__":
    main()
