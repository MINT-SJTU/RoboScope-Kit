"""Stateful StarVLA Policy for RoboScope Kit's SimplerEnv benchmark.

Serves StarVLA checkpoints (such as ``StarVLA/Qwen3VL-GR00T-Bridge-RT-1``) on
SimplerEnv's ``simpler-env-v1`` protocol. Validated scope is currently
``widowx_visual_matching``; Google Robot suites
(``google_robot_visual_matching``, ``google_robot_variant_aggregation``) and
their Google-specific post-processing hooks below are ported from upstream
StarVLA's interface but have not been formally evaluated and remain
untested/future work.

The post-processing is a port of StarVLA's SimplerEnv client at the pinned revision
(``examples/simBenchmarks/SimplerEnv/eval_files/model2simpler_interface.py``'s
``ModelClient.step`` and ``adaptive_ensemble.py``), not an import of it: upstream keeps one
episode's state on the client instance and imports ``matplotlib``, ``transforms3d`` and its
websocket client at module level. This port keeps the state per ``episode_id``, so one
replica can serve concurrent SimplerEnv workers. A change to those upstream files is not
picked up; ``tests/test_starvla_simpler_policy.py`` compares this port with values recorded
from upstream's ``ModelClient``. Steps:

- OpenCV ``INTER_AREA`` resizing of ``images.primary`` to ``224x224``;
- fail-fast suite-aware ``unnorm_key`` resolution (``oxe_bridge`` on WidowX;
  ``oxe_rt1`` for untested Google Robot suites) when ``inference.unnorm_key`` is
  omitted;
- cosine-similarity ``AdaptiveEnsembler`` over predicted ``(T, 7)`` chunks
  (default horizon 7 on WidowX, 2 on Google Robot, ``alpha=0.1``), in the chunk's
  ``float32``; the horizon may not exceed the predicted chunk length;
- static XYZ Euler-to-axis-angle conversion, the steps of
  ``transforms3d.euler.euler2axangle(..., axes="sxyz")``;
- WidowX gripper binarization (``2 * (open_gripper > 0.5) - 1``), plus untested
  Google Robot 10-step sticky relative gripper filtering and mid-episode
  instruction-change resets;
- ``(1, 8)`` ``float64`` output ``[world_vector(3), rot_axangle(3), gripper(1), 0.0]``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from starvla_policy import (
    InferenceConfig,
    StarVLAPolicy,
    _finite_number,
    _positive_integer,
    _require_keys,
    _string_feature,
)

from roboscope_kit.policy import (
    ActionChunk,
    EpisodeContext,
    Observation,
    PolicyCapabilities,
    SessionContext,
)
from roboscope_kit.server import run

BENCHMARK = "simpler_env"
SIMPLER_ENV_SUITES = (
    "widowx_visual_matching",
    "google_robot_visual_matching",
    "google_robot_variant_aggregation",
)
SIMPLER_POLICY_SETUPS = frozenset({"widowx_bridge", "google_robot"})
SUITE_UNNORM_KEYS: dict[str, str] = {
    "widowx_visual_matching": "oxe_bridge",
    "google_robot_visual_matching": "oxe_rt1",
    "google_robot_variant_aggregation": "oxe_rt1",
}


def policy_setup_for_suite(suite: str) -> str:
    """Map a RoboScope Kit ``simpler_env`` suite name to its upstream ``policy_setup``."""
    if suite.startswith("widowx"):
        return "widowx_bridge"
    if suite.startswith("google_robot"):
        return "google_robot"
    raise ValueError(
        f"unsupported SimplerEnv suite {suite!r}; expected one of {', '.join(SIMPLER_ENV_SUITES)}"
    )


_FLOAT_EPS = np.finfo(np.float64).eps


def euler_sxyz_to_axangle(roll: float, pitch: float, yaw: float) -> tuple[np.ndarray, float]:
    """Convert static XYZ Euler angles (roll, pitch, yaw) to ``(axis, angle)``.

    The steps of ``transforms3d.euler.euler2axangle(roll, pitch, yaw, axes="sxyz")``
    (``euler2quat``, then ``quat2axangle``) in transforms3d 0.4.2, which StarVLA's
    SimplerEnv client calls, without requiring ``transforms3d``.
    """
    ci, si = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cj, sj = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    ck, sk = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cc, cs, sc, ss = ci * ck, ci * sk, si * ck, si * sk
    quat = np.empty((4,))
    quat[0] = cj * cc + sj * ss
    quat[1] = cj * sc - sj * cs
    quat[2] = cj * ss + sj * cc
    quat[3] = cj * cs - sj * sc

    norm2 = np.sum(quat**2)
    if not np.isfinite(norm2):
        return np.array([1.0, 0.0, 0.0]), float("nan")
    if norm2 < _FLOAT_EPS**2:
        return np.array([1.0, 0.0, 0.0]), 0.0
    if norm2 != 1:
        quat = quat / math.sqrt(norm2)
    xyz = quat[1:]
    len2 = np.sum(xyz**2)
    if len2 < (_FLOAT_EPS * 3) ** 2:
        return np.array([1.0, 0.0, 0.0]), 0.0
    angle = 2 * math.acos(max(min(quat[0], 1), -1))
    return xyz / math.sqrt(len2), angle


@dataclass(frozen=True)
class SimplerEnvConfig:
    """Optional ``simpler_env`` configuration section in a StarVLA snapshot's ``config.yaml``."""

    action_scale: float = 1.0
    action_ensemble: bool = True
    action_ensemble_horizon: int | None = None
    adaptive_ensemble_alpha: float = 0.1


def parse_simpler_config(config: Mapping[str, Any]) -> SimplerEnvConfig:
    """Parse the optional top-level ``simpler_env`` mapping from a snapshot config."""
    raw = config.get("simpler_env")
    if raw is None:
        return SimplerEnvConfig()
    if not isinstance(raw, Mapping):
        raise ValueError("StarVLA config field simpler_env must be a mapping when provided")
    _require_keys(
        raw,
        required=set(),
        optional={
            "action_scale",
            "action_ensemble",
            "action_ensemble_horizon",
            "adaptive_ensemble_alpha",
        },
        field="simpler_env",
    )
    action_scale = _finite_number(raw, "action_scale") if "action_scale" in raw else 1.0
    if action_scale <= 0.0:
        raise ValueError("StarVLA simpler_env.action_scale must be positive")
    action_ensemble_raw = raw.get("action_ensemble", True)
    if not isinstance(action_ensemble_raw, bool):
        raise ValueError("StarVLA simpler_env.action_ensemble must be a boolean")
    horizon_raw = raw.get("action_ensemble_horizon")
    action_ensemble_horizon = (
        None if horizon_raw is None else _positive_integer(raw, "action_ensemble_horizon")
    )
    alpha = _finite_number(raw, "adaptive_ensemble_alpha") if "adaptive_ensemble_alpha" in raw else 0.1
    return SimplerEnvConfig(
        action_scale=action_scale,
        action_ensemble=action_ensemble_raw,
        action_ensemble_horizon=action_ensemble_horizon,
        adaptive_ensemble_alpha=alpha,
    )


def default_ensemble_horizon(policy_setup: str) -> int:
    """StarVLA's ``ModelClient`` default ``action_ensemble_horizon`` for a ``policy_setup``."""
    return 7 if policy_setup == "widowx_bridge" else 2


class AdaptiveEnsembler:
    """Cosine-similarity weighted temporal action ensembler from StarVLA SimplerEnv.

    Computes in the dtype of the chunks it receives, as upstream's ``adaptive_ensemble.py``
    does with the ``float32`` actions its policy server returns.
    """

    def __init__(self, pred_action_horizon: int, adaptive_ensemble_alpha: float = 0.1) -> None:
        if pred_action_horizon < 1:
            raise ValueError(f"pred_action_horizon must be positive, got {pred_action_horizon}")
        self.pred_action_horizon = int(pred_action_horizon)
        self.adaptive_ensemble_alpha = float(adaptive_ensemble_alpha)
        self.action_history: deque[np.ndarray] = deque(maxlen=self.pred_action_horizon)

    def reset(self) -> None:
        self.action_history.clear()

    def ensemble_action(self, cur_action: np.ndarray) -> np.ndarray:
        cur_action = np.asarray(cur_action)
        self.action_history.append(cur_action)
        num_actions = len(self.action_history)
        if cur_action.ndim == 1:
            curr_act_preds = np.stack(self.action_history)
        else:
            # The chunk predicted i steps ago contributes its action i; the load-time check
            # action_ensemble_horizon <= action_horizon keeps every index inside its chunk.
            curr_act_preds = np.stack(
                [
                    pred_actions[idx]
                    for idx, pred_actions in zip(
                        range(num_actions - 1, -1, -1), self.action_history, strict=True
                    )
                ]
            )

        ref = curr_act_preds[num_actions - 1, :]
        dot_product = np.sum(curr_act_preds * ref, axis=1)
        norm_previous_pred = np.linalg.norm(curr_act_preds, axis=1)
        norm_ref = np.linalg.norm(ref)
        cos_similarity = dot_product / (norm_previous_pred * norm_ref + 1e-7)

        weights = np.exp(self.adaptive_ensemble_alpha * cos_similarity)
        weights = weights / weights.sum()
        return np.sum(weights[:, None] * curr_act_preds, axis=0)


@dataclass
class SimplerEnvEpisodeState:
    """Mutable per-episode state matching StarVLA's SimplerEnv ``ModelClient``."""

    policy_setup: str
    sticky_gripper_num_repeat: int
    ensembler: AdaptiveEnsembler | None
    task_description: str | None = None
    sticky_action_is_on: bool = False
    gripper_action_repeat: int = 0
    # Gripper values stay in the dtype of the predicted chunk, as upstream keeps them.
    sticky_gripper_action: Any = 0.0
    previous_gripper_action: Any = None

    def reset_for_instruction(self, instruction: str | None) -> None:
        self.task_description = instruction
        if self.ensembler is not None:
            self.ensembler.reset()
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None


@dataclass
class SimplerEnvPostprocessor:
    """Converts unnormalized StarVLA ``(T, 7)`` chunks into SimplerEnv ``(1, 8)`` float64 actions."""

    default_policy_setup: str
    action_horizon: int
    action_scale: float = 1.0
    action_ensemble: bool = True
    action_ensemble_horizon: int | None = None
    adaptive_ensemble_alpha: float = 0.1
    episodes: dict[str, SimplerEnvEpisodeState] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(self.action_scale) or self.action_scale <= 0.0:
            raise ValueError(f"action_scale must be finite and positive, got {self.action_scale}")
        if self.action_ensemble_horizon is not None and self.action_ensemble_horizon < 1:
            raise ValueError(f"action_ensemble_horizon must be positive, got {self.action_ensemble_horizon}")
        self.ensemble_horizon(self.default_policy_setup)

    def ensemble_horizon(self, policy_setup: str) -> int:
        """The ensembler window for ``policy_setup``, checked against the predicted chunk length.

        Upstream's ensembler indexes action i of the chunk predicted i steps ago, so a window
        longer than the chunk would read past it (upstream raises ``IndexError`` mid-episode).
        """
        if policy_setup not in SIMPLER_POLICY_SETUPS:
            raise ValueError(
                f"unsupported SimplerEnv policy_setup {policy_setup!r}; "
                f"expected one of {sorted(SIMPLER_POLICY_SETUPS)}"
            )
        horizon = (
            self.action_ensemble_horizon
            if self.action_ensemble_horizon is not None
            else default_ensemble_horizon(policy_setup)
        )
        if self.action_ensemble and horizon > self.action_horizon:
            raise ValueError(
                f"simpler_env.action_ensemble_horizon ({horizon}) for {policy_setup} cannot exceed "
                f"framework.action_model.action_horizon ({self.action_horizon})"
            )
        return horizon

    def _new_state(self, policy_setup: str) -> SimplerEnvEpisodeState:
        horizon = self.ensemble_horizon(policy_setup)
        ensembler = (
            AdaptiveEnsembler(horizon, self.adaptive_ensemble_alpha) if self.action_ensemble else None
        )
        return SimplerEnvEpisodeState(
            policy_setup=policy_setup,
            sticky_gripper_num_repeat=1 if policy_setup == "widowx_bridge" else 10,
            ensembler=ensembler,
        )

    def reset_episode(self, episode_id: str, metadata: Mapping[str, Any] | None = None) -> None:
        raw_setup = (metadata or {}).get("policy_setup")
        setup = str(raw_setup) if raw_setup else self.default_policy_setup
        self.episodes[episode_id] = self._new_state(setup)

    def end_episode(self, episode_id: str) -> None:
        self.episodes.pop(episode_id, None)

    def clear(self) -> None:
        self.episodes.clear()

    def step(
        self,
        *,
        episode_id: str,
        instruction: str,
        raw_actions: np.ndarray,
    ) -> np.ndarray:
        """Convert one unnormalized ``(T, 7)`` StarVLA prediction to ``(1, 8)`` float64.

        Follows ``ModelClient.step`` operation by operation, in the dtype of the predicted
        chunk (``float32`` from ``PolicyNormProcessor.unapply_actions``) up to the rotation,
        which upstream converts in ``float64``.
        """
        state = self.episodes.get(episode_id)
        if state is None:
            raise RuntimeError(f"StarVLASimplerPolicy action requested for unknown episode {episode_id!r}")

        if instruction != state.task_description:
            state.reset_for_instruction(instruction)

        actions = np.asarray(raw_actions)
        if actions.ndim != 2 or actions.shape[0] < 1 or actions.shape[1] != 7:
            raise ValueError(f"SimplerEnv expects unnormalized (T, 7) actions, got {actions.shape}")
        if not np.issubdtype(actions.dtype, np.floating):
            raise ValueError(f"SimplerEnv expects floating-point actions, got {actions.dtype}")

        step_action = state.ensembler.ensemble_action(actions) if state.ensembler is not None else actions[0]

        world_vector = step_action[:3] * self.action_scale
        roll, pitch, yaw = np.asarray(step_action[3:6], dtype=np.float64)
        axis, angle = euler_sxyz_to_axangle(roll, pitch, yaw)
        rot_axangle = axis * angle * self.action_scale
        open_gripper = step_action[6]

        if state.policy_setup == "google_robot":
            if state.previous_gripper_action is None:
                relative_gripper = 0.0
                state.previous_gripper_action = open_gripper
            else:
                relative_gripper = state.previous_gripper_action - open_gripper

            if abs(relative_gripper) > 0.5 and not state.sticky_action_is_on:
                state.sticky_action_is_on = True
                state.sticky_gripper_action = relative_gripper
                state.previous_gripper_action = open_gripper

            if state.sticky_action_is_on:
                state.gripper_action_repeat += 1
                relative_gripper = state.sticky_gripper_action

            if state.gripper_action_repeat == state.sticky_gripper_num_repeat:
                state.sticky_action_is_on = False
                state.gripper_action_repeat = 0
                state.sticky_gripper_action = 0.0

            gripper = relative_gripper
        else:
            gripper = 2.0 * float(open_gripper > 0.5) - 1.0

        vector = np.array(
            [
                float(world_vector[0]),
                float(world_vector[1]),
                float(world_vector[2]),
                float(rot_axangle[0]),
                float(rot_axangle[1]),
                float(rot_axangle[2]),
                float(gripper),
                0.0,
            ],
            dtype=np.float64,
        )
        if not np.isfinite(vector).all():
            raise ValueError("StarVLASimplerPolicy produced non-finite actions")
        return np.ascontiguousarray(vector.reshape(1, 8))


class StarVLASimplerPolicy(StarVLAPolicy):
    """Stateful StarVLA ``Policy`` adapter for RoboScope Kit's ``simpler_env`` benchmark."""

    def __init__(self) -> None:
        super().__init__()
        self._session_suite: str | None = None
        self.simpler_config: SimplerEnvConfig | None = None
        self.postprocessor: SimplerEnvPostprocessor | None = None

    def load(self, context: SessionContext) -> PolicyCapabilities:
        if context.benchmark.name != BENCHMARK or context.benchmark.suite not in SIMPLER_ENV_SUITES:
            raise ValueError(
                f"StarVLASimplerPolicy serves {BENCHMARK} suites {', '.join(SIMPLER_ENV_SUITES)}; "
                f"got {context.benchmark.name}/{context.benchmark.suite}"
            )
        self._session_suite = context.benchmark.suite
        return super().load(context)

    def _initialize_runtime(
        self,
        checkpoint: Path,
        loaded: Any,
        config: InferenceConfig,
    ) -> None:
        assert self._session_suite is not None
        if config.action_dim != 7:
            raise ValueError(f"StarVLASimplerPolicy expects a 7-D action checkpoint, got {config.action_dim}")
        if config.execute_horizon != 1:
            raise ValueError(
                f"StarVLASimplerPolicy requires inference.execute_horizon == 1, got {config.execute_horizon}"
            )
        if config.max_batch_size != 1:
            raise ValueError(
                f"StarVLASimplerPolicy requires inference.max_batch_size == 1, got {config.max_batch_size}"
            )
        if config.inputs.state:
            raise ValueError("StarVLASimplerPolicy does not accept state inputs on simpler_env")
        if config.transforms:
            raise ValueError(
                "StarVLASimplerPolicy applies SimplerEnv post-processing directly; "
                "omit inference.action_transforms"
            )

        simpler_config = parse_simpler_config(loaded.config)
        postprocessor = SimplerEnvPostprocessor(
            default_policy_setup=policy_setup_for_suite(self._session_suite),
            action_horizon=config.action_horizon,
            action_scale=simpler_config.action_scale,
            action_ensemble=simpler_config.action_ensemble,
            action_ensemble_horizon=simpler_config.action_ensemble_horizon,
            adaptive_ensemble_alpha=simpler_config.adaptive_ensemble_alpha,
        )
        effective_unnorm_key = config.unnorm_key
        if effective_unnorm_key is None:
            candidate = SUITE_UNNORM_KEYS[self._session_suite]
            norm_stats = getattr(loaded, "norm_stats", None)
            if not isinstance(norm_stats, Mapping) or candidate not in norm_stats:
                available = sorted(map(str, norm_stats)) if isinstance(norm_stats, Mapping) else []
                raise ValueError(
                    f"StarVLASimplerPolicy requires unnorm_key {candidate!r} for suite "
                    f"{self._session_suite!r}, but checkpoint dataset_statistics.json provides "
                    f"{available}; set inference.unnorm_key explicitly to override"
                )
            effective_unnorm_key = candidate

        resolved_config = (
            replace(config, unnorm_key=effective_unnorm_key)
            if effective_unnorm_key != config.unnorm_key
            else config
        )
        super()._initialize_runtime(checkpoint, loaded, resolved_config)
        self.simpler_config = simpler_config
        self.postprocessor = postprocessor

    def reset(self, context: EpisodeContext) -> None:
        if self.postprocessor is None:
            raise RuntimeError("StarVLASimplerPolicy is not loaded")
        self.postprocessor.reset_episode(context.episode_id, context.metadata)

    def act_batch(self, observations: tuple[Observation, ...]) -> tuple[ActionChunk, ...]:
        if self.postprocessor is None:
            raise RuntimeError("StarVLASimplerPolicy is not loaded")
        normalized = self._predict_normalized(observations)
        return tuple(
            ActionChunk(
                self.postprocessor.step(
                    episode_id=observation.episode_id,
                    instruction=_string_feature(observation.features, self.config.inputs.language),
                    raw_actions=self._unnormalize(row),
                )
            )
            for observation, row in zip(observations, normalized, strict=True)
        )

    def end_episode(self, episode_id: str) -> None:
        if self.postprocessor is not None:
            self.postprocessor.end_episode(episode_id)

    def unload(self) -> None:
        if self.postprocessor is not None:
            self.postprocessor.clear()
        self.postprocessor = None
        self.simpler_config = None
        self._session_suite = None
        super().unload()


def main() -> None:
    run(StarVLASimplerPolicy())


if __name__ == "__main__":
    main()
