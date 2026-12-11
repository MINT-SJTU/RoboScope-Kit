"""LeRobot X-VLA Policy for LIBERO-Pro2.0 in RoboScope Kit.

Runs the public ``lerobot/xvla-libero`` checkpoint with LeRobot's X-VLA implementation and LIBERO
processors, the model path of LIBERO-Pro2.0's reference xVLA runner (``libero_remote/runner/xvla.py``
in LIBERO-Pro-Team/LIBERO-Pro2.0). The observation mapping, processors and action conversion follow
that runner step by step, so the Kit and the upstream evaluator feed the model the same inputs:

- both cameras go back to the simulator's raw orientation (the Kit worker sends them upright, the
  upstream service sends them as rendered), and LeRobot's LIBERO processor rotates the agent view;
- the state is the end-effector position, the end-effector rotation matrix in the controller frame
  and the gripper joints;
- actions are absolute end-effector targets (``libero.absolute-eef-v1``): position, axis-angle and
  gripper.

Environment:
- ``XVLA_LEROBOT_MODEL``: a local copy of ``lerobot/xvla-libero`` at revision
  ``12e8783e996944f5c97e490d37d4c145484ed70a`` (the revision LeRobot 0.6.1's processors load);
- ``XVLA_LEROBOT_TOKENIZER``: a local copy of ``facebook/bart-large``'s tokenizer files at revision
  ``cb48c1365bd826bd521f650dc2e0940aee54720c``.

The flow-matching noise of every episode comes from its own random stream, seeded with the episode's
environment seed when the episode starts, as LIBERO-Pro2.0's adapter contract asks. Episodes that
share this Policy replica keep separate streams, so a result does not depend on how Workers interleave.

The Policy server answers every connection on a new thread. PyTorch keeps cuBLAS and cuDNN handles, their
workspaces and the cuDNN benchmark cache per thread, so the model is loaded and run on one thread of its
own; otherwise every request would pay a new handle and a new cuDNN algorithm search and keep its memory.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from roboscope_kit.policy import (
    ActionChunk,
    EpisodeContext,
    Observation,
    Policy,
    PolicyCapabilities,
    SessionContext,
)

SUPPORTED_SUITES = {"libero_pro_2": ("libero_spatial", "libero_object", "libero_goal", "libero_10")}
REQUIRED_FEATURES = ("images.primary", "images.wrist", "state.proprioception", "language.instruction")
# robot0_eef_quat is the end-effector site's orientation; X-VLA was trained on the controller's
# ee_ori_mat, a fixed quarter turn about z from it (upstream LIBERO_EEF_SITE_TO_CONTROLLER_ROTATION).
EEF_SITE_TO_CONTROLLER = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float32)


def quat_xyzw_to_matrix(value: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if quaternion.shape != (4,) or not np.isfinite(norm) or norm <= np.finfo(np.float64).eps:
        raise ValueError(f"X-VLA needs a finite non-zero xyzw quaternion, got {value!r}")
    x, y, z, w = quaternion / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def lerobot_libero_observation(features: dict[str, Any]) -> dict[str, Any]:
    """The upstream runner's to_lerobot_libero_observation, from a Kit LIBERO observation."""
    state = np.asarray(features["state.proprioception"], dtype=np.float32).reshape(-1)
    if state.shape != (16,):
        raise ValueError(f"LIBERO proprioception has {state.shape[0]} values, expected 16")
    rotation = quat_xyzw_to_matrix(state[3:7]) @ EEF_SITE_TO_CONTROLLER

    def batch(value: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(value, dtype=np.float32)[np.newaxis, ...]

    def raw(image: Any) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(image, dtype=np.uint8)[::-1, ::-1])

    return {
        "pixels": {"image": raw(features["images.primary"]), "image2": raw(features["images.wrist"])},
        "robot_state": {
            "eef": {"pos": batch(state[0:3]), "quat": batch(state[3:7]), "mat": batch(rotation)},
            "gripper": {"qpos": batch(state[7:9])},
        },
    }


class XvlaLeRobotPolicy(Policy):
    def __init__(self) -> None:
        self.policy = None
        self._rng: dict[str, tuple[Any, Any]] = {}
        self._model_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="xvla-model")

    def load(self, context: SessionContext) -> PolicyCapabilities:
        return self._model_thread.submit(self._load, context).result()

    def _load(self, context: SessionContext) -> PolicyCapabilities:
        import torch  # noqa: PLC0415
        from lerobot.envs.utils import preprocess_observation  # noqa: PLC0415
        from lerobot.policies import make_pre_post_processors  # noqa: PLC0415
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy  # noqa: PLC0415
        from lerobot.policies.xvla.processor_xvla import make_xvla_libero_pre_post_processors  # noqa: PLC0415

        benchmark = context.benchmark.name
        if benchmark not in SUPPORTED_SUITES:
            raise ValueError(
                f"the LeRobot X-VLA Policy supports {sorted(SUPPORTED_SUITES)}; got {benchmark!r}"
            )
        model_path = os.environ["XVLA_LEROBOT_MODEL"]
        tokenizer_path = os.environ["XVLA_LEROBOT_TOKENIZER"]
        device = "cuda"
        policy = XVLAPolicy.from_pretrained(model_path)
        normalize_declared_image_views(policy)
        policy.config.device = device
        policy.to(device)
        policy.eval()
        self.policy_preprocessor, self.policy_postprocessor = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=model_path,
            preprocessor_overrides={
                "device_processor": {"device": device},
                "tokenizer_processor": {"tokenizer_name": tokenizer_path},
            },
        )
        self.env_preprocessor, self.env_postprocessor = make_xvla_libero_pre_post_processors()
        self.preprocess_observation = preprocess_observation
        # The upstream runner's inference settings.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        self.use_amp = bool(getattr(policy.config, "use_amp", False))
        self.device = device
        self.policy = policy
        self.chunk_size = int(policy.config.n_action_steps)
        return PolicyCapabilities(
            supported_benchmarks=(benchmark,),
            supported_suites=SUPPORTED_SUITES,
            required_features=REQUIRED_FEATURES,
            max_batch_size=1,
            supported_action_chunk_sizes=(self.chunk_size,),
            action_representations={benchmark: "libero.absolute-eef-v1"},
            observation_strides={benchmark: 1},
        )

    def reset(self, context: EpisodeContext) -> None:
        self._model_thread.submit(self._reset, context).result()

    def _reset(self, context: EpisodeContext) -> None:
        import torch  # noqa: PLC0415

        seed = int(context.metadata["seed"])
        cpu = torch.Generator().manual_seed(seed).get_state()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(seed)
            cuda = torch.cuda.get_rng_state()
        self._rng[context.episode_id] = (cpu, cuda)

    def end_episode(self, episode_id: str) -> None:
        self._rng.pop(episode_id, None)

    def act(self, observation: Observation) -> ActionChunk:
        return self._model_thread.submit(self._act, observation).result()

    def _act(self, observation: Observation) -> ActionChunk:
        import torch  # noqa: PLC0415

        if self.policy is None:
            raise RuntimeError("the LeRobot X-VLA Policy requires load() before act()")
        features = observation.features
        batch = self.preprocess_observation(lerobot_libero_observation(features))
        batch["task"] = [str(features["language.instruction"])]
        batch = self.policy_preprocessor(self.env_preprocessor(batch))
        cpu, cuda = self._rng[observation.episode_id]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(cuda)
            with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=self.use_amp):
                self.policy.reset()
                chunk = self.policy.predict_action_chunk(batch)
            self._rng[observation.episode_id] = (torch.get_rng_state(), torch.cuda.get_rng_state())
        actions = []
        for index in range(self.chunk_size):
            action = self.policy_postprocessor(chunk[:, index])
            action = self.env_postprocessor({"action": action})["action"]
            action = np.asarray(action.detach().cpu().numpy() if hasattr(action, "detach") else action)
            if action.shape != (1, 7) or not np.isfinite(action).all():
                raise ValueError(f"X-VLA returned an invalid LIBERO action {action!r}")
            actions.append(action[0].astype(np.float32))
        return ActionChunk(actions=np.stack(actions))

    def unload(self) -> None:
        self.policy = None
        self._rng.clear()
        self._model_thread.shutdown()


def normalize_declared_image_views(policy: Any) -> None:
    """Upstream _normalize_declared_image_views: count a checkpoint's declared empty camera once."""
    config = getattr(policy, "config", None)
    image_features = getattr(config, "image_features", None)
    empty_count = int(getattr(config, "empty_cameras", 0) or 0)
    if not isinstance(image_features, dict) or empty_count <= 0:
        return
    if not {f"observation.images.empty_camera_{index}" for index in range(empty_count)} <= set(
        image_features
    ):
        return
    declared_views = getattr(config, "num_image_views", None)
    if declared_views is not None and declared_views > len(image_features):
        config.num_image_views = len(image_features)


def main() -> None:
    from roboscope_kit.server import run  # noqa: PLC0415

    run(XvlaLeRobotPolicy())


if __name__ == "__main__":
    main()
