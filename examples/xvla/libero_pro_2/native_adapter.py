"""LIBERO-Pro2.0 native evaluator adapter for the LeRobot X-VLA checkpoint.

Upstream's batch evaluator (``scripts/run_policy.py --adapter-factory``) loads a user adapter with
``reset(context)``, ``act(observation)`` and ``close()``. This one wraps upstream's own reference xVLA
model path, ``libero_remote.runner.xvla.XVLAPolicyAdapter``, and adds two things the adapter contract
asks of the user: ``reset`` seeds the model's random stream with the episode seed, and every step is
logged (observation digest, instruction, action) so a run can be paired with the Kit's ``--trace``
records step by step.

    python scripts/run_policy.py --base-url "$LIBERO_REMOTE_URL" --run-id RUN_ID \
        --adapter-factory native_adapter:create_adapter --adapter-kwargs adapter.json --output-dir OUT

with ``adapter.json`` = ``{"model_path": ..., "tokenizer_path": ..., "trace_dir": ...}``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

# The Kit worker's observation trace (roboscope_kit.runtime.benchmarks.libero_pro_2.worker), over the
# upstream service's names for the same arrays.
IMAGE_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
STATE_KEYS = (
    "robot0_eef_pos",
    "robot0_eef_quat_xyzw",
    "robot0_gripper_qpos",
    "robot0_joint_pos",
)


def observation_trace(observation: dict[str, Any]) -> dict[str, Any]:
    digest = hashlib.sha256()
    for key in IMAGE_KEYS:
        digest.update(np.ascontiguousarray(observation[key], dtype=np.uint8))
    state = np.concatenate(
        [
            np.asarray(observation[key], dtype=np.float32).reshape(-1)
            for key in STATE_KEYS
        ]
    )
    return {"images": digest.hexdigest()[:16], "state": state.tolist()}


class NativeXvlaAdapter:
    def __init__(
        self, model_path: str, tokenizer_path: str, trace_dir: str, device: str = "cuda"
    ) -> None:
        from libero_remote.runner.xvla import XVLAPolicyAdapter

        self.policy = XVLAPolicyAdapter.load(
            model_path, device=device, tokenizer_path=tokenizer_path
        )
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.trace: list[dict[str, Any]] = []
        self.episode: dict[str, Any] = {}

    def reset(self, context: Any) -> None:
        import torch

        self._flush()
        spec = context.episode_spec
        torch.manual_seed(int(spec["seed"]))
        self.policy.reset()
        self.episode = {
            "job_id": context.job_id,
            "suite": spec["suite"],
            "task_id": int(spec["task_id"]),
            "case_id": str(spec.get("variant", "base")).upper(),
            "seed": int(spec["seed"]),
            "init_state_id": int(spec["init_state_id"]),
            "max_steps": spec.get("max_steps"),
            "control_mode": spec.get("control_mode"),
        }
        self.trace = []

    def act(self, observation: dict[str, Any]) -> np.ndarray:
        instruction = str(observation["instruction"])
        action = np.asarray(
            self.policy.select_action(observation, instruction), dtype=np.float32
        )
        self.trace.append(
            {
                "step": int(observation["step_index"]),
                **observation_trace(observation),
                "instruction": instruction,
                "action": action.tolist(),
            }
        )
        return action

    def close(self) -> None:
        self._flush()

    def _flush(self) -> None:
        if not self.episode:
            return
        episode = self.episode
        name = f"{episode['suite']}-{episode['task_id']}-{episode['case_id']}-{episode['seed']}"
        (self.trace_dir / f"{name}.json").write_text(
            json.dumps({**self.episode, "trace": self.trace})
        )
        self.episode = {}


def create_adapter(**kwargs: Any) -> NativeXvlaAdapter:
    return NativeXvlaAdapter(**kwargs)
