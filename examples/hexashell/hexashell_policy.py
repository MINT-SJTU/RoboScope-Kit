# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Serve HexaShell (https://github.com/HexaFuture/HexaShell) on RoboDojo via RoboScope Kit.

Uses Kit's general interactive Policy protocol:
- ``ActionChunk(..., observe_images=False)`` during closed-loop motion steps (``goto``/``gripper``/
  ``home``), so RoboDojo skips unused camera readbacks (and intermediate RTX renders in ``fast`` mode)
  while preserving every-step proprioceptive feedback for stall, slip, and settle checks.
- ``EpisodeControl("observe")`` on demand whenever ``RobotHost.pictures_now()`` requests camera frames,
  capturing converged RGB observations without advancing a simulator step.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from roboscope_kit import (
    ActionChunk,
    EpisodeContext,
    EpisodeControl,
    Observation,
    Policy,
    PolicyCapabilities,
    SessionContext,
    run,
)

ROBODOJO_FEATURES = (
    "images.head",
    "images.left_wrist",
    "images.right_wrist",
    "state.joints",
    "state.ee_pose",
    "language.instruction",
)
ROBODOJO_CAMERAS = (
    ("images.head", "cam_head"),
    ("images.left_wrist", "cam_left_wrist"),
    ("images.right_wrist", "cam_right_wrist"),
)
DEFAULT_HEXASHELL_DIR = Path.home() / ".roboscope" / "HexaShell"


def action_dict_to_vector(action: dict[str, Any]) -> np.ndarray:
    """Convert a RoboDojo joint-space action dict into Kit's 14-D ``x5-joint-v1`` vector."""
    left_arm = np.asarray(action["left_arm_joint_state"], dtype=np.float32).reshape(6)
    left_ee = np.asarray(action["left_ee_joint_state"], dtype=np.float32).reshape(1)
    right_arm = np.asarray(action["right_arm_joint_state"], dtype=np.float32).reshape(6)
    right_ee = np.asarray(action["right_ee_joint_state"], dtype=np.float32).reshape(1)
    return np.concatenate((left_arm, left_ee, right_arm, right_ee)).astype(np.float32, copy=False)


def observation_to_hexashell(observation: Observation) -> dict[str, Any]:
    """Reconstruct RoboDojo's native observation dict for HexaShell's ``parse_obs``."""
    native = observation.metadata.get("robodojo_native")
    status = dict(observation.metadata.get("robodojo_status") or {})
    if isinstance(native, dict) and isinstance(native.get("state"), dict):
        state = dict(native["state"])
        vision = {
            cam: dict(val) if isinstance(val, dict) else val
            for cam, val in (native.get("vision") or {}).items()
        }
        other = dict(native.get("other") or {})
    else:
        joints = np.asarray(observation.features["state.joints"], dtype=np.float32).reshape(14)
        ee_pose = np.asarray(observation.features["state.ee_pose"], dtype=np.float32).reshape(14)
        state = {
            "left_arm_joint_state": joints[:6].copy(),
            "left_ee_joint_state": joints[6:7].copy(),
            "right_arm_joint_state": joints[7:13].copy(),
            "right_ee_joint_state": joints[13:14].copy(),
            "left_ee_pose": ee_pose[:7].copy(),
            "right_ee_pose": ee_pose[7:14].copy(),
        }
        vision = {}
        other = {}

    if not observation.metadata.get("images_omitted"):
        for feature, cam_key in ROBODOJO_CAMERAS:
            if feature in observation.features:
                cam_entry = dict(vision.get(cam_key) or {})
                cam_entry["color"] = np.asarray(observation.features[feature], dtype=np.uint8)
                vision[cam_key] = cam_entry

    additional = dict(other.get("additional_info") or {})
    if status:
        additional["hexashell"] = status
    other["additional_info"] = additional
    return {
        "vision": vision,
        "state": state,
        "instruction": str(observation.features.get("language.instruction", "")),
        **other,
    }


def _import_hexashell(repo_dir: Path) -> None:
    resolved = str(repo_dir.expanduser().resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)


class _KitBridge:
    """Thread-safe bridge translating HexaShell's ``Bridge`` API onto Kit interactive controls."""

    def __init__(self, poll_s: float = 5.0, *, observe_on_demand: bool = True) -> None:
        self.poll_s = max(0.05, float(poll_s))
        self.observe_on_demand = bool(observe_on_demand)
        self._cv = threading.Condition()
        self._obs: dict[str, Any] | None = None
        self._obs_seq = 0
        self._obs_has_images = False
        self._pending: ActionChunk | EpisodeControl | None = None
        self._finished = False
        self._verdict: dict[str, Any] | None = None
        self._abandoned = False
        # Counters for episode diagnostics.
        self.obs_full_count = 0
        self.obs_state_only_count = 0
        self.actions_out = 0
        self.observe_requests = 0
        self.waits = 0
        self.step_wait_s = 0.0
        self.observe_wait_s = 0.0

    # -- Kit PolicyServer side --------------------------------------------------------------------
    def offer_obs(self, obs: dict[str, Any], *, has_images: bool) -> int:
        with self._cv:
            self._obs = obs
            self._obs_seq += 1
            self._obs_has_images = has_images
            if has_images:
                self.obs_full_count += 1
            else:
                self.obs_state_only_count += 1
            self._cv.notify_all()
            return self._obs_seq

    def next_command(self) -> ActionChunk | EpisodeControl:
        deadline = time.monotonic() + self.poll_s
        with self._cv:
            while True:
                if self._pending is not None:
                    cmd, self._pending = self._pending, None
                    self._cv.notify_all()
                    return cmd
                if self._finished or self._abandoned or self._verdict is not None:
                    return EpisodeControl("finish")
                left = deadline - time.monotonic()
                if left <= 0:
                    self.waits += 1
                    return EpisodeControl("wait")
                self._cv.wait(left)

    def conclude(self, verdict: dict[str, Any]) -> None:
        with self._cv:
            self._verdict = dict(verdict or {})
            self._cv.notify_all()

    def abandon(self) -> None:
        with self._cv:
            self._abandoned = True
            self._cv.notify_all()

    # -- HexaShell episode thread side ------------------------------------------------------------
    @property
    def verdict(self) -> dict[str, Any] | None:
        with self._cv:
            return None if self._verdict is None else dict(self._verdict)

    @property
    def over(self) -> bool:
        with self._cv:
            return self._verdict is not None or self._abandoned

    def latest(self) -> tuple[int, dict[str, Any] | None]:
        with self._cv:
            return self._obs_seq, self._obs

    def _raise_if_over(self) -> None:
        if self._verdict is not None or self._abandoned:
            from hexashell.motion.driver import EpisodeOver

            reason = "abandoned" if self._abandoned else "ended"
            raise EpisodeOver(reason, self._verdict)

    @property
    def obs_has_images(self) -> bool:
        with self._cv:
            return self._obs_has_images

    def act(self, action: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        t0 = time.monotonic()
        chunk = ActionChunk(
            actions=action_dict_to_vector(action),
            observe_images=not self.observe_on_demand,
        )
        with self._cv:
            self._raise_if_over()
            seq = self._obs_seq
            self._pending = chunk
            self.actions_out += 1
            self._cv.notify_all()
            while self._obs_seq == seq:
                self._raise_if_over()
                self._cv.wait(1.0)
            self.step_wait_s += time.monotonic() - t0
            assert self._obs is not None
            return self._obs_seq, self._obs

    def observe(self) -> tuple[int, dict[str, Any]]:
        """Request a fresh visual observation at the current physics state (0 env steps)."""
        t0 = time.monotonic()
        with self._cv:
            self._raise_if_over()
            if self._obs is not None and self._obs_has_images:
                return self._obs_seq, self._obs
            seq = self._obs_seq
            self._pending = EpisodeControl("observe")
            self.observe_requests += 1
            self._cv.notify_all()
            while self._obs_seq == seq:
                self._raise_if_over()
                self._cv.wait(1.0)
            self.observe_wait_s += time.monotonic() - t0
            assert self._obs is not None
            return self._obs_seq, self._obs

    def finish(self) -> None:
        with self._cv:
            self._finished = True
            self._pending = None
            self._cv.notify_all()

    def wait_verdict(self, timeout: float) -> dict[str, Any] | None:
        end = time.monotonic() + timeout
        with self._cv:
            while self._verdict is None and not self._abandoned:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cv.wait(left)
            return None if self._verdict is None else dict(self._verdict)

    def stats(self) -> dict[str, Any]:
        with self._cv:
            return {
                "observe_on_demand": self.observe_on_demand,
                "actions_out": self.actions_out,
                "obs_full": self.obs_full_count,
                "obs_state_only": self.obs_state_only_count,
                "observe_requests": self.observe_requests,
                "waits": self.waits,
                "step_wait_s": round(self.step_wait_s, 4),
                "observe_wait_s": round(self.observe_wait_s, 4),
            }


def _make_session(bridge: _KitBridge, info: dict[str, Any]):
    from hexashell.motion.ik import speed_named
    from hexashell.robot.host import RobotHost
    from hexashell.state import parse_obs
    from hexashell.xpl.session import RoboDojoSession

    class _KitRobotHost(RobotHost):
        def pictures_now(self, cams=None):
            if not self.bridge.obs_has_images:
                seq, obs = self.bridge.observe()
                self.snap = parse_obs(obs, seq, previous=self.snap)
            return self.snap.images

    class _KitRoboDojoSession(RoboDojoSession):
        def open(self, settings, rec, attach) -> None:
            self.rec = rec
            seq, obs = self.bridge.latest()
            if obs is None:
                raise RuntimeError("no observation to start from")
            first = parse_obs(obs, seq)
            self._log_state(seq, obs, None)
            scene = self._scene(settings)
            if settings.two_hands:
                self.proxy = "hexashell.robot.both_proxy"
            self.host = _KitRobotHost(
                self.bridge,
                first,
                scene=scene,
                log=rec.event,
                attach=attach,
                on_step=self._log_state,
                speed=speed_named(settings.motion),
                two_hands=settings.two_hands,
            )
            self.first = first
            self.perception = scene is not None

    return _KitRoboDojoSession(bridge, info)


class HexaShellPolicy(Policy):
    """RoboScope Kit interactive Policy serving HexaShell on RoboDojo."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.repo_dir = Path(args.hexashell_dir).expanduser().resolve()
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self._run_dir = self.output_dir
        self._bridge: _KitBridge | None = None
        self._thread: threading.Thread | None = None
        self._episode_id: str | None = None
        self._episode_context: EpisodeContext | None = None
        self._episode_started = 0.0
        self._episode_index = 0

    def load(self, context: SessionContext) -> PolicyCapabilities:
        _import_hexashell(self.repo_dir)
        replica_id = context.metadata.get("replica_id")
        self._run_dir = (
            self.output_dir / f"replica-{int(replica_id):03d}"
            if replica_id is not None
            else self.output_dir
        )
        self._run_dir.mkdir(parents=True, exist_ok=True)
        return PolicyCapabilities(
            supported_benchmarks=("robodojo",),
            supported_suites={"robodojo": ("arx_x5", "arx_x5_randomized")},
            required_features=ROBODOJO_FEATURES,
            supported_action_chunk_sizes=(1,),
            action_representations={"robodojo": "robodojo.x5-joint-v1"},
            interactive_benchmarks=("robodojo",),
            max_workers_per_replica=1,
            policy_name="hexashell",
        )

    def _settings_cfg(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "api": self.args.api,
            "api_base": self.args.api_base,
            "api_key_file": self.args.api_key_file,
            "model": self.args.model,
            "reasoning_effort": self.args.reasoning_effort,
            "max_turns": self.args.max_turns,
            "budget_s": self.args.budget_s,
            "motion": self.args.motion,
            "skills": self.args.skills,
            "ladder": self.args.ladder,
            "two_hands": self.args.two_hands,
            "sam3_url": self.args.sam3_url,
            "script": self.args.script,
            "stream": not self.args.no_stream,
        }
        return cfg

    def _stop_current(self) -> None:
        bridge, self._bridge = self._bridge, None
        thread, self._thread = self._thread, None
        if bridge is not None:
            bridge.abandon()
        if thread is not None and thread.is_alive():
            thread.join(timeout=30.0)

    def reset(self, context: EpisodeContext) -> None:
        self._stop_current()
        self._episode_id = context.episode_id
        self._episode_context = context
        self._episode_started = time.monotonic()
        self._episode_index += 1
        self._bridge = _KitBridge(
            poll_s=self.args.poll_s,
            observe_on_demand=self.args.observe_on_demand,
        )

    def _run_episode(self, bridge: _KitBridge, info: dict[str, Any], ep_dir: Path) -> None:
        from hexashell.runtime.episode import Episode, Settings

        session = _make_session(bridge, info)
        settings = Settings.from_config(self._settings_cfg())
        Episode(session, settings, ep_dir).run()

    def _ensure_started(self, obs_dict: dict[str, Any]) -> None:
        if self._thread is not None or self._bridge is None:
            return
        info = dict(((obs_dict.get("additional_info") or {}).get("hexashell")) or {})
        if self._episode_context is not None:
            info.setdefault("task_name", self._episode_context.task_id)
            if "layout_id" in self._episode_context.metadata:
                info.setdefault("layout", int(self._episode_context.metadata["layout_id"]))
        ep_dir = self._run_dir / f"ep_{self._episode_index:04d}_{info.get('task_name', 'task')}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        bridge = self._bridge
        self._thread = threading.Thread(
            target=self._run_episode,
            args=(bridge, info, ep_dir),
            name=f"hexashell-{self._episode_index}",
            daemon=True,
        )
        self._thread.start()

    def act(self, observation: Observation) -> ActionChunk | EpisodeControl:
        if self._bridge is None:
            raise RuntimeError("HexaShellPolicy.act() called before reset()")
        has_images = not bool(observation.metadata.get("images_omitted"))
        obs_dict = observation_to_hexashell(observation)
        self._bridge.offer_obs(obs_dict, has_images=has_images)
        self._ensure_started(obs_dict)
        return self._bridge.next_command()

    def poll(self, episode_id: str) -> ActionChunk | EpisodeControl:
        if self._bridge is None or episode_id != self._episode_id:
            return EpisodeControl("finish")
        return self._bridge.next_command()

    def episode_outcome(self, episode_id: str, outcome: dict[str, Any]) -> None:
        if self._bridge is None or episode_id != self._episode_id:
            return
        self._bridge.conclude(outcome)
        if self._thread is not None:
            self._thread.join(timeout=30.0)
        stats = self._bridge.stats()
        stats["episode_id"] = episode_id
        stats["episode_wall_s"] = round(time.monotonic() - self._episode_started, 4)
        stats["outcome"] = dict(outcome)
        summary_path = self._run_dir / f"profile_ep_{self._episode_index:04d}.json"
        summary_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    def end_episode(self, episode_id: str) -> None:
        if episode_id == self._episode_id:
            self._stop_current()
            self._episode_id = None

    def unload(self) -> None:
        self._stop_current()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve HexaShell on RoboDojo via RoboScope Kit")
    parser.add_argument("--hexashell-dir", default=str(DEFAULT_HEXASHELL_DIR))
    parser.add_argument("--output-dir", default=str(Path.home() / ".roboscope" / "hexashell-runs"))
    parser.add_argument("--api", choices=("openai", "anthropic"), default="openai")
    parser.add_argument("--api-base", default="https://api.openai.com/v1")
    parser.add_argument("--api-key-file", default="~/.config/hexashell/api-key")
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--budget-s", type=float, default=5400.0)
    parser.add_argument("--motion", default="v2")
    parser.add_argument("--skills", action="store_true")
    parser.add_argument("--ladder", action="store_true")
    parser.add_argument("--two-hands", action="store_true")
    parser.add_argument("--sam3-url", default="")
    parser.add_argument("--script", default="", help="Optional HexaShell deterministic cell script path")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--poll-s", type=float, default=5.0)
    parser.add_argument(
        "--observe-on-demand",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip camera reads during closed-loop motion steps and capture images on demand.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run(HexaShellPolicy(args))


if __name__ == "__main__":
    main()
