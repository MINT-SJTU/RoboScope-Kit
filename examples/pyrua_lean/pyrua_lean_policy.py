# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Serve PyRUA-Lean (https://github.com/DAGroup-PKU/PyRUA-Lean) on RoboDojo via RoboScope Kit.

Uses Kit's general interactive Policy protocol without modifying PyRUA-Lean internals:
- ``ActionChunk(..., observe_images=False)`` during closed-loop motion steps (``move_pose`` /
  ``grip`` / ``home``), skipping unused camera readbacks (and intermediate RTX renders in ``fast`` mode)
  while preserving every-step proprioceptive feedback.
- ``EpisodeControl("observe")`` on demand whenever PyRUA-Lean reads camera frames (``get_obs`` /
  ``locate`` / ``segment`` / step recording), capturing converged RGB frames at zero extra env steps.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import threading
import time
from collections.abc import Sequence
from copy import deepcopy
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

EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

CAMERAS = {
    "cam_head": "images.head",
    "cam_left_wrist": "images.left_wrist",
    "cam_right_wrist": "images.right_wrist",
}
ACTION_KEYS = (
    "left_arm_joint_state",
    "left_ee_joint_state",
    "right_arm_joint_state",
    "right_ee_joint_state",
)
OUTCOME_JOIN_TIMEOUT_S = 720.0
SUPPORTED_RUNTIMES = ("agy", "codex", "claude", "openai")


def native_observation(observation: Observation) -> dict[str, Any]:
    """Reconstruct RoboDojo's native observation dict for PyRUA-Lean."""
    extras = observation.metadata.get("robodojo_native")
    status = dict(observation.metadata.get("robodojo_status") or {})
    if isinstance(extras, dict) and isinstance(extras.get("state"), dict):
        raw = deepcopy(extras.get("other") or {})
        raw["state"] = deepcopy(extras["state"])
        raw["vision"] = deepcopy(extras.get("vision") or {})
    else:
        joints = np.asarray(observation.features["state.joints"], dtype=np.float32).reshape(14)
        ee_pose = np.asarray(observation.features["state.ee_pose"], dtype=np.float32).reshape(14)
        raw = {
            "state": {
                "left_arm_joint_state": joints[:6].copy(),
                "left_ee_joint_state": joints[6:7].copy(),
                "right_arm_joint_state": joints[7:13].copy(),
                "right_ee_joint_state": joints[13:14].copy(),
                "left_ee_pose": ee_pose[:7].copy(),
                "right_ee_pose": ee_pose[7:14].copy(),
            },
            "vision": {},
        }

    if not observation.metadata.get("images_omitted"):
        for native_cam, feature in CAMERAS.items():
            if feature in observation.features:
                cam_entry = dict(raw["vision"].get(native_cam) or {})
                cam_entry["color"] = observation.features[feature]
                raw["vision"][native_cam] = cam_entry
    else:
        raw["vision"] = {}

    additional = dict(raw.get("additional_info") or {})
    if status:
        additional["pyrualean"] = status
    raw["additional_info"] = additional
    raw["instruction"] = observation.features["language.instruction"]
    return raw


def _pack_action_row(action: dict[str, Any]) -> np.ndarray:
    if set(action) != set(ACTION_KEYS):
        raise ValueError("PyRUA-Lean returned unexpected joint action fields")
    pieces = [np.asarray(action[key], dtype=np.float32).reshape(-1) for key in ACTION_KEYS]
    if tuple(len(piece) for piece in pieces) != (6, 1, 6, 1):
        raise ValueError("PyRUA-Lean returned unexpected joint action dimensions")
    row = np.concatenate(pieces)
    if not np.isfinite(row).all():
        raise ValueError("PyRUA-Lean returned a non-finite joint action")
    return row


def action_or_control(
    actions: list[dict[str, Any]],
    *,
    observe_images: bool = True,
) -> ActionChunk | EpisodeControl:
    if not actions:
        return EpisodeControl("finish")
    if len(actions) == 1 and actions[0] == {"pyrualean": "wait"}:
        return EpisodeControl("wait")
    if len(actions) == 1 and actions[0] == {"pyrualean": "observe"}:
        return EpisodeControl("observe")
    if len(actions) == 1:
        return ActionChunk(_pack_action_row(actions[0]), observe_images=observe_images)
    rows = np.stack([_pack_action_row(action) for action in actions], axis=0)
    return ActionChunk(rows, observe_images=observe_images)


def _make_kit_bridge(poll_s: float, *, observe_on_demand: bool):
    from pyrualean.hosts.xpolicylab_bridge import Bridge, BridgeEnv, EpisodeOver

    class KitBridge(Bridge):
        """Bridge supporting Kit's ``observe_images=False`` steps and ``EpisodeControl('observe')``."""

        def __init__(self) -> None:
            super().__init__(poll_s=poll_s)
            self.observe_on_demand = bool(observe_on_demand)
            self._obs_has_images = False
            self._obs_seq_kit = 0
            self._pending_cmd: ActionChunk | EpisodeControl | None = None
            self.stats: dict[str, Any] = {
                "observe_on_demand": self.observe_on_demand,
                "actions_out": 0,
                "obs_full": 0,
                "obs_state_only": 0,
                "observe_requests": 0,
                "waits": 0,
                "step_wait_s": 0.0,
                "observe_wait_s": 0.0,
            }

        def update_obs(self, obs: dict[str, Any], *, has_images: bool = True) -> None:
            super().update_obs(obs)
            with self._cv:
                self._obs_seq_kit += 1
                self._obs_has_images = has_images
                if has_images:
                    self.stats["obs_full"] += 1
                else:
                    self.stats["obs_state_only"] += 1
                self._cv.notify_all()

        def next_command(self) -> ActionChunk | EpisodeControl:
            with self._cv:
                self._cv.wait_for(
                    lambda: self._pending_cmd is not None
                    or self._action is not None
                    or self._finished,
                    self.poll_s,
                )
                if self._pending_cmd is not None:
                    cmd, self._pending_cmd = self._pending_cmd, None
                    self._cv.notify_all()
                    return cmd
                if self._action is not None:
                    action, self._action = self._action, None
                    self.stats["actions_out"] += 1
                    self._cv.notify_all()
                    return ActionChunk(
                        _pack_action_row(action),
                        observe_images=not self.observe_on_demand,
                    )
                if self._finished:
                    return EpisodeControl("finish")
                self.stats["waits"] += 1
                return EpisodeControl("wait")

        def step(self, action: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
            t0 = time.perf_counter()
            try:
                return super().step(action, timeout_s=timeout_s)
            finally:
                self.stats["step_wait_s"] += time.perf_counter() - t0

        def observe(self, timeout_s: float = 600.0) -> dict[str, Any]:
            t0 = time.perf_counter()
            with self._cv:
                if self._obs is not None and self._obs_has_images:
                    return self._obs
                if self._over is not None:
                    raise EpisodeOver(self._over)
                if self._finished:
                    raise EpisodeOver({"reason": "finished"})
                seq = self._obs_seq_kit
                self._pending_cmd = EpisodeControl("observe")
                self.stats["observe_requests"] += 1
                self._cv.notify_all()
                deadline = time.monotonic() + timeout_s
                while self._obs_seq_kit == seq and self._over is None and not self._finished:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("timed out waiting for visual observation")
                    self._cv.wait(min(left, 1.0))
                self.stats["observe_wait_s"] += time.perf_counter() - t0
                if self._obs_seq_kit != seq and self._obs is not None:
                    return self._obs
                raise EpisodeOver(self._over or {"reason": "finished"})

    return KitBridge(), BridgeEnv


def _make_sam3_client(args: argparse.Namespace) -> Any:
    if args.sam3_endpoint:
        from pyrualean.hosts.sam3_http import Sam3Http

        return Sam3Http(args.sam3_endpoint)
    if args.sam3_checkpoint:
        from pyrualean.hosts.sam3_local import LocalSam3

        return LocalSam3(checkpoint=args.sam3_checkpoint)
    return None


class _KitHost:
    """Minimal PyRUA-Lean host bound to one Kit episode's ``Bridge``."""

    def __init__(
        self,
        bridge: Any,
        env_cls: type[Any],
        sam3_client: Any,
        *,
        colour_only: bool = True,
    ) -> None:
        self._bridge = bridge
        self._env_cls = env_cls
        self._sam3_client = sam3_client
        self._colour_only = colour_only

    def boot(self, cell: Any, out_dir: Path, **_options: Any) -> tuple[Any, list[Any]]:
        from pyrualean.hosts.robodojo_native import NativeToolkit

        del cell
        self._bridge.first_obs(timeout_s=600.0)
        env = self._env_cls(self._bridge)
        toolkit = NativeToolkit(
            env,
            self._sam3_client,
            out_dir,
            verdict=lambda: bool((self._bridge.over or {}).get("success")),
            colour_only=self._colour_only,
        )
        if getattr(self._bridge, "observe_on_demand", False):
            orig_record = toolkit.state.record

            def _record_with_visual_refresh(obs: dict[str, Any], status: dict[str, Any]) -> int:
                if not obs.get("vision") and self._bridge.over is None:
                    with contextlib.suppress(Exception):
                        obs = self._bridge.observe()
                        toolkit._primitives._last_obs = obs
                return orig_record(obs, status)

            toolkit.state.record = _record_with_visual_refresh
        return toolkit, []

    def dump_card(self, toolkit: Any, cell: Any, out_dir: Path) -> Any:
        from pyrualean.hosts import xpolicylab_robodojo_rgb

        return xpolicylab_robodojo_rgb.dump_card(toolkit, cell, out_dir)

    def make_backend(self, toolkit: Any) -> Any:
        from pyrualean.hosts.robodojo_native import NativeBackend

        return NativeBackend(toolkit)


def _run_scripted_episode(
    host: _KitHost,
    cell: Any,
    out_dir: Path,
    script_path: Path,
) -> dict[str, Any]:
    """Run a deterministic Python script against PyRUA-Lean's real NativeToolkit (0 LLM variance)."""
    from pyrualean._backend import Ledger
    from pyrualean.robots import get_adapter

    started = time.perf_counter()
    toolkit, _ = host.boot(cell, out_dir)
    backend = host.make_backend(toolkit)
    ledger = Ledger()
    adapter = get_adapter("robodojo_xpl_rgb")
    robo = adapter.robot_cls(backend, ledger=ledger, primitives="full")
    ns: dict[str, Any] = {"robo": robo, "toolkit": toolkit, "backend": backend, "out_dir": out_dir}
    exec(compile(script_path.read_text(encoding="utf-8"), str(script_path), "exec"), ns)
    backend.conclude()
    return {
        "status": "completed",
        "policy_wall_s": round(time.perf_counter() - started, 4),
        "env_steps_total": backend.env_steps(),
        "environment_success": bool(backend.solved()),
    }


def _run_replay_episode(
    host: _KitHost,
    cell: Any,
    out_dir: Path,
    workload_path: Path,
    *,
    replay_think_delay: bool = True,
    budget_s: float = 600.0,
) -> dict[str, Any]:
    """Replay recorded real-VLM PyRUA-Lean cells (and real LLM think delays) at zero LLM quota."""
    from pyrualean._backend import Ledger
    from pyrualean.arms import ArmToolkit
    from pyrualean.hosts.common import stop_all
    from pyrualean.robots import get_adapter

    workload = json.loads(workload_path.read_text(encoding="utf-8"))
    episodes = workload.get("episodes") or {}
    key = f"{cell.task}_l{cell.seed}"
    ep_data = episodes.get(key)
    if not isinstance(ep_data, dict):
        base_task = cell.task.removesuffix("_random")
        same_task = [
            v for k, v in sorted(episodes.items())
            if isinstance(v, dict) and v.get("task") in (cell.task, base_task)
        ]
        if not same_task:
            raise KeyError(f"Episode {key!r} (or task {cell.task!r}) not found in workload {workload_path}")
        ep_data = same_task[int(cell.seed) % len(same_task)]

    workspace = out_dir / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    ledger = Ledger()
    toolkit = None
    daemons: list[Any] = []
    arm_toolkit: ArmToolkit | None = None
    think_slept_s = 0.0
    cells_run = 0
    try:
        toolkit, daemons = host.boot(cell, out_dir)
        backend = host.make_backend(toolkit)
        host.dump_card(toolkit, cell, out_dir)
        adapter = get_adapter("robodojo_xpl_rgb")
        robo = adapter.robot_cls(backend, ledger=ledger, primitives="no-vla")
        arm_toolkit = ArmToolkit(
            robo,
            arm="cells",
            workspace=workspace,
            program_timeout_s=budget_s,
            images="on-demand",
            feedback="pure",
        )
        for rec_cell in ep_data.get("cells") or []:
            if backend.episode_over():
                break
            elapsed = time.perf_counter() - started
            if budget_s > 0 and elapsed >= budget_s:
                break
            if replay_think_delay:
                delay = float(rec_cell.get("think_s") or 0.0)
                if budget_s > 0:
                    delay = min(delay, max(0.0, budget_s - elapsed))
                if delay > 0:
                    time.sleep(delay)
                    think_slept_s += delay
            if backend.episode_over():
                break
            tool = rec_cell.get("tool")
            if tool == "python":
                arm_toolkit.execute_tool("python", {"code": str(rec_cell.get("code") or "")})
                cells_run += 1
            elif tool == "finish":
                arm_toolkit.execute_tool("finish", dict(rec_cell.get("arguments") or {}))
                break
        backend.conclude()
        return {
            "status": "completed",
            "mode": "replay",
            "task": cell.task,
            "seed": cell.seed,
            "source_model": ep_data.get("model"),
            "source_conversation_id": ep_data.get("conversation_id"),
            "cells_run": cells_run,
            "think_slept_s": round(think_slept_s, 3),
            "policy_wall_s": round(time.perf_counter() - started, 4),
            "calls": len(ledger),
            "stateful_calls": ledger.stateful_calls(),
            "env_steps_total": backend.env_steps(),
            "environment_success": bool(backend.solved()),
            "tool_turns": len(arm_toolkit.turns),
        }
    finally:
        if arm_toolkit is not None:
            (out_dir / "tool_turns.json").write_text(
                json.dumps(arm_toolkit.turns, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        ledger.write_jsonl(out_dir / "calls.jsonl")
        stop_all(toolkit, daemons)


class PyRUALeanPolicy(Policy):
    """RoboScope Kit interactive Policy serving PyRUA-Lean on RoboDojo."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self._run_dir = self.output_dir
        self._sam3_client: Any = None
        self._bridge: Any = None
        self._env_cls: type[Any] | None = None
        self._thread: threading.Thread | None = None
        self._episode_id: str | None = None
        self._episode_context: EpisodeContext | None = None
        self._episode_started = 0.0
        self._episode_index = 0

    def load(self, context: SessionContext) -> PolicyCapabilities:
        replica_id = context.metadata.get("replica_id")
        self._run_dir = (
            self.output_dir / f"replica-{int(replica_id):03d}"
            if replica_id is not None
            else self.output_dir
        )
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._sam3_client = _make_sam3_client(self.args)
        return PolicyCapabilities(
            supported_benchmarks=("robodojo",),
            supported_suites={"robodojo": ("arx_x5", "arx_x5_randomized")},
            required_features=(
                "images.head",
                "images.left_wrist",
                "images.right_wrist",
                "state.joints",
                "state.ee_pose",
                "language.instruction",
            ),
            supported_action_chunk_sizes=(1,),
            action_representations={"robodojo": "robodojo.x5-joint-v1"},
            interactive_benchmarks=("robodojo",),
            max_workers_per_replica=1,
            policy_name="pyrua-lean",
        )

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
        self._bridge, self._env_cls = _make_kit_bridge(
            self.args.poll_s,
            observe_on_demand=self.args.observe_on_demand,
        )

    def _run_episode(self, bridge: Any, env_cls: type[Any], task: str, layout: int, ep_dir: Path) -> None:
        try:
            from pyrualean.hosts.rpent_robodojo import Cell

            host = _KitHost(bridge, env_cls, self._sam3_client, colour_only=True)
            cell = Cell(suite="arx_x5", task=task, seed=layout, cuda_device=0)
            if self.args.replay_workload:
                res = _run_replay_episode(
                    host,
                    cell,
                    ep_dir,
                    Path(self.args.replay_workload),
                    replay_think_delay=self.args.replay_think_delay,
                    budget_s=self.args.budget_s,
                )
                (ep_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            elif self.args.script:
                res = _run_scripted_episode(host, cell, ep_dir, Path(self.args.script))
                (ep_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            elif self.args.runtime == "agy":
                from agy_runtime import play_episode_agy

                play_episode_agy(
                    cell,
                    ep_dir,
                    host=host,
                    model=self.args.model,
                    reasoning_effort=self.args.reasoning_effort,
                    budget_s=self.args.budget_s,
                    max_turns=self.args.max_turns,
                    agy_bin=self.args.agy_bin,
                    primitives="no-vla",
                    direct_mcp_hint=True,
                    early_stop_on_solved=True,
                    record_workload=Path(self.args.record_workload) if self.args.record_workload else None,
                )
            else:
                from agy_runtime import save_recorded_workload_episode
                from pyrualean.arms import ArmToolkit
                from pyrualean.play import play_episode

                recorded_cells: list[dict[str, Any]] = []
                last_tool_end = [time.perf_counter()]
                orig_execute = ArmToolkit.execute_tool
                if self.args.record_workload:

                    def _recording_execute(self_tk: Any, name: str, input_dict: dict[str, Any]) -> Any:
                        now = time.perf_counter()
                        think_s = round(max(0.0, now - last_tool_end[0]), 2)
                        if name == "python":
                            recorded_cells.append(
                                {"tool": "python", "think_s": think_s, "code": str(input_dict.get("code") or "")}
                            )
                        elif name == "finish":
                            recorded_cells.append(
                                {"tool": "finish", "think_s": think_s, "arguments": dict(input_dict or {})}
                            )
                        try:
                            return orig_execute(self_tk, name, input_dict)
                        finally:
                            last_tool_end[0] = time.perf_counter()

                    ArmToolkit.execute_tool = _recording_execute  # type: ignore[method-assign]
                res: Any = None
                try:
                    res = play_episode(
                        cell,
                        ep_dir,
                        arm="cells",
                        robot="robodojo_xpl_rgb",
                        primitives="no-vla",
                        runtime=self.args.runtime,
                        model=self.args.model,
                        reasoning_effort=self.args.reasoning_effort,
                        budget_s=self.args.budget_s,
                        max_turns=self.args.max_turns,
                    )
                finally:
                    ArmToolkit.execute_tool = orig_execute  # type: ignore[method-assign]
                    if self.args.record_workload and recorded_cells:
                        save_recorded_workload_episode(
                            Path(self.args.record_workload),
                            task=cell.task,
                            seed=int(cell.seed),
                            model=self.args.model,
                            runtime=self.args.runtime,
                            cells=recorded_cells,
                            solved=bool((res if isinstance(res, dict) else {}).get("environment_success")),
                            env_steps=(res if isinstance(res, dict) else {}).get("env_steps_total"),
                            policy_wall_s=(res if isinstance(res, dict) else {}).get("policy_wall_s"),
                        )
        finally:
            bridge.finish()

    def _ensure_started(self, obs_dict: dict[str, Any]) -> None:
        if self._thread is not None or self._bridge is None or self._env_cls is None:
            return
        status = ((obs_dict.get("additional_info") or {}).get("pyrualean")) or {}
        fallback_task = self._episode_context.task_id if self._episode_context else "task"
        task = str(status.get("task_name") or fallback_task)
        layout = int(
            status.get(
                "layout",
                self._episode_context.metadata.get("layout_id", 0) if self._episode_context else 0,
            )
        )
        ep_dir = self._run_dir / f"ep_{self._episode_index:04d}_{task}_{layout}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        bridge, env_cls = self._bridge, self._env_cls
        self._thread = threading.Thread(
            target=self._run_episode,
            args=(bridge, env_cls, task, layout, ep_dir),
            name=f"pyrua-lean-{self._episode_index}",
            daemon=True,
        )
        self._thread.start()

    def act(self, observation: Observation) -> ActionChunk | EpisodeControl:
        if self._bridge is None:
            raise RuntimeError("PyRUALeanPolicy.act() called before reset()")
        has_images = not bool(observation.metadata.get("images_omitted"))
        obs_dict = native_observation(observation)
        self._bridge.update_obs(obs_dict, has_images=has_images)
        self._ensure_started(obs_dict)
        return self._bridge.next_command()

    def poll(self, episode_id: str) -> ActionChunk | EpisodeControl:
        if self._bridge is None or episode_id != self._episode_id:
            return EpisodeControl("finish")
        return self._bridge.next_command()

    def episode_outcome(self, episode_id: str, outcome: dict[str, Any]) -> None:
        if self._bridge is None or episode_id != self._episode_id:
            return
        self._bridge.episode_end(dict(outcome))
        if self._thread is not None:
            self._thread.join(timeout=OUTCOME_JOIN_TIMEOUT_S)
        stats = dict(self._bridge.stats)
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
    parser = argparse.ArgumentParser(description="Serve PyRUA-Lean on RoboDojo via RoboScope Kit")
    parser.add_argument("--output-dir", default=str(Path.home() / ".roboscope" / "pyrua-lean-runs"))
    parser.add_argument("--runtime", choices=SUPPORTED_RUNTIMES, default="agy")
    parser.add_argument("--model", default="gemini-4-neon-medium")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--agy-bin", default="agy")
    parser.add_argument("--budget-s", type=float, default=600.0)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--sam3-endpoint", default="", help="Optional shared upstream sam3_http URL")
    parser.add_argument("--sam3-checkpoint", default="", help="Optional local sam3.pt path")
    parser.add_argument("--script", default="", help="Optional deterministic Python trace script")
    parser.add_argument(
        "--record-workload",
        default="",
        help="Optional output JSON path to record live tool cells and per-turn LLM think_s for zero-quota replay.",
    )
    parser.add_argument(
        "--replay-workload",
        default="",
        help="Optional recorded PyRUA-Lean workload JSON to replay with zero LLM API calls.",
    )
    parser.add_argument(
        "--replay-think-delay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sleep each recorded cell's real LLM think_s during --replay-workload.",
    )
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
    run(PyRUALeanPolicy(args))


if __name__ == "__main__":
    main()
