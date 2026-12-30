# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Serve PEAR and TurboRUA checkpoints on LIBERO / LIBERO-Plus / LIBERO-Pro via RoboScope Kit.

Both PEAR (https://github.com/mit-han-lab/pear, e.g. ``Qwen3.8-27B-PEAR-Fast``) and TurboRUA
(https://github.com/Littleor/TurboRUA, e.g. ``Qwen3.5-4B-TurboRUA-RL``) share the same tool-free
LIBERO observation/action protocol:
- 512x512 upright ``agentview`` + ``wrist`` RGB frames and base-frame proprioception
  (``arm`` x/y/z/roll/pitch/yaw + ``gripper`` width).
- Fenced ````json```` action blocks executed as closed-loop 20 Hz ``libero.delta-eef-v1`` motions.
- Kit's interactive LIBERO protocol skips intermediate 512x512 camera renders during closed-loop
  motion steps (``ActionChunk(..., observe_images=False)``) and captures fresh frames once per
  turn on demand (``EpisodeControl("observe")``).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from roboscope_kit import (
    ANY_SIZE,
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

from motion_controller import (  # noqa: E402
    SCHEMA,
    LiberoMotionController,
    format_state,
)

LIBERO_BENCHMARKS = ("libero", "libero_plus", "libero_pro")
LIBERO_FEATURES = (
    "images.primary",
    "images.wrist",
    "state.proprioception",
    "language.instruction",
)
MIRRORED_SIDE_BY_SIDE = {"left": "right", "right": "left"}
JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)

SYSTEM_PROMPT_TEMPLATE = (
    "You are controlling a robot. Each turn you see the robot's current state and its camera images, "
    "and you respond with the next action.\n\n"
    "## OBSERVATION\n\n"
    "The robot is made of named parts, and each part has named quantities you can set. Every turn begins "
    "with the current value of every such quantity, grouped by part, followed by the camera images:\n\n"
    '{"<part>": {"<quantity>": <value>, ...}, ...}\n\n'
    "Lengths are in centimeters and angles in radians; any other quantity is a plain number. Nothing "
    "beyond these names is given about what each quantity corresponds to.\n\n"
    "## ACTION\n\n"
    "The action changes the listed quantities by these amounts:\n\n"
    '{"<part>": {"<quantity>": <change>, ...}, ...}\n\n'
    "Write the change of every quantity; 0 leaves a quantity as it is.\n\n"
    "## EXECUTION\n\n"
    "The action ends once every target is reached and the robot is at rest. If something keeps a target "
    "from being reached, the robot stops there and the action ends. Either way, you then receive the "
    "next observation.\n\n"
    "## RESPONSE FORMAT\n\n"
    "End your response with exactly one fenced json block containing the action, and nothing after it:\n\n"
    "```json\n"
    "<action>\n"
    "```\n\n"
    "{environment}## TASK\n\n"
    "{instruction}"
)

LIBERO_ENVIRONMENT_PROMPT = (
    "- agentview: a fixed camera; the robot's base is at the top of its image, +x points toward the "
    "bottom of the image and +y toward its left.\n"
    "- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, +x points "
    "toward the top of its image and +y toward its right.\n"
    "- the episode ends by itself as soon as the task is done: while observations keep coming, the "
    "task is not done yet."
)

TURN_REMINDER = (
    "The current camera frames follow. End your response with one json block containing the next action."
)


class _EpisodeOver(Exception):
    """Raised on the episode thread when Kit ends or abandons the episode."""


def build_system_prompt(instruction: str, *, mirror_left_right: bool = True) -> str:
    text = str(instruction).strip()
    if mirror_left_right:
        text = re.sub(
            r"\b(left|right)\b",
            lambda match: MIRRORED_SIDE_BY_SIDE[match.group(1)],
            text,
        )
    env_section = f"## ENVIRONMENT\n\n{LIBERO_ENVIRONMENT_PROMPT}\n\n"
    return SYSTEM_PROMPT_TEMPLATE.replace("{environment}", env_section).replace("{instruction}", text)


def parse_action_json(text: str) -> dict[str, Any]:
    """Extract and validate the final fenced ``json`` action block after any ``</think>`` marker."""
    answer = text.rpartition("</think>")[2] if "</think>" in text else text
    blocks = JSON_BLOCK_RE.findall(answer)
    if not blocks:
        raise ValueError("no ```json block found in model output")
    action = json.loads(blocks[-1])
    if not isinstance(action, dict) or set(action) != set(SCHEMA):
        raise ValueError(f"action must map exactly {', '.join(SCHEMA)}")
    for part, quantities in action.items():
        if not isinstance(quantities, dict) or set(quantities) != set(SCHEMA[part]):
            raise ValueError(f"{part!r} must provide exactly {', '.join(SCHEMA[part])}")
        for name, value in quantities.items():
            if type(value) not in (int, float) or not math.isfinite(float(value)):
                raise ValueError(f"{part}.{name} must be a finite number")
    return action


def encode_image_data_uri(image: np.ndarray, *, image_format: str = "png", jpeg_quality: int = 90) -> str:
    buf = io.BytesIO()
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
    if image_format == "jpeg":
        pil.save(buf, format="JPEG", quality=jpeg_quality)
        mime = "image/jpeg"
    else:
        pil.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_user_message(
    state: dict[str, dict[str, float]],
    primary: np.ndarray,
    wrist: np.ndarray,
    *,
    image_format: str = "png",
    jpeg_quality: int = 90,
) -> dict[str, Any]:
    text = json.dumps(state) + "\n\n" + TURN_REMINDER
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "text", "text": "[agentview]"},
            {
                "type": "image_url",
                "image_url": {
                    "url": encode_image_data_uri(
                        primary, image_format=image_format, jpeg_quality=jpeg_quality
                    )
                },
            },
            {"type": "text", "text": "[wrist]"},
            {
                "type": "image_url",
                "image_url": {
                    "url": encode_image_data_uri(
                        wrist, image_format=image_format, jpeg_quality=jpeg_quality
                    )
                },
            },
        ],
    }


@dataclass
class _CompletedTurn:
    state: dict[str, dict[str, float]]
    user_message: dict[str, Any]
    assistant_message: dict[str, Any]
    action: dict[str, Any]
    is_milestone: bool = False


def _detect_milestone(
    prev_state: dict[str, dict[str, float]] | None,
    cur_state: dict[str, dict[str, float]],
) -> bool:
    """Detect TurboRUA proprioceptive milestone transitions (grasp, slip, release, yaw turn)."""
    if prev_state is None:
        return False
    prev_w = float(prev_state["gripper"]["width"])
    cur_w = float(cur_state["gripper"]["width"])
    # Grasp closure or release transitions (disjoint width bands).
    if prev_w >= 6.5 and 0.6 <= cur_w < 6.5:
        return True
    if 0.6 <= prev_w < 6.5 and cur_w >= 6.5:
        return True
    # Slip / empty close.
    if prev_w >= 0.6 and cur_w <= 0.4:
        return True
    # Large yaw rotation (> 0.5 rad).
    prev_yaw = float(prev_state["arm"]["yaw"])
    cur_yaw = float(cur_state["arm"]["yaw"])
    dyaw = abs((cur_yaw - prev_yaw + math.pi) % (2.0 * math.pi) - math.pi)
    return dyaw >= 0.5


def assemble_messages(
    system_prompt: str,
    turns: list[_CompletedTurn],
    current_user_message: dict[str, Any],
    *,
    trigger_turns: int,
    keep_first: int,
    keep_recent: int,
    compact_evicted: bool,
    max_milestones: int,
) -> list[dict[str, Any]]:
    """Build OpenAI chat messages with optional TurboRUA test-time context compaction."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    n = len(turns)
    if trigger_turns <= 0 or n < trigger_turns:
        for turn in turns:
            messages.append(turn.user_message)
            messages.append(turn.assistant_message)
        messages.append(current_user_message)
        return messages

    full_indices: set[int] = set()
    for i in range(min(keep_first, n)):
        full_indices.add(i)
    for i in range(max(0, n - keep_recent), n):
        full_indices.add(i)
    if max_milestones > 0:
        milestones = [i for i, t in enumerate(turns) if t.is_milestone and i not in full_indices]
        for i in milestones[-max_milestones:]:
            full_indices.add(i)

    for i, turn in enumerate(turns):
        if i in full_indices:
            messages.append(turn.user_message)
            messages.append(turn.assistant_message)
        elif compact_evicted:
            messages.append({"role": "user", "content": json.dumps(turn.state)})
            messages.append(
                {
                    "role": "assistant",
                    "content": "```json\n" + json.dumps(turn.action) + "\n```",
                }
            )
    messages.append(current_user_message)
    return messages


def call_openai_chat(
    *,
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    enable_thinking: bool,
    preserve_thinking: bool,
    reasoning_effort: str,
    seed: int | None,
    timeout_s: float,
) -> tuple[str, str, dict[str, int]]:
    """Call an OpenAI-compatible ``/chat/completions`` endpoint (vLLM) via stdlib ``urllib``."""
    url = api_base.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    chat_template_kwargs: dict[str, Any] = {"enable_thinking": enable_thinking}
    if enable_thinking and preserve_thinking:
        chat_template_kwargs["preserve_thinking"] = True
    if reasoning_effort:
        chat_template_kwargs["reasoning_effort"] = reasoning_effort
    payload["chat_template_kwargs"] = chat_template_kwargs

    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"vLLM HTTP {exc.code}: {detail}") from exc

    choice = data["choices"][0]
    message = choice["message"]
    content = str(message.get("content") or "")
    reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
    usage_raw = data.get("usage") or {}
    usage = {
        "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
        "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
    }
    return content, reasoning, usage


class _KitBridge:
    """Thread-safe hand-over between Kit's PolicyServer and the per-episode PEAR/TurboRUA thread."""

    def __init__(self, poll_s: float = 5.0, *, observe_on_demand: bool = True) -> None:
        self.poll_s = max(0.05, float(poll_s))
        self.observe_on_demand = bool(observe_on_demand)
        self._cv = threading.Condition()
        self._obs: Observation | None = None
        self._obs_seq = 0
        self._obs_has_images = False
        self._pending: ActionChunk | EpisodeControl | None = None
        self._finished = False
        self._error: BaseException | None = None
        self._verdict: dict[str, Any] | None = None
        self._abandoned = False
        self.obs_full = 0
        self.obs_state_only = 0
        self.actions_out = 0
        self.observe_requests = 0
        self.waits = 0
        self.sim_wait_s = 0.0

    def offer_obs(self, observation: Observation) -> int:
        has_images = not bool(observation.metadata.get("images_omitted"))
        with self._cv:
            self._obs = observation
            self._obs_seq += 1
            self._obs_has_images = has_images
            if has_images:
                self.obs_full += 1
            else:
                self.obs_state_only += 1
            self._cv.notify_all()
            return self._obs_seq

    def next_command(self) -> ActionChunk | EpisodeControl:
        deadline = time.monotonic() + self.poll_s
        with self._cv:
            while True:
                if self._error is not None:
                    raise self._error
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

    def fail(self, exc: BaseException) -> None:
        with self._cv:
            if self._error is None:
                self._error = exc
            self._pending = None
            self._cv.notify_all()

    def conclude(self, verdict: dict[str, Any]) -> None:
        with self._cv:
            self._verdict = dict(verdict or {})
            self._cv.notify_all()

    def abandon(self) -> None:
        with self._cv:
            self._abandoned = True
            self._cv.notify_all()

    def _raise_if_over(self) -> None:
        if self._verdict is not None or self._abandoned:
            raise _EpisodeOver()

    def latest(self) -> Observation:
        with self._cv:
            self._raise_if_over()
            assert self._obs is not None
            return self._obs

    def step_native(self, action_7d: np.ndarray) -> Observation:
        t0 = time.monotonic()
        cmd = ActionChunk(
            actions=np.asarray(action_7d, dtype=np.float32).reshape(7),
            observe_images=not self.observe_on_demand,
        )
        with self._cv:
            self._raise_if_over()
            seq = self._obs_seq
            self._pending = cmd
            self.actions_out += 1
            self._cv.notify_all()
            while self._obs_seq == seq:
                self._raise_if_over()
                self._cv.wait(1.0)
            self.sim_wait_s += time.monotonic() - t0
            assert self._obs is not None
            return self._obs

    def observe(self) -> Observation:
        t0 = time.monotonic()
        with self._cv:
            self._raise_if_over()
            if self._obs is not None and self._obs_has_images:
                return self._obs
            seq = self._obs_seq
            self._pending = EpisodeControl("observe")
            self.observe_requests += 1
            self._cv.notify_all()
            while self._obs_seq == seq:
                self._raise_if_over()
                self._cv.wait(1.0)
            self.sim_wait_s += time.monotonic() - t0
            assert self._obs is not None
            return self._obs

    def finish(self) -> None:
        with self._cv:
            self._finished = True
            self._pending = None
            self._cv.notify_all()

    def stats(self) -> dict[str, Any]:
        with self._cv:
            return {
                "observe_on_demand": self.observe_on_demand,
                "actions_out": self.actions_out,
                "obs_full": self.obs_full,
                "obs_state_only": self.obs_state_only,
                "observe_requests": self.observe_requests,
                "waits": self.waits,
                "sim_wait_s": round(self.sim_wait_s, 4),
            }


class PearPolicy(Policy):
    """Interactive RoboScope Kit Policy serving PEAR and TurboRUA on LIBERO suites."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self._run_dir = self.output_dir
        self._bridge: _KitBridge | None = None
        self._thread: threading.Thread | None = None
        self._episode_id: str | None = None
        self._episode_context: EpisodeContext | None = None
        self._episode_started = 0.0
        self._episode_index = 0
        self._episode_stats: dict[str, Any] = {}
        self._script_actions: list[dict[str, Any]] | None = None
        if args.script:
            raw = json.loads(Path(args.script).expanduser().read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("--script must point to a JSON list of PEAR/TurboRUA action dicts")
            self._script_actions = raw

    def _resolve_api_key(self) -> str:
        if self.args.api_key:
            return str(self.args.api_key)
        if self.args.api_key_file:
            path = Path(self.args.api_key_file).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"API key file not found: {path}")
            return path.read_text(encoding="utf-8").strip()
        return "local"

    def load(self, context: SessionContext) -> PolicyCapabilities:
        replica_id = context.metadata.get("replica_id")
        self._run_dir = (
            self.output_dir / f"replica-{int(replica_id):03d}"
            if replica_id is not None
            else self.output_dir
        )
        self._run_dir.mkdir(parents=True, exist_ok=True)
        size = int(self.args.image_size)
        return PolicyCapabilities(
            supported_benchmarks=LIBERO_BENCHMARKS,
            required_features=LIBERO_FEATURES,
            supported_action_chunk_sizes=(1,),
            action_representations={name: "libero.delta-eef-v1" for name in LIBERO_BENCHMARKS},
            interactive_benchmarks=LIBERO_BENCHMARKS,
            max_workers_per_replica=1,
            image_sizes={
                "images.primary": ((size, size), ANY_SIZE),
                "images.wrist": ((size, size), ANY_SIZE),
            },
            policy_name=self.args.policy_name,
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
        self._episode_stats = {
            "turns": 0,
            "llm_wait_s": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "invalid_turns": 0,
            "motion_outcomes": [],
            "end_reason": "running",
        }
        self._bridge = _KitBridge(
            poll_s=self.args.poll_s,
            observe_on_demand=self.args.observe_on_demand,
        )

    def _run_episode(
        self,
        bridge: _KitBridge,
        episode_id: str,
        episode_index: int,
        episode_stats: dict[str, Any],
    ) -> None:
        api_key = self._resolve_api_key()
        turns: list[_CompletedTurn] = []
        prev_state: dict[str, dict[str, float]] | None = None
        try:
            obs = bridge.latest()
            if obs.metadata.get("images_omitted"):
                obs = bridge.observe()
            instruction = str(obs.features["language.instruction"])
            system_prompt = build_system_prompt(
                instruction,
                mirror_left_right=self.args.mirror_left_right,
            )
            for turn_idx in range(self.args.max_turns):
                proprio = np.asarray(obs.features["state.proprioception"], dtype=np.float64)
                kinematics = obs.metadata.get("libero_kinematics")
                state = format_state(proprio, kinematics)
                primary = np.asarray(obs.features["images.primary"], dtype=np.uint8)
                wrist = np.asarray(obs.features["images.wrist"], dtype=np.uint8)
                user_msg = build_user_message(
                    state,
                    primary,
                    wrist,
                    image_format=self.args.image_format,
                    jpeg_quality=self.args.jpeg_quality,
                )

                if self._script_actions is not None:
                    if turn_idx >= len(self._script_actions):
                        episode_stats["end_reason"] = "script_done"
                        break
                    action = self._script_actions[turn_idx]
                    assistant_msg = {
                        "role": "assistant",
                        "content": "```json\n" + json.dumps(action) + "\n```",
                    }
                else:
                    messages = assemble_messages(
                        system_prompt,
                        turns,
                        user_msg,
                        trigger_turns=self.args.context_trigger_turns,
                        keep_first=self.args.context_keep_first,
                        keep_recent=self.args.context_keep_recent,
                        compact_evicted=self.args.context_compact_evicted,
                        max_milestones=self.args.context_max_milestones,
                    )
                    t_llm = time.monotonic()
                    req_seed = (
                        None
                        if self.args.seed is None
                        else int(self.args.seed) + episode_index * 1000 + turn_idx
                    )
                    content, reasoning, usage = call_openai_chat(
                        api_base=self.args.api_base,
                        api_key=api_key,
                        model=self.args.model,
                        messages=messages,
                        temperature=self.args.temperature,
                        top_p=self.args.top_p,
                        max_tokens=self.args.max_tokens,
                        enable_thinking=self.args.enable_thinking,
                        preserve_thinking=self.args.preserve_thinking,
                        reasoning_effort=self.args.reasoning_effort,
                        seed=req_seed,
                        timeout_s=self.args.request_timeout_s,
                    )
                    episode_stats["llm_wait_s"] += time.monotonic() - t_llm
                    episode_stats["prompt_tokens"] += usage["prompt_tokens"]
                    episode_stats["completion_tokens"] += usage["completion_tokens"]
                    assistant_msg = {"role": "assistant", "content": content}
                    if reasoning:
                        assistant_msg["reasoning_content"] = reasoning
                    full_text = f"{reasoning}\n</think>\n{content}" if reasoning else content
                    try:
                        action = parse_action_json(full_text)
                    except (ValueError, json.JSONDecodeError) as exc:
                        episode_stats["invalid_turns"] += 1
                        episode_stats["end_reason"] = f"invalid_action: {exc}"
                        break

                episode_stats["turns"] += 1
                is_milestone = _detect_milestone(prev_state, state)
                turns.append(
                    _CompletedTurn(
                        state=state,
                        user_message=user_msg,
                        assistant_message=assistant_msg,
                        action=action,
                        is_milestone=is_milestone,
                    )
                )
                prev_state = state

                controller = LiberoMotionController(proprio, kinematics, action)
                motion_outcome = "running"
                while True:
                    native_action = controller.next_native_action()
                    obs = bridge.step_native(native_action)
                    step_proprio = np.asarray(obs.features["state.proprioception"], dtype=np.float64)
                    step_kin = obs.metadata.get("libero_kinematics")
                    done_reason = controller.update(step_proprio, step_kin)
                    if done_reason is not None:
                        motion_outcome = done_reason
                        break
                episode_stats["motion_outcomes"].append(
                    {"turn": turn_idx, "outcome": motion_outcome, "steps": controller.steps_taken}
                )
                if turn_idx + 1 < self.args.max_turns:
                    obs = bridge.observe()
            else:
                episode_stats["end_reason"] = "max_turns"
        except _EpisodeOver:
            if episode_stats["end_reason"] == "running":
                episode_stats["end_reason"] = "env_ended"
        except BaseException as exc:  # noqa: BLE001
            episode_stats["end_reason"] = f"error: {type(exc).__name__}: {exc}"
            bridge.fail(exc)
        finally:
            bridge.finish()

    def act(self, observation: Observation) -> ActionChunk | EpisodeControl:
        if self._bridge is None or self._episode_id is None:
            raise RuntimeError("PearPolicy.act() called before reset()")
        self._bridge.offer_obs(observation)
        if self._thread is None:
            bridge = self._bridge
            episode_id = self._episode_id
            episode_index = self._episode_index
            episode_stats = self._episode_stats
            self._thread = threading.Thread(
                target=self._run_episode,
                args=(bridge, episode_id, episode_index, episode_stats),
                name=f"pear-{episode_index}",
                daemon=True,
            )
            self._thread.start()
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
        stats = {
            **self._bridge.stats(),
            **self._episode_stats,
            "llm_wait_s": round(float(self._episode_stats.get("llm_wait_s", 0.0)), 4),
            "episode_id": episode_id,
            "episode_wall_s": round(time.monotonic() - self._episode_started, 4),
            "outcome": dict(outcome),
        }
        summary_path = self._run_dir / f"profile_ep_{self._episode_index:04d}.json"
        summary_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    def end_episode(self, episode_id: str) -> None:
        if episode_id == self._episode_id:
            self._stop_current()
            self._episode_id = None

    def unload(self) -> None:
        self._stop_current()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve PEAR and TurboRUA checkpoints on LIBERO suites via RoboScope Kit"
    )
    parser.add_argument(
        "--api-base",
        default="http://127.0.0.1:8000/v1",
        help="Base URL of the OpenAI-compatible server, without /chat/completions (default: %(default)s).",
    )
    parser.add_argument(
        "--model",
        default="Qwen3.5-4B-TurboRUA-RL",
        help="Model name sent to the server (default: %(default)s).",
    )
    parser.add_argument(
        "--api-key", default="", help="API key sent to the server; takes precedence over --api-key-file."
    )
    parser.add_argument(
        "--api-key-file", default="", help="File to read the API key from when --api-key is not set."
    )
    parser.add_argument(
        "--policy-name", default="pear", help="Policy name reported to the Kit (default: %(default)s)."
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path.home() / ".roboscope" / "pear-runs"),
        help="Directory for the per-episode profile_ep_*.json summaries (default: %(default)s).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=512,
        help="Preferred width and height of both camera images, in pixels (default: %(default)s).",
    )
    parser.add_argument(
        "--image-format",
        choices=("png", "jpeg"),
        default="png",
        help="Encoding of the camera images sent to the model (default: %(default)s).",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=90,
        help="JPEG quality, used only with --image-format jpeg (default: %(default)s).",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.6, help="Sampling temperature (default: %(default)s)."
    )
    parser.add_argument(
        "--top-p", type=float, default=0.95, help="Nucleus sampling probability (default: %(default)s)."
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="Maximum tokens the model may generate per turn, including thinking (default: %(default)s).",
    )
    parser.add_argument(
        "--max-turns", type=int, default=40, help="Maximum model turns per episode (default: %(default)s)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base sampling seed, offset per episode and turn; by default no seed is sent.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default="",
        help="Value passed as reasoning_effort via chat_template_kwargs; not sent when empty.",
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable model thinking tokens via chat_template_kwargs.",
    )
    parser.add_argument(
        "--preserve-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preserve prior turns' reasoning in multi-turn context (PEAR/TurboRUA default).",
    )
    parser.add_argument(
        "--mirror-left-right",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Swap left/right in task instructions to match LIBERO's 180-deg rotated agentview.",
    )
    parser.add_argument(
        "--context-trigger-turns",
        type=int,
        default=0,
        help="TurboRUA sliding context compaction trigger (0 disables compaction; paper uses 20).",
    )
    parser.add_argument(
        "--context-keep-first",
        type=int,
        default=1,
        help="Number of earliest turns kept in full when context is compacted (default: %(default)s).",
    )
    parser.add_argument(
        "--context-keep-recent",
        type=int,
        default=3,
        help="Number of latest turns kept in full when context is compacted (default: %(default)s).",
    )
    parser.add_argument(
        "--context-compact-evicted",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Retain text-only state/action summaries for evicted middle turns.",
    )
    parser.add_argument(
        "--context-max-milestones",
        type=int,
        default=4,
        help="Maximum milestone turns (grasp, release, slip, yaw turn) kept in full (default: %(default)s).",
    )
    parser.add_argument(
        "--script",
        default="",
        help="Optional JSON file of deterministic PEAR/TurboRUA actions for simulator profiling.",
    )
    parser.add_argument(
        "--request-timeout-s",
        type=float,
        default=300.0,
        help="Seconds to wait for the server to respond before a model request fails (default: %(default)s).",
    )
    parser.add_argument(
        "--poll-s",
        type=float,
        default=5.0,
        help="Seconds to wait for the next action before telling the Kit to wait (default: %(default)s).",
    )
    parser.add_argument(
        "--observe-on-demand",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip camera renders during closed-loop motion steps and capture images on demand.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run(PearPolicy(args))


if __name__ == "__main__":
    main()
