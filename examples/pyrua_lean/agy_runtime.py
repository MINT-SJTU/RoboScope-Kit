# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Drive one PyRUA-Lean code-arm episode with Antigravity CLI (``agy``)."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

SERVER_NAME = "pyrualean"
AGY_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})


def _schema_preamble(arm: str, workspace_images: dict[str, str], direct_mcp_hint: bool) -> str:
    main_tool = "python" if arm == "cells" else "run_program"
    lines: list[str] = []
    if direct_mcp_hint:
        lines.append(
            f"# MCP tool calling (Antigravity CLI)\n\n"
            f"The robot control MCP server is `{SERVER_NAME}` with two tools:\n"
            f"- `{main_tool}`: arguments `{{\"code\": \"<python source>\"}}`\n"
            f"- `finish`: arguments `{{\"summary\": \"<short summary>\"}}`\n\n"
            f"Call `call_mcp_tool` directly with `ServerName=\"{SERVER_NAME}\"` and "
            f"`ToolName=\"{main_tool}\"` (or `\"finish\"`) using the schemas above. "
            f"Do not spend a turn reading MCP schema JSON files first."
        )
    if workspace_images:
        img_lines = "\n".join(f"- `{name}`: `{path}`" for name, path in workspace_images.items())
        lines.append(
            "# Initial camera images in workspace\n\n"
            "Step-0 camera images are saved in your workspace (you can inspect them with `read_file` "
            "or via `robo.look(...)` inside `python`):\n" + img_lines
        )
    return "\n\n".join(lines)


def _stage_card_images(card_images: dict[str, str], workspace: Path) -> dict[str, str]:
    staged: dict[str, str] = {}
    for name, src in card_images.items():
        src_path = Path(src)
        if not src_path.is_file():
            continue
        dst = workspace / f"step0_{name}{src_path.suffix or '.png'}"
        shutil.copy2(src_path, dst)
        staged[name] = str(dst)
    return staged


def _write_mcp_config(workspace: Path, mcp_url: str) -> Path:
    agents_dir = workspace / ".agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    config_path = agents_dir / "mcp_config.json"
    config = {"mcpServers": {SERVER_NAME: {"url": mcp_url}}}
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config_path


def _kill_group(proc: subprocess.Popen[Any], sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(proc.pid, sig)


def _parse_agy_events(events_path: Path) -> dict[str, Any]:
    turns = 0
    tool_calls: dict[str, int] = {}
    mcp_calls = 0
    read_file_schema_calls = 0
    errors: list[str] = []
    usage: dict[str, int] = {}
    conversation_id: str | None = None
    agent_duration_s: float | None = None
    first_mcp_s: float | None = None
    t_first_step: float | None = None
    tool_durations_s: list[float] = []

    with events_path.open(encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_type = ev.get("event")
            if event_type == "init":
                conversation_id = ev.get("conversation_id")
            elif event_type == "step_update":
                su = ev.get("step_update") or {}
                state = su.get("state")
                step_type = su.get("step_type")
                if step_type == "agent_response" and state == "DONE":
                    turns += 1
                    dur = su.get("duration_seconds")
                    if isinstance(dur, (int, float)):
                        if t_first_step is None:
                            t_first_step = float(dur)
                elif step_type == "tool" and state == "DONE":
                    tname = str(su.get("tool_name") or "unknown")
                    tinfo = su.get("tool_info") or {}
                    params = tinfo.get("parameters") or {}
                    dur = su.get("duration_seconds")
                    if isinstance(dur, (int, float)):
                        tool_durations_s.append(float(dur))
                    if tname == "call_mcp_tool":
                        mcp_tool = str(params.get("ToolName") or "mcp")
                        key = f"{SERVER_NAME}:{mcp_tool}"
                        tool_calls[key] = tool_calls.get(key, 0) + 1
                        mcp_calls += 1
                        if first_mcp_s is None and t_first_step is not None:
                            first_mcp_s = t_first_step
                    else:
                        tool_calls[tname] = tool_calls.get(tname, 0) + 1
                        if tname in ("read_file", "view_file"):
                            path = str(params.get("Path") or params.get("AbsolutePath") or "")
                            if f"/mcp/{SERVER_NAME}/" in path:
                                read_file_schema_calls += 1
                    if tinfo.get("error"):
                        errors.append(str(tinfo["error"])[:300])
            elif event_type == "result":
                res = ev.get("result") or {}
                if res.get("status") not in (None, "SUCCESS"):
                    errors.append(f"agy result status={res.get('status')}: {res.get('error') or ''}"[:300])
                if isinstance(res.get("duration_seconds"), (int, float)):
                    agent_duration_s = float(res["duration_seconds"])
                u = res.get("usage") or {}
                for src, dst in (
                    ("input_tokens", "input_tokens"),
                    ("cache_read_tokens", "cached_input_tokens"),
                    ("output_tokens", "output_tokens"),
                    ("thinking_tokens", "reasoning_output_tokens"),
                    ("total_tokens", "total_tokens"),
                ):
                    if u.get(src) is not None:
                        usage[dst] = int(u[src])

    out: dict[str, Any] = {
        "runtime": "agy",
        "turns": turns or None,
        "tool_calls": tool_calls,
        "mcp_calls": mcp_calls,
        "schema_read_calls": read_file_schema_calls,
        "errors": errors,
        "conversation_id": conversation_id,
        "agent_duration_s": agent_duration_s,
        "tool_wall_s": round(sum(tool_durations_s), 3),
    }
    out.update(usage)
    return out


def run_agy_agent(
    prompt: str,
    mcp_url: str,
    *,
    model: str,
    reasoning_effort: str,
    budget_s: float,
    workspace: Path,
    out_dir: Path,
    agy_bin: str = "agy",
    on_timeout: Callable[[], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    early_stop_on_solved: bool = True,
) -> tuple[str, int | None, dict[str, Any]]:
    """Run ``agy -p`` against ``mcp_url`` in ``workspace`` and audit its stream-json output."""

    _write_mcp_config(workspace, mcp_url)
    events_path = out_dir / "agy_events.jsonl"
    stderr_path = out_dir / "agy_stderr.txt"
    events_path.write_bytes(b"")
    stderr_path.write_bytes(b"")

    argv = [
        agy_bin,
        "-p",
        prompt,
        "--model",
        model,
        "--output-format",
        "stream-json",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
    ]
    if reasoning_effort in AGY_EFFORTS:
        argv.extend(["--effort", reasoning_effort])

    # Keep HOME and PATH intact so agy uses its configured credentials/binary, while isolating cwd.
    env = dict(os.environ)
    env["PYRUALEAN_MCP_URL"] = mcp_url

    timed_out = threading.Event()
    solved_early = threading.Event()
    started = time.perf_counter()

    with (
        events_path.open("wb") as events_file,
        stderr_path.open("wb") as err_file,
    ):
        proc = subprocess.Popen(
            argv,
            cwd=str(workspace),
            stdin=subprocess.DEVNULL,
            stdout=events_file,
            stderr=err_file,
            env=env,
            start_new_session=True,
        )

        def _monitor() -> None:
            while proc.poll() is None:
                if time.perf_counter() - started >= budget_s:
                    timed_out.set()
                    if on_timeout is not None:
                        with contextlib.suppress(Exception):
                            on_timeout()
                    _kill_group(proc, signal.SIGTERM)
                    return
                if early_stop_on_solved and should_stop is not None:
                    with contextlib.suppress(Exception):
                        if should_stop():
                            solved_early.set()
                            _kill_group(proc, signal.SIGTERM)
                            return
                time.sleep(0.1)

        monitor = threading.Thread(target=_monitor, daemon=True, name="agy-monitor")
        monitor.start()
        try:
            returncode = proc.wait(timeout=max(1.0, budget_s + 30.0))
        except subprocess.TimeoutExpired:
            timed_out.set()
            _kill_group(proc, signal.SIGKILL)
            returncode = proc.wait()
        monitor.join(timeout=2.0)

    audit = _parse_agy_events(events_path)
    audit["solved_early_stop"] = solved_early.is_set()
    if timed_out.is_set():
        return "timeout", returncode, audit
    if solved_early.is_set():
        return "completed", 0, audit
    return "completed", returncode, audit


def save_recorded_workload_episode(
    workload_path: Path,
    *,
    task: str,
    seed: int,
    model: str,
    runtime: str,
    cells: list[dict[str, Any]],
    solved: bool,
    env_steps: int | None,
    policy_wall_s: float | None,
) -> None:
    """Atomically merge one recorded episode into a replayable workload JSON (multi-replica safe)."""
    if not cells:
        return
    workload_path = workload_path.expanduser().resolve()
    workload_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = workload_path.with_suffix(workload_path.suffix + ".lock")
    key = f"{task}_l{int(seed)}"
    record = {
        "task": task,
        "seed": int(seed),
        "runtime": runtime,
        "model": model,
        "source_solved": bool(solved),
        "source_steps": env_steps,
        "source_wall_s": round(policy_wall_s or 0.0, 2),
        "cells": cells,
    }
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            data: dict[str, Any] = {
                "schema": "roboscope-pyrualean-workload-v1",
                "episodes": {},
            }
            if workload_path.is_file():
                with contextlib.suppress(json.JSONDecodeError, OSError):
                    loaded = json.loads(workload_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        data = loaded
            episodes = dict(data.get("episodes") or {})
            prev = episodes.get(key)
            if not isinstance(prev, dict) or record["source_solved"] or not prev.get("source_solved"):
                episodes[key] = record
            data["schema"] = "roboscope-pyrualean-workload-v1"
            data["episodes"] = dict(sorted(episodes.items()))
            tmp_path = workload_path.with_suffix(f"{workload_path.suffix}.tmp.{os.getpid()}")
            tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp_path.replace(workload_path)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def play_episode_agy(
    cell: Any,
    out_dir: Path,
    *,
    arm: str = "cells",
    model: str = "gemini-4-neon-medium",
    reasoning_effort: str = "medium",
    budget_s: float = 1200.0,
    max_programs: int | None = None,
    agy_bin: str = "agy",
    images: str = "on-demand",
    feedback: str = "pure",
    max_turns: int | None = 100,
    robot: str = "robodojo_xpl_rgb",
    boot_options: dict[str, Any] | None = None,
    primitives: str = "no-vla",
    direct_mcp_hint: bool = True,
    early_stop_on_solved: bool = True,
    on_toolkit_ready: Callable[[Any], None] | None = None,
    host: Any | None = None,
    record_workload: Path | None = None,
) -> dict[str, Any]:
    """Run one PyRUA-Lean episode driven by Antigravity CLI (``agy``) and write ``result.json``."""

    from pyrualean._backend import Ledger
    from pyrualean.arms import ArmToolkit
    from pyrualean.hosts.common import RESULT_SCHEMA, stop_all
    from pyrualean.mcp_server import ArmMcpServer
    from pyrualean.play import _conclude, _make_backend, _recordable, build_prompt
    from pyrualean.robots import get_adapter
    from pyrualean.sandbox import DESCRIPTION as SANDBOX_DESCRIPTION

    adapter = get_adapter(robot)
    host = host if host is not None else adapter.host_module()
    boot_options = dict(boot_options or {})
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace = out_dir / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir()

    started = time.perf_counter()
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "system": "pyrualean",
        "arm": arm,
        "backend": adapter.name,
        "robot": adapter.name,
        "suite": cell.suite,
        "task": cell.task,
        "seed": cell.seed,
        "task_language": None,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "max_programs": max_programs,
        "images": images,
        "feedback": feedback,
        "guides": False,
        "max_turns": max_turns,
        "budget_mode": "calls" if max_turns else "wall",
        "environment_success": False,
        "status": "boot_error",
        "reason": None,
        "error": None,
        "finish": None,
        "calls": 0,
        "stateful_calls": 0,
        "env_steps": 0,
        "tool_turns": 0,
        "policy_wall_s": None,
        "startup_s": None,
        "total_wall_s": None,
        "timeout_s": budget_s,
        "max_episode_steps": cell.max_episode_steps,
        "prompt": None,
        "generation": None,
        "host": {
            "python": sys.executable,
            "cuda_device": cell.cuda_device,
            "primitive_set": primitives,
            "runtime": "agy",
            "agy_bin": agy_bin,
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "notes": [],
    }
    toolkit = None
    daemons: list[Any] = []
    server = None
    ledger = Ledger()
    arm_toolkit: ArmToolkit | None = None
    try:
        toolkit, daemons = host.boot(cell, out_dir, **boot_options)
        if on_toolkit_ready is not None:
            on_toolkit_ready(toolkit)
        result["host"]["boot_options"] = _recordable(boot_options)
        result["host"]["sandbox"] = SANDBOX_DESCRIPTION
        result["startup_s"] = time.perf_counter() - started
        backend = _make_backend(host, toolkit)
        card = host.dump_card(toolkit, cell, out_dir)
        result["task_language"] = card.task_language
        robo = adapter.robot_cls(backend, ledger=ledger, primitives=primitives)
        arm_toolkit = ArmToolkit(
            robo,
            arm=arm,
            workspace=workspace,
            max_programs=max_programs,
            program_timeout_s=budget_s,
            images=images,
            feedback=feedback,
            max_turns=max_turns,
        )
        recorded_cells: list[dict[str, Any]] = []
        last_tool_end = [time.perf_counter()]
        if record_workload is not None:
            orig_execute_tool = arm_toolkit.execute_tool

            def _recording_execute_tool(name: str, input_dict: dict[str, Any]) -> Any:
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
                    return orig_execute_tool(name, input_dict)
                finally:
                    last_tool_end[0] = time.perf_counter()

            arm_toolkit.execute_tool = _recording_execute_tool  # type: ignore[method-assign]
        server = ArmMcpServer(
            arm_toolkit,
            annotations={"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        )
        mcp_url = server.start()
        staged_images = _stage_card_images(dict(card.images), workspace)
        base_prompt = build_prompt(
            arm,
            card,
            budget_s=int(budget_s),
            max_programs=max_programs,
            images=images,
            feedback=feedback,
            guides=False,
            budget_mode="calls" if max_turns else "wall",
            adapter=adapter,
            primitives=primitives,
        )
        preamble = _schema_preamble(arm, staged_images, direct_mcp_hint=direct_mcp_hint)
        prompt = f"{preamble}\n\n{base_prompt}" if preamble else base_prompt
        (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        result["prompt"] = {
            "chars": len(prompt),
            "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "images": list(staged_images.values()),
        }

        policy_started = time.perf_counter()
        last_tool_end[0] = policy_started
        status, returncode, generation = run_agy_agent(
            prompt,
            mcp_url,
            model=model,
            reasoning_effort=reasoning_effort,
            budget_s=budget_s,
            workspace=workspace,
            out_dir=out_dir,
            agy_bin=agy_bin,
            on_timeout=lambda: robo._stop_episode("timeout"),
            should_stop=getattr(backend, "episode_over", None),
            early_stop_on_solved=early_stop_on_solved,
        )
        result["policy_wall_s"] = time.perf_counter() - policy_started
        result["status"] = status
        result["reason"] = "timeout" if status == "timeout" else None
        result["agy_returncode"] = returncode
        result["planner_attempts"] = 1
        result["generation"] = generation
        result["finish"] = arm_toolkit.finish
        result["generation"]["sandbox_flags"] = arm_toolkit.sandbox_flags
        _conclude(backend)
        result["environment_success"] = bool(backend.solved())
        if status == "completed" and arm_toolkit.turn_budget_exhausted and not result["environment_success"]:
            result["status"] = "call_budget"
            result["reason"] = f"call budget exhausted ({max_turns})"
        if (
            result["status"] == "completed"
            and result["generation"].get("errors")
            and arm_toolkit.finish is None
            and not result["environment_success"]
        ):
            result["status"] = "planner_error"
            result["reason"] = "provider error mid-episode"
        result["env_steps_total"] = backend.env_steps()
        if status == "completed" and returncode != 0:
            result["notes"].append(f"agy exited {returncode}")
    except BaseException as exc:  # noqa: BLE001
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        if result["status"] == "boot_error":
            result["notes"].append("host failed before the agent started")
        else:
            result["status"] = "error"
    finally:
        result["calls"] = len(ledger)
        result["stateful_calls"] = ledger.stateful_calls()
        result["env_steps"] = ledger.env_steps()
        if arm_toolkit is not None:
            result["tool_turns"] = len(arm_toolkit.turns)
            (out_dir / "tool_turns.json").write_text(
                json.dumps(arm_toolkit.turns, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        ledger.write_jsonl(out_dir / "calls.jsonl")
        if record_workload is not None and recorded_cells:
            save_recorded_workload_episode(
                record_workload,
                task=cell.task,
                seed=int(cell.seed),
                model=model,
                runtime="agy",
                cells=recorded_cells,
                solved=bool(result.get("environment_success")),
                env_steps=result.get("env_steps_total"),
                policy_wall_s=result.get("policy_wall_s"),
            )
        if server is not None:
            with contextlib.suppress(Exception):
                server.stop()
        stop_all(toolkit, daemons)
        result["total_wall_s"] = time.perf_counter() - started
        (out_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return result
