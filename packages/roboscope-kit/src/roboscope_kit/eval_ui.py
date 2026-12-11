# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Rich, zero-dependency terminal progress UI for ``roboscope eval``.

Renders a live ANSI/Unicode evaluation dashboard on interactive TTYs for both local single-host
runs (watching ``events.jsonl``, ``manifest.json``, and ``autotune/`` candidate probes) and
multi-host SSH runs (``roboscope eval ... --hosts a,b``). Degrades cleanly to plain text on
non-TTY streams, CI, ``--json``, ``NO_COLOR``, or ``TERM=dumb``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
BAR_FILLED = "█"
BAR_TIP = "▓"
BAR_EMPTY = "░"

_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_CYAN = "\x1b[38;5;39m"
_BLUE = "\x1b[38;5;75m"
_GREEN = "\x1b[38;5;42m"
_YELLOW = "\x1b[38;5;214m"
_RED = "\x1b[38;5;203m"
_GRAY = "\x1b[38;5;244m"
_TRACK = "\x1b[38;5;239m"
_BORDER = "\x1b[38;5;240m"

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CANDIDATE_RE = re.compile(r"^candidate-k(\d+)-g(\d+)$")
_MAX_BOX_WIDTH = 96
_MIN_BOX_WIDTH = 62


def is_rich_tty(stream: TextIO | None = None, *, plain: bool = False) -> bool:
    """Return True when ``stream`` supports interactive ANSI redraws."""

    if plain:
        return False
    if os.environ.get("NO_COLOR", "") != "":
        return False
    term = os.environ.get("TERM", "")
    if term.lower() in ("", "dumb"):
        return False
    target = sys.stderr if stream is None else stream
    try:
        return bool(target.isatty())
    except Exception:
        return False


def format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_short_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _display_width(text: str) -> int:
    clean = _strip_ansi(text)
    width = 0
    for ch in clean:
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _truncate_plain(text: str, max_width: int) -> str:
    if max_width <= 0:
        return ""
    if _display_width(text) <= max_width:
        return text
    out: list[str] = []
    width = 0
    limit = max(1, max_width - 1)
    for ch in text:
        w = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if width + w > limit:
            break
        out.append(ch)
        width += w
    return "".join(out) + "…"


def _pad_visible(text: str, target_width: int) -> str:
    vis = _display_width(text)
    if vis >= target_width:
        return text
    return text + (" " * (target_width - vis))


def _render_bar(fraction: float | None, width: int, frame_idx: int) -> str:
    width = max(8, width)
    if fraction is None:
        pos = frame_idx % width
        chars = []
        for idx in range(width):
            if abs(idx - pos) <= 2:
                chars.append(f"{_CYAN}{BAR_FILLED}{_RESET}")
            else:
                chars.append(f"{_TRACK}{BAR_EMPTY}{_RESET}")
        return "".join(chars)
    clamped = max(0.0, min(1.0, fraction))
    filled = int(clamped * width)
    if filled >= width:
        return f"{_GREEN}{BAR_FILLED * width}{_RESET}"
    rem = width - filled
    if filled == 0:
        return f"{_TRACK}{BAR_EMPTY * width}{_RESET}"
    return f"{_CYAN}{BAR_FILLED * (filled - 1)}{_BLUE}{BAR_TIP}{_TRACK}{BAR_EMPTY * rem}{_RESET}"


@dataclass
class _Stage:
    id: str
    title: str
    state: str = "pending"  # pending | running | done | failed
    started_at: float | None = None
    ended_at: float | None = None
    detail: str = ""

    def elapsed(self, now: float) -> float | None:
        if self.started_at is None:
            return None
        return (self.ended_at or now) - self.started_at


class EvalDashboard:
    """Thread-safe state model and ANSI renderer for a single-suite ``roboscope eval`` run."""

    def __init__(
        self,
        benchmark: str,
        suite: str,
        output_dir: Path,
        *,
        suite_position: tuple[int, int] | None = None,
        config_tags: Sequence[str] = (),
        stream: TextIO | None = None,
        rich: bool = True,
        width: int | None = None,
    ) -> None:
        self.benchmark = benchmark
        self.suite = suite
        self.output_dir = output_dir
        self.suite_position = suite_position
        self.base_config_tags = list(config_tags)
        self.stream = sys.stderr if stream is None else stream
        self.rich = rich
        self._fixed_width = width
        self.started_at = time.monotonic()
        self.finished_at: float | None = None
        self.failed = False
        self._lock = threading.Lock()
        self._stages: list[_Stage] = [
            _Stage("server", "Load Policy replicas", "running", started_at=self.started_at),
            _Stage("workers", "Start simulator Workers", "pending"),
            _Stage("eval", "Evaluating episodes", "pending"),
        ]
        self._stage_map: dict[str, _Stage] = {s.id: s for s in self._stages}
        self._concurrency: int | None = None
        self._replicas: int | None = None
        self._episodes = 0
        self._total_episodes: int | None = None
        self._resumed_episodes = 0
        self._successes = 0
        self._failures = 0
        self._success_rate: float | None = None
        self._total_steps = 0
        self._eval_started_at: float | None = None
        self._initial_steps_at_resume = 0
        self._baseline_captured = False
        self._frame = 0
        self._last_rendered_lines = 0
        self._cursor_hidden = False

    def _box_width(self) -> int:
        if self._fixed_width is not None:
            return max(_MIN_BOX_WIDTH, min(_MAX_BOX_WIDTH, self._fixed_width))
        cols = shutil.get_terminal_size((88, 24)).columns
        return max(_MIN_BOX_WIDTH, min(_MAX_BOX_WIDTH, cols - 2))

    def _ensure_stage(self, stage_id: str, title: str, *, before: str | None = None) -> _Stage:
        existing = self._stage_map.get(stage_id)
        if existing is not None:
            return existing
        stage = _Stage(stage_id, title)
        if before and before in self._stage_map:
            idx = next(i for i, s in enumerate(self._stages) if s.id == before)
            self._stages.insert(idx, stage)
        else:
            self._stages.append(stage)
        self._stage_map[stage_id] = stage
        return stage

    def _activate_stage(self, stage_id: str, detail: str | None = None) -> None:
        now = time.monotonic()
        stage = self._stage_map[stage_id]
        for item in self._stages:
            if item.id != stage_id and item.state == "running":
                item.state = "done"
                item.ended_at = now
        stage.state = "running"
        if stage.started_at is None:
            stage.started_at = now
        stage.ended_at = None
        if detail is not None:
            stage.detail = detail

    def update_execution(self, concurrency: int | None, replicas: int | None) -> None:
        with self._lock:
            if concurrency:
                self._concurrency = int(concurrency)
                if "workers" in self._stage_map:
                    self._stage_map["workers"].detail = f"K={self._concurrency}"
            if replicas:
                self._replicas = int(replicas)
                if "server" in self._stage_map:
                    self._stage_map["server"].detail = f"g={self._replicas}"

    def update_autotune(
        self,
        *,
        probing_k: int | None = None,
        probing_g: int | None = None,
        probe_episodes: int = 0,
        probe_total: int | None = None,
        selected_k: int | None = None,
        selected_g: int | None = None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            stage = self._ensure_stage("autotune", "Autotune K/g", before="workers")
            if selected_k is not None and selected_g is not None:
                stage.state = "done"
                if stage.started_at is None:
                    stage.started_at = now
                stage.ended_at = now
                stage.detail = f"selected K={selected_k}, g={selected_g}"
                self._concurrency = selected_k
                self._replicas = selected_g
            elif probing_k is not None and probing_g is not None:
                ep_note = (
                    f" · {probe_episodes}/{probe_total} ep"
                    if probe_total
                    else (f" · {probe_episodes} ep" if probe_episodes else "")
                )
                self._activate_stage("autotune", detail=f"probing K={probing_k}, g={probing_g}{ep_note}")

    def apply_event(self, event: Mapping[str, Any]) -> None:
        kind = event.get("type")
        now = time.monotonic()
        with self._lock:
            if kind == "phase":
                phase = str(event.get("phase") or "")
                if phase == "server-starting":
                    self._activate_stage("server")
                elif phase == "workers-starting":
                    detail = f"K={self._concurrency}" if self._concurrency else None
                    self._activate_stage("workers", detail=detail)
                elif phase == "evaluation":
                    self._activate_stage("eval")
                    if self._eval_started_at is None:
                        self._eval_started_at = now
            elif kind == "inference-pool":
                target = event.get("target_replicas")
                if isinstance(target, int) and target > 0:
                    self._replicas = target
                    self._stage_map["server"].detail = f"g={target}"
            elif kind == "resume":
                conc = event.get("concurrency")
                reps = event.get("replicas")
                if isinstance(conc, int) and conc > 0:
                    self._concurrency = conc
                if isinstance(reps, int) and reps > 0:
                    self._replicas = reps
                completed_ep = event.get("completed_episodes")
                if isinstance(completed_ep, int) and completed_ep > 0:
                    self._resumed_episodes = completed_ep
            elif kind in ("progress", "complete"):
                episodes = int(event.get("episodes") or 0)
                total = event.get("total_episodes")
                if isinstance(total, int) and total > 0:
                    self._total_episodes = total
                if not self._baseline_captured:
                    self._baseline_captured = True
                    if self._resumed_episodes > 0:
                        self._initial_steps_at_resume = int(event.get("total_steps") or 0)
                    elif episodes > 0 and self._eval_started_at is None:
                        self._eval_started_at = now
                self._episodes = episodes
                self._successes = int(event.get("successes") or 0)
                self._failures = int(event.get("failures") or 0)
                rate = event.get("success_rate")
                self._success_rate = float(rate) if isinstance(rate, (int, float)) else None
                self._total_steps = int(event.get("total_steps") or 0)
                if kind == "progress" and self._stage_map["eval"].state != "running":
                    self._activate_stage("eval")
                    if self._eval_started_at is None:
                        self._eval_started_at = now
                elif kind == "complete":
                    for item in self._stages:
                        if item.state == "running":
                            item.state = "done"
                            item.ended_at = now

    def finish(self, *, ok: bool) -> None:
        now = time.monotonic()
        with self._lock:
            self.finished_at = now
            self.failed = not ok
            for item in self._stages:
                if item.state == "running":
                    item.state = "done" if ok else "failed"
                    item.ended_at = now

    def render_frame_lines(self) -> list[str]:
        now = self.finished_at or time.monotonic()
        with self._lock:
            self._frame += 1
            frame = self._frame
            stages = [
                _Stage(s.id, s.title, s.state, s.started_at, s.ended_at, s.detail)
                for s in self._stages
            ]
            concurrency = self._concurrency
            replicas = self._replicas
            episodes = self._episodes
            total_episodes = self._total_episodes
            resumed = self._resumed_episodes
            successes = self._successes
            failures = self._failures
            success_rate = self._success_rate
            total_steps = self._total_steps
            eval_started_at = self._eval_started_at
            initial_steps = self._initial_steps_at_resume
            failed = self.failed
            finished = self.finished_at is not None

        box_w = self._box_width()
        inner = box_w - 4

        def row(content: str) -> str:
            return f"{_BORDER}│{_RESET} {_pad_visible(content, inner)} {_BORDER}│{_RESET}"

        def divider() -> str:
            return f"{_BORDER}├{'─' * (box_w - 2)}┤{_RESET}"

        elapsed_str = format_duration(now - self.started_at)
        if finished:
            badge = f"{_GREEN}{_BOLD}DONE{_RESET}" if not failed else f"{_RED}{_BOLD}FAILED{_RESET}"
        else:
            badge = f"{_CYAN}{SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]}{_RESET}"

        suite_tag = ""
        if self.suite_position is not None:
            pos, count = self.suite_position
            suite_tag = f" {_GRAY}({pos}/{count}){_RESET}"
        left_hdr = (
            f" {badge} {_BOLD}roboscope eval{_RESET} {_GRAY}·{_RESET} "
            f"{_CYAN}{_BOLD}{self.benchmark}{_RESET} {_GRAY}/{_RESET} {_BOLD}{self.suite}{_RESET}{suite_tag} "
        )
        right_hdr = f" {_GRAY}{elapsed_str}{_RESET} "
        fill = max(1, box_w - 2 - _display_width(left_hdr) - _display_width(right_hdr))
        lines: list[str] = [
            f"{_BORDER}╭─{_RESET}{left_hdr}{_BORDER}{'─' * (fill - 1)}{_RESET}{right_hdr}{_BORDER}╮{_RESET}"
        ]

        out_str = _truncate_plain(str(self.output_dir), inner - 9)
        lines.append(row(f"{_GRAY}Output  {_RESET} {out_str}"))
        cfg_items: list[str] = []
        if concurrency is not None and replicas is not None:
            cfg_items.append(f"K={concurrency} workers")
            cfg_items.append(f"g={replicas} replicas")
        cfg_items.extend(self.base_config_tags)
        if cfg_items:
            cfg_line = f" {_GRAY}·{_RESET} ".join(cfg_items)
            lines.append(row(f"{_GRAY}Config  {_RESET} {_truncate_plain(_strip_ansi(cfg_line), inner - 9)}"))

        lines.append(divider())

        for stage in stages:
            if stage.state == "done":
                icon = f"{_GREEN}✓{_RESET}"
                title_txt = stage.title
            elif stage.state == "running":
                icon = f"{_CYAN}{SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]}{_RESET}"
                title_txt = f"{_BOLD}{stage.title}{_RESET}"
            elif stage.state == "failed":
                icon = f"{_RED}✗{_RESET}"
                title_txt = f"{_RED}{_BOLD}{stage.title}{_RESET}"
            else:
                icon = f"{_GRAY}○{_RESET}"
                title_txt = f"{_GRAY}{stage.title}{_RESET}"
            dur = stage.elapsed(now)
            dur_txt = f"{_GRAY}{format_short_duration(dur)}{_RESET}" if dur is not None else ""
            detail_txt = f" {_GRAY}({stage.detail}){_RESET}" if stage.detail else ""
            left = f"{icon} {title_txt}{detail_txt}"
            avail = inner - (_display_width(dur_txt) + 1 if dur_txt else 0)
            if _display_width(left) > avail:
                left = f"{icon} {_truncate_plain(stage.title, max(10, avail - 2))}"
            gap = max(1, inner - _display_width(left) - _display_width(dur_txt))
            lines.append(row(f"{left}{' ' * gap}{dur_txt}"))

        # Evaluation progress bar and live score / throughput strip
        if total_episodes is not None or episodes > 0:
            lines.append(divider())
            frac = (episodes / total_episodes) if (total_episodes and total_episodes > 0) else None
            pct = f"{frac * 100:5.1f}%" if frac is not None else "  --%"
            ep_txt = f"{episodes}/{total_episodes} ep" if total_episodes else f"{episodes} ep"

            eval_elapsed = (now - eval_started_at) if eval_started_at is not None else 0.0
            new_episodes = max(0, episodes - resumed)
            eta_txt = ""
            if (
                total_episodes
                and new_episodes > 0
                and episodes < total_episodes
                and eval_elapsed > 0.2
            ):
                ep_per_s = new_episodes / eval_elapsed
                eta_txt = f"ETA {format_short_duration((total_episodes - episodes) / ep_per_s)}"

            right_parts = [f"{_BOLD}{pct}{_RESET}", ep_txt]
            if eta_txt:
                right_parts.append(f"{_GRAY}{eta_txt}{_RESET}")
            if resumed > 0:
                right_parts.append(f"{_GREEN}↺{resumed}{_RESET}")
            right = "  ".join(right_parts)
            bar_w = max(12, inner - _display_width(right) - 2)
            bar = _render_bar(frac, bar_w, frame)
            lines.append(row(f"{bar}  {right}"))

            # Second stats line: success rate, steps, throughput
            stat_parts: list[str] = []
            scored = successes + failures
            if success_rate is not None and scored > 0:
                rate_color = _GREEN if success_rate >= 0.5 else _YELLOW
                stat_parts.append(
                    f"{_GRAY}Success{_RESET} "
                    f"{rate_color}{_BOLD}{successes}/{scored} ({success_rate:.1%}){_RESET}"
                )
            elif episodes > 0:
                stat_parts.append(f"{_GRAY}Completed{_RESET} {_BOLD}{episodes}{_RESET} ep")
            if total_steps > 0:
                stat_parts.append(f"{_GRAY}Steps{_RESET} {total_steps:,}")
                new_steps = max(0, total_steps - initial_steps)
                if eval_elapsed > 0.2 and new_steps > 0:
                    stat_parts.append(f"{_CYAN}{new_steps / eval_elapsed:.1f} steps/s{_RESET}")
            if stat_parts:
                lines.append(row(f"  {_GRAY}·{_RESET}  ".join(stat_parts)))

        lines.append(f"{_BORDER}╰{'─' * (box_w - 2)}╯{_RESET}")
        return lines

    def draw(self) -> None:
        if not self.rich:
            return
        lines = self.render_frame_lines()
        buf: list[str] = []
        if not self._cursor_hidden:
            buf.append("\x1b[?25l")
            self._cursor_hidden = True
        if self._last_rendered_lines > 0:
            buf.append(f"\x1b[{self._last_rendered_lines}A\r")
        for line in lines:
            buf.append(f"\x1b[2K{line}\n")
        if self._last_rendered_lines > len(lines):
            extra = self._last_rendered_lines - len(lines)
            for _ in range(extra):
                buf.append("\x1b[2K\n")
            buf.append(f"\x1b[{extra}A")
        self._last_rendered_lines = len(lines)
        self.stream.write("".join(buf))
        self.stream.flush()

    def close(self) -> None:
        if self._cursor_hidden:
            self.stream.write("\x1b[?25h")
            self.stream.flush()
            self._cursor_hidden = False


class EvalProgressWatcher:
    """Background watcher that tails ``<output_dir>/events.jsonl`` and renders ``EvalDashboard``."""

    def __init__(
        self,
        benchmark: str,
        suite: str,
        output_dir: Path,
        *,
        suite_position: tuple[int, int] | None = None,
        config_tags: Sequence[str] = (),
        enabled: bool = True,
        stream: TextIO | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.enabled = enabled and is_rich_tty(stream)
        self.dashboard = EvalDashboard(
            benchmark,
            suite,
            output_dir,
            suite_position=suite_position,
            config_tags=config_tags,
            stream=stream,
            rich=self.enabled,
        )
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._events_offset = 0
        self._manifest_loaded = False
        self._autotune_done = False

    def __enter__(self) -> EvalProgressWatcher:
        if self.enabled:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self, *, ok: bool) -> None:
        if not self.enabled:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._poll_once()
        self.dashboard.finish(ok=ok)
        self.dashboard.draw()
        self.dashboard.close()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._stop.is_set():
            self.stop(ok=(exc_type is None))

    def _poll_once(self) -> None:
        # 1. Check autotune probes while formal manifest hasn't started yet.
        autotune_dir = self.output_dir / "autotune"
        if not self._autotune_done and autotune_dir.is_dir():
            summary_path = autotune_dir / "autotune-summary.json"
            if summary_path.is_file():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    sel = summary.get("selected") or {}
                    if sel.get("k") and sel.get("g"):
                        self.dashboard.update_autotune(
                            selected_k=int(sel["k"]), selected_g=int(sel["g"]),
                        )
                        self._autotune_done = True
                except (OSError, json.JSONDecodeError, ValueError):
                    pass
            else:
                candidates = sorted(
                    (p for p in autotune_dir.iterdir() if p.is_dir() and _CANDIDATE_RE.match(p.name)),
                    key=lambda p: p.stat().st_mtime,
                )
                if candidates:
                    latest = candidates[-1]
                    m = _CANDIDATE_RE.match(latest.name)
                    if m:
                        prog_path = latest / "progress.json"
                        ep, tot = 0, None
                        if prog_path.is_file():
                            try:
                                pdata = json.loads(prog_path.read_text(encoding="utf-8"))
                                ep = int(pdata.get("episodes") or 0)
                                tot = int(pdata["total_episodes"]) if pdata.get("total_episodes") else None
                            except (OSError, json.JSONDecodeError, ValueError):
                                pass
                        self.dashboard.update_autotune(
                            probing_k=int(m.group(1)),
                            probing_g=int(m.group(2)),
                            probe_episodes=ep,
                            probe_total=tot,
                        )

        # 2. Read execution K/g from manifest.json once written.
        manifest_path = self.output_dir / "manifest.json"
        if not self._manifest_loaded and manifest_path.is_file():
            try:
                mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
                exe = mdata.get("execution") if isinstance(mdata, dict) else None
                if isinstance(exe, dict) and exe.get("concurrency") and exe.get("replicas"):
                    self.dashboard.update_execution(int(exe["concurrency"]), int(exe["replicas"]))
                    self._manifest_loaded = True
            except (OSError, json.JSONDecodeError, ValueError):
                pass

        # 3. Tail events.jsonl incrementally.
        events_path = self.output_dir / "events.jsonl"
        if events_path.is_file():
            try:
                size = events_path.stat().st_size
                if size < self._events_offset:
                    self._events_offset = 0
                with events_path.open("r", encoding="utf-8", errors="replace") as handle:
                    handle.seek(self._events_offset)
                    for line in handle:
                        if not line.endswith("\n"):
                            break
                        self._events_offset += len(line.encode("utf-8"))
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(payload, dict):
                            self.dashboard.apply_event(payload)
            except OSError:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self.dashboard.draw()
            self._stop.wait(0.12)


@dataclass
class _ShardProgress:
    done: int = 0
    total: int | None = None
    label: str = ""
    unit: str = "ep"
    successes: int | None = None
    failures: int | None = None
    total_steps: int | None = None


class MultiHostEvalDashboard:
    """Live updating TTY panel for ``roboscope eval ... --hosts a,b``."""

    def __init__(
        self,
        benchmark: str,
        suite: str,
        shards: Sequence[dict[str, Any]],
        *,
        stream: TextIO | None = None,
        rich: bool = True,
        width: int | None = None,
    ) -> None:
        self.benchmark = benchmark
        self.suite = suite
        self.shards = shards
        self.stream = sys.stderr if stream is None else stream
        self.rich = rich
        self._fixed_width = width
        self.started_at = time.monotonic()
        self._frame = 0
        self._last_lines = 0
        self._cursor_hidden = False
        self._shard_progress: dict[int, _ShardProgress] = {}

    def _box_width(self) -> int:
        if self._fixed_width is not None:
            return max(_MIN_BOX_WIDTH, min(_MAX_BOX_WIDTH, self._fixed_width))
        cols = shutil.get_terminal_size((88, 24)).columns
        return max(_MIN_BOX_WIDTH, min(_MAX_BOX_WIDTH, cols - 2))

    def update_shard(
        self,
        index: int,
        done: int,
        total: int | None,
        label: str,
        *,
        unit: str = "ep",
        successes: int | None = None,
        failures: int | None = None,
        total_steps: int | None = None,
    ) -> None:
        self._shard_progress[index] = _ShardProgress(
            done=done,
            total=total,
            label=label,
            unit=unit,
            successes=successes,
            failures=failures,
            total_steps=total_steps,
        )

    def render_lines(self) -> list[str]:
        self._frame += 1
        frame = self._frame
        box_w = self._box_width()
        inner = box_w - 4
        elapsed_s = time.monotonic() - self.started_at
        elapsed = format_duration(elapsed_s)

        any_running = any(s["state"] == "running" for s in self.shards)
        all_ok = all(s["state"] == "succeeded" for s in self.shards)
        if any_running:
            badge = f"{_CYAN}{SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]}{_RESET}"
        elif all_ok:
            badge = f"{_GREEN}{_BOLD}DONE{_RESET}"
        else:
            badge = f"{_RED}{_BOLD}FAILED{_RESET}"

        left_hdr = (
            f" {badge} {_BOLD}roboscope eval{_RESET} {_GRAY}·{_RESET} "
            f"{_CYAN}{_BOLD}{self.benchmark}{_RESET} {_GRAY}/{_RESET} "
            f"{_BOLD}{self.suite}{_RESET} {_GRAY}({len(self.shards)} hosts){_RESET} "
        )
        right_hdr = f" {_GRAY}{elapsed}{_RESET} "
        fill = max(1, box_w - 2 - _display_width(left_hdr) - _display_width(right_hdr))
        lines = [
            f"{_BORDER}╭─{_RESET}{left_hdr}{_BORDER}{'─' * (fill - 1)}{_RESET}{right_hdr}{_BORDER}╮{_RESET}"
        ]

        def row(content: str) -> str:
            return f"{_BORDER}│{_RESET} {_pad_visible(content, inner)} {_BORDER}│{_RESET}"

        # Aggregate bar (episodes when every shard reports total_episodes, else items)
        entries = [self._shard_progress.get(s["index"], _ShardProgress()) for s in self.shards]
        known_totals = [e.total for e in entries if e.total is not None and e.total > 0]
        if known_totals and len(known_totals) == len(self.shards):
            agg_unit = "ep" if all(e.unit == "ep" for e in entries) else "items"
            agg_done = sum(
                (e.total or 0) if s["state"] == "succeeded" and e.done < (e.total or 0) else e.done
                for s, e in zip(self.shards, entries, strict=True)
            )
            agg_total = sum(known_totals)
            frac = agg_done / agg_total if agg_total > 0 else 0.0
            eta_txt = ""
            if agg_done > 0 and agg_done < agg_total and elapsed_s > 1.0:
                rem_s = (agg_total - agg_done) / (agg_done / elapsed_s)
                eta_txt = f"  {_GRAY}ETA {format_short_duration(rem_s)}{_RESET}"
            right = f"{_BOLD}{frac * 100:5.1f}%{_RESET}  {agg_done}/{agg_total} {agg_unit}{eta_txt}"
            bar_w = max(12, inner - _display_width(right) - 2)
            lines.append(row(f"{_render_bar(frac, bar_w, frame)}  {right}"))

            # Aggregate success rate & steps across shards when episode stats are available
            agg_succ = sum(e.successes for e in entries if e.successes is not None)
            agg_fail = sum(e.failures for e in entries if e.failures is not None)
            agg_steps = sum(e.total_steps for e in entries if e.total_steps is not None)
            scored = agg_succ + agg_fail
            stat_parts: list[str] = []
            if scored > 0:
                rate = agg_succ / scored
                rate_color = _GREEN if rate >= 0.5 else _YELLOW
                stat_parts.append(
                    f"{_GRAY}Success{_RESET} {rate_color}{_BOLD}{agg_succ}/{scored} ({rate:.1%}){_RESET}"
                )
            if agg_steps > 0:
                stat_parts.append(f"{_GRAY}Steps{_RESET} {agg_steps:,}")
                if elapsed_s > 1.0:
                    stat_parts.append(f"{_CYAN}{agg_steps / elapsed_s:.1f} steps/s{_RESET}")
            if stat_parts:
                lines.append(row(f"  {_GRAY}·{_RESET}  ".join(stat_parts)))
            lines.append(f"{_BORDER}├{'─' * (box_w - 2)}┤{_RESET}")

        host_w = max(8, min(16, max((len(str(s["host"])) for s in self.shards), default=8)))
        for shard in self.shards:
            idx = shard["index"]
            state = shard["state"]
            entry = self._shard_progress.get(idx, _ShardProgress(label=state))
            if state == "succeeded":
                icon = f"{_GREEN}✓{_RESET}"
                status_txt = f"{_GREEN}succeeded{_RESET}"
            elif state == "running":
                icon = f"{_CYAN}{SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]}{_RESET}"
                status_txt = f"{_CYAN}{entry.label}{_RESET}"
            elif state == "unreachable":
                icon = f"{_YELLOW}!{_RESET}"
                status_txt = f"{_YELLOW}{entry.label}{_RESET}"
            else:
                icon = f"{_RED}✗{_RESET}"
                status_txt = f"{_RED}{entry.label}{_RESET}"

            host_txt = _pad_visible(_truncate_plain(str(shard["host"]), host_w), host_w)
            prefix = f"{icon} shard {idx}  {_BOLD}{host_txt}{_RESET}"
            if entry.total is not None and entry.total > 0:
                frac = 1.0 if state == "succeeded" else (entry.done / entry.total)
                mini_w = max(10, min(22, inner - _display_width(prefix) - _display_width(status_txt) - 6))
                mini_bar = _render_bar(frac, mini_w, frame)
                lines.append(row(f"{prefix}  {mini_bar}  {status_txt}"))
            else:
                lines.append(row(f"{prefix}  {status_txt}"))

        lines.append(f"{_BORDER}╰{'─' * (box_w - 2)}╯{_RESET}")
        return lines

    def draw(self) -> None:
        if not self.rich:
            return
        lines = self.render_lines()
        buf: list[str] = []
        if not self._cursor_hidden:
            buf.append("\x1b[?25l")
            self._cursor_hidden = True
        if self._last_lines > 0:
            buf.append(f"\x1b[{self._last_lines}A\r")
        for line in lines:
            buf.append(f"\x1b[2K{line}\n")
        if self._last_lines > len(lines):
            extra = self._last_lines - len(lines)
            for _ in range(extra):
                buf.append("\x1b[2K\n")
            buf.append(f"\x1b[{extra}A")
        self._last_lines = len(lines)
        self.stream.write("".join(buf))
        self.stream.flush()

    def close(self) -> None:
        if self._cursor_hidden:
            self.stream.write("\x1b[?25h")
            self.stream.flush()
            self._cursor_hidden = False
