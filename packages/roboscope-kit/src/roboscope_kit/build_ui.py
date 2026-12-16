# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Rich, zero-dependency terminal progress UI for ``roboscope build``.

Renders an animated, modern Unicode/ANSI dashboard on interactive TTYs (stages, live concurrent
download bars with speed/ETA/resume indicators, and a compact rolling log preview) and degrades
cleanly to plain text on non-TTY streams, CI, ``NO_COLOR``, ``TERM=dumb``, or ``--verbose``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from roboscope_kit.build_fetch import EVENTS_ENV

SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
BAR_FILLED = "█"
BAR_TIP = "▓"
BAR_EMPTY = "░"

# ANSI styles (256-color / standard SGR, broadly supported across macOS/Linux terminals)
_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_CYAN = "\x1b[38;5;39m"
_BLUE = "\x1b[38;5;75m"
_GREEN = "\x1b[38;5;42m"
_YELLOW = "\x1b[38;5;214m"
_RED = "\x1b[38;5;203m"
_GRAY = "\x1b[38;5;244m"
_TRACK = "\x1b[38;5;239m"
_BORDER = "\x1b[38;5;240m"

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_LOG_TAIL_LIMIT = 3
_ERROR_TAIL_LIMIT = 20
_MAX_BOX_WIDTH = 96
_MIN_BOX_WIDTH = 62

# Heuristic stage inference from raw build script output when explicit stage events are absent.
_STAGE_HINTS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\b(conda create|micromamba create|uv venv|Creating virtual environment)\b", re.I),
     "env", "Create Python environment"),
    (re.compile(r"\b(pip install|uv pip install|Resolved \d+ packages|Installing collected)\b", re.I),
     "deps", "Install Python dependencies"),
    (re.compile(r"\b(git clone|Cloning into|git.*fetch|Checking out)\b", re.I),
     "source", "Fetch pinned sources"),
    (re.compile(r"\b(Downloading|downloading|Asset verified|Fetching)\b"),
     "assets", "Download & verify assets"),
    (re.compile(r"\b(Extracting|extracting|unzip|tar\s+-)\b", re.I),
     "extract", "Extract & verify assets"),
    (re.compile(r"\b(self-test|roboscope check|check\s+\w+|render check|runtime versions verified)\b", re.I),
     "check", "Self-test runtime"),
)


def is_rich_tty(stream: TextIO | None = None, *, verbose: bool = False, plain: bool = False) -> bool:
    """Return True when ``stream`` supports interactive ANSI redraws."""

    if verbose or plain:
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


def format_bytes(value: float | int | None, *, compact: bool = False) -> str:
    if value is None or value < 0:
        return "?"
    num = float(value)
    sep = "" if compact else " "
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num < 1024.0 or unit == "TB":
            return f"{num:.0f}{sep}{unit}" if unit == "B" else f"{num:.1f}{sep}{unit}"
        num /= 1024.0
    return f"{num:.1f}{sep}TB"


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


def _sanitize_terminal_text(raw: str) -> str:
    """Strip ANSI escapes, apply ``\\r`` / ``\\b`` terminal semantics, and drop C0 controls."""

    stripped = _strip_ansi(raw)
    if "\r" in stripped:
        parts = [part for part in stripped.split("\r") if part.strip()]
        stripped = parts[-1] if parts else ""
    out: list[str] = []
    for ch in stripped:
        if ch == "\b":
            if out:
                out.pop()
        elif ch == "\t":
            out.append(" ")
        elif ord(ch) >= 32 and ord(ch) != 127:
            out.append(ch)
    return "".join(out).strip()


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


def _render_bar(fraction: float | None, width: int, frame_idx: int, *, verifying: bool = False) -> str:
    width = max(8, width)
    if verifying:
        pos = frame_idx % width
        chars = []
        for idx in range(width):
            dist = min(abs(idx - pos), width - abs(idx - pos))
            if dist <= 1:
                chars.append(f"{_YELLOW}{BAR_FILLED}{_RESET}")
            else:
                chars.append(f"{_TRACK}{BAR_EMPTY}{_RESET}")
        return "".join(chars)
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
class StageState:
    id: str
    title: str
    state: str = "pending"  # pending | running | done | skipped | failed
    started_at: float | None = None
    ended_at: float | None = None
    detail: str = ""

    def elapsed(self, now: float) -> float | None:
        if self.started_at is None:
            return None
        return (self.ended_at or now) - self.started_at


@dataclass
class DownloadState:
    id: str
    label: str
    state: str = "downloading"  # queued | downloading | verifying | done | cached | failed
    downloaded: int = 0
    total: int | None = None
    resumed: int = 0
    speed_bps: float = 0.0
    streams: int = 0
    unit: str = "bytes"
    started_at: float = 0.0
    ended_at: float | None = None


class BuildDashboard:
    """Thread-safe state model and ANSI renderer for a single benchmark build."""

    def __init__(
        self,
        benchmark: str,
        install_dir: Path,
        *,
        mirrors_summary: str | None = None,
        concurrency_summary: str | None = None,
        stream: TextIO | None = None,
        rich: bool = True,
        width: int | None = None,
    ) -> None:
        self.benchmark = benchmark
        self.install_dir = install_dir
        self.mirrors_summary = mirrors_summary
        self.concurrency_summary = concurrency_summary
        self.stream = sys.stderr if stream is None else stream
        self.rich = rich
        self._fixed_width = width
        self.started_at = time.monotonic()
        self.finished_at: float | None = None
        self.failed = False
        self._lock = threading.Lock()
        self._stages: list[StageState] = []
        self._stage_map: dict[str, StageState] = {}
        self._downloads: list[DownloadState] = []
        self._download_map: dict[str, DownloadState] = {}
        self._log_tail: deque[str] = deque(maxlen=_LOG_TAIL_LIMIT)
        self._error_tail: deque[str] = deque(maxlen=_ERROR_TAIL_LIMIT)
        self._has_explicit_stages = False
        self._placeholder_stage_id: str | None = None
        self._frame = 0
        self._last_rendered_lines = 0
        self._cursor_hidden = False

    def _box_width(self) -> int:
        if self._fixed_width is not None:
            return max(_MIN_BOX_WIDTH, min(_MAX_BOX_WIDTH, self._fixed_width))
        cols = shutil.get_terminal_size((88, 24)).columns
        return max(_MIN_BOX_WIDTH, min(_MAX_BOX_WIDTH, cols - 2))

    def set_stage(
        self,
        stage_id: str,
        state: str,
        title: str | None = None,
        detail: str | None = None,
        *,
        placeholder: bool = False,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            if (
                state == "running"
                and not placeholder
                and self._placeholder_stage_id is not None
                and stage_id != self._placeholder_stage_id
            ):
                ph_id = self._placeholder_stage_id
                self._stages = [item for item in self._stages if item.id != ph_id]
                self._stage_map.pop(ph_id, None)
                self._placeholder_stage_id = None
            if state == "running":
                # Auto-close any previously running stage when a new one starts.
                for item in self._stages:
                    if item.id != stage_id and item.state == "running":
                        item.state = "done"
                        item.ended_at = now
            stage = self._stage_map.get(stage_id)
            if stage is None:
                stage = StageState(id=stage_id, title=title or stage_id, state=state)
                self._stages.append(stage)
                self._stage_map[stage_id] = stage
            else:
                if title:
                    stage.title = title
                stage.state = state
            if placeholder and state == "running":
                self._placeholder_stage_id = stage_id
            if detail is not None:
                stage.detail = detail
            if state == "running" and stage.started_at is None:
                stage.started_at = now
            elif state in ("done", "skipped", "failed"):
                if stage.started_at is None:
                    stage.started_at = now
                stage.ended_at = now

    def apply_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "stage":
            with self._lock:
                self._has_explicit_stages = True
            self.set_stage(
                str(event.get("id", "build")),
                str(event.get("state", "running")),
                event.get("title"),
                event.get("detail"),
            )
            return
        if kind == "download":
            now = time.monotonic()
            did = str(event.get("id") or event.get("label") or "download")
            label = str(event.get("label") or did)
            state = str(event.get("state", "downloading"))
            with self._lock:
                # Ensure a download stage is visible if no explicit stage is running.
                if not any(s.state == "running" for s in self._stages):
                    stage = self._stage_map.get("assets")
                    if stage is None:
                        stage = StageState(
                            id="assets", title="Download & verify assets", state="running", started_at=now,
                        )
                        self._stages.append(stage)
                        self._stage_map["assets"] = stage
                    elif stage.state != "running":
                        stage.state = "running"
                        stage.ended_at = None
                dl = self._download_map.get(did)
                if dl is None:
                    dl = DownloadState(id=did, label=label, started_at=now)
                    self._downloads.append(dl)
                    self._download_map[did] = dl
                dl.label = label
                dl.state = state
                dl.downloaded = int(event.get("downloaded") or 0)
                total = event.get("total")
                dl.total = int(total) if total is not None else None
                resumed = int(event.get("resumed") or 0)
                if resumed > dl.resumed:
                    dl.resumed = resumed
                dl.speed_bps = float(event.get("speed_bps") or 0.0)
                dl.streams = int(event.get("streams") or 0)
                if event.get("unit"):
                    dl.unit = str(event["unit"])
                if state in ("done", "cached", "failed"):
                    dl.ended_at = now

    def ingest_log_line(self, raw_line: str) -> None:
        cleaned = _sanitize_terminal_text(raw_line)
        if not cleaned:
            return
        with self._lock:
            self._log_tail.append(cleaned)
            self._error_tail.append(cleaned)
            explicit = self._has_explicit_stages
        if explicit:
            return
        # Heuristic stage update only when script didn't emit explicit stage events.
        for pattern, stage_id, title in _STAGE_HINTS:
            if pattern.search(cleaned):
                with self._lock:
                    existing = self._stage_map.get(stage_id)
                    if existing is None or existing.state == "pending":
                        pass
                    else:
                        break
                self.set_stage(stage_id, "running", title)
                break

    def finish(self, *, ok: bool) -> None:
        now = time.monotonic()
        with self._lock:
            self.finished_at = now
            self.failed = not ok
            for item in self._stages:
                if item.state == "running":
                    item.state = "done" if ok else "failed"
                    item.ended_at = now

    def error_lines(self) -> list[str]:
        with self._lock:
            return list(self._error_tail)

    def render_frame_lines(self) -> list[str]:
        """Build the framed ANSI lines for the current snapshot."""

        now = self.finished_at or time.monotonic()
        with self._lock:
            self._frame += 1
            frame = self._frame
            stages = [
                StageState(s.id, s.title, s.state, s.started_at, s.ended_at, s.detail)
                for s in self._stages
            ]
            downloads = [
                DownloadState(
                    d.id, d.label, d.state, d.downloaded, d.total, d.resumed,
                    d.speed_bps, d.streams, d.unit, d.started_at, d.ended_at,
                )
                for d in self._downloads
            ]
            logs = list(self._log_tail)
            failed = self.failed
            finished = self.finished_at is not None

        box_w = self._box_width()
        inner = box_w - 4  # "│ " + content + " │"

        def row(content: str) -> str:
            return f"{_BORDER}│{_RESET} {_pad_visible(content, inner)} {_BORDER}│{_RESET}"

        def divider() -> str:
            return f"{_BORDER}├{'─' * (box_w - 2)}┤{_RESET}"

        elapsed_str = format_duration(now - self.started_at)
        if finished:
            status_badge = f"{_GREEN}{_BOLD}DONE{_RESET}" if not failed else f"{_RED}{_BOLD}FAILED{_RESET}"
        else:
            spin = SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]
            status_badge = f"{_CYAN}{spin}{_RESET}"

        left_hdr = (
            f" {status_badge} {_BOLD}roboscope build{_RESET} "
            f"{_GRAY}·{_RESET} {_CYAN}{_BOLD}{self.benchmark}{_RESET} "
        )
        right_hdr = f" {_GRAY}{elapsed_str}{_RESET} "
        fill_len = max(1, box_w - 2 - _display_width(left_hdr) - _display_width(right_hdr))
        top_border = (
            f"{_BORDER}╭─{_RESET}{left_hdr}"
            f"{_BORDER}{'─' * (fill_len - 1)}{_RESET}{right_hdr}{_BORDER}╮{_RESET}"
        )

        lines: list[str] = [top_border]

        # Metadata header rows
        target_str = _truncate_plain(str(self.install_dir), inner - 10)
        lines.append(row(f"{_GRAY}Target  {_RESET} {target_str}"))
        meta_parts: list[str] = []
        if self.mirrors_summary:
            meta_parts.append(f"{_GRAY}Mirrors {_RESET} {self.mirrors_summary}")
        if self.concurrency_summary:
            meta_parts.append(f"{_GRAY}Parallel{_RESET} {self.concurrency_summary}")
        if meta_parts:
            meta_line = f"  {_GRAY}·{_RESET}  ".join(meta_parts)
            if _display_width(meta_line) > inner:
                # Split cleanly if narrow terminal.
                for part in meta_parts:
                    lines.append(row(_truncate_plain(_strip_ansi(part), inner)))
            else:
                lines.append(row(meta_line))

        lines.append(divider())

        # Stage checklist
        if not stages:
            spin = SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]
            lines.append(row(f"{_CYAN}{spin}{_RESET} Running build script…"))
        else:
            for stage in stages:
                if stage.state == "done":
                    icon = f"{_GREEN}✓{_RESET}"
                    title_txt = stage.title
                elif stage.state == "running":
                    icon = f"{_CYAN}{SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]}{_RESET}"
                    title_txt = f"{_BOLD}{stage.title}{_RESET}"
                elif stage.state == "skipped":
                    icon = f"{_GRAY}–{_RESET}"
                    title_txt = f"{_GRAY}{stage.title}{_RESET}"
                elif stage.state == "failed":
                    icon = f"{_RED}✗{_RESET}"
                    title_txt = f"{_RED}{_BOLD}{stage.title}{_RESET}"
                else:
                    icon = f"{_GRAY}○{_RESET}"
                    title_txt = f"{_GRAY}{stage.title}{_RESET}"

                dur = stage.elapsed(now)
                dur_txt = f"{_GRAY}{format_short_duration(dur)}{_RESET}" if dur is not None else ""
                detail_txt = f" {_GRAY}({stage.detail}){_RESET}" if stage.detail else ""
                avail = inner - 2 - (_display_width(dur_txt) + 1 if dur_txt else 0)
                left_stage = f"{icon} {title_txt}{detail_txt}"
                if _display_width(left_stage) > inner - (_display_width(dur_txt) + 1):
                    plain_title = _truncate_plain(stage.title, max(10, avail))
                    left_stage = f"{icon} {plain_title}"
                gap = max(1, inner - _display_width(left_stage) - _display_width(dur_txt))
                lines.append(row(f"{left_stage}{' ' * gap}{dur_txt}"))

        # Download progress bars (show active first, plus up to 3 most recently completed)
        active_dls = [d for d in downloads if d.state in ("queued", "downloading", "verifying")]
        done_dls = [d for d in downloads if d.state in ("done", "cached", "failed")]
        shown_dls = [*done_dls[-2:], *active_dls[:6]]
        if shown_dls:
            lines.append(divider())
            for dl in shown_dls:
                lines.append(row(self._format_download_line(dl, inner, frame)))

        # Compact dim log tail (while running)
        if logs and not finished:
            lines.append(divider())
            for log_line in logs:
                clipped = _truncate_plain(log_line, inner - 2)
                lines.append(row(f"{_DIM}› {clipped}{_RESET}"))

        lines.append(f"{_BORDER}╰{'─' * (box_w - 2)}╯{_RESET}")
        return lines

    def _format_download_line(self, dl: DownloadState, width: int, frame: int) -> str:
        name_w = min(19, max(12, width // 5))
        name = _pad_visible(_truncate_plain(dl.label, name_w), name_w)

        if dl.state == "cached":
            size_txt = format_bytes(dl.total) if dl.unit == "bytes" else f"{dl.downloaded} {dl.unit}"
            return f"  {_GREEN}✓{_RESET} {name} {_GRAY}cached ({size_txt}){_RESET}"

        if dl.state == "done":
            size_txt = (
                format_bytes(dl.total)
                if dl.unit == "bytes"
                else f"{dl.downloaded}/{dl.total} {dl.unit}"
            )
            dur = (dl.ended_at - dl.started_at) if dl.ended_at else 0.0
            resumed_note = f" {_GREEN}↺{_RESET}" if dl.resumed > 0 else ""
            return (
                f"  {_GREEN}✓{_RESET} {name} "
                f"{_GRAY}{size_txt} in {format_short_duration(dur)}{_RESET}{resumed_note}"
            )

        if dl.state == "failed":
            return f"  {_RED}✗{_RESET} {name} {_RED}download failed{_RESET}"

        if dl.state == "verifying":
            frac = (dl.downloaded / dl.total) if (dl.total and dl.total > 0) else None
            pct = f"{frac * 100:4.0f}%" if frac is not None else "   …"
            bar_w = max(12, width - name_w - 22)
            bar = _render_bar(frac, bar_w, frame, verifying=True)
            return f"  {_YELLOW}◈{_RESET} {name} {bar} {_YELLOW}{pct} SHA-256{_RESET}"

        # Active downloading bar
        frac = (dl.downloaded / dl.total) if (dl.total and dl.total > 0) else None
        pct = f"{frac * 100:5.1f}%" if frac is not None else "  --%"
        if dl.unit == "files":
            amount = f"{dl.downloaded}/{dl.total or '?'} files"
            speed_txt = f"×{dl.streams}" if dl.streams > 1 else ""
            eta_txt = ""
        else:
            amount = (
                f"{format_bytes(dl.downloaded, compact=True)}/{format_bytes(dl.total, compact=True)}"
                if dl.total
                else format_bytes(dl.downloaded, compact=True)
            )
            speed_txt = f"{format_bytes(dl.speed_bps, compact=True)}/s" if dl.speed_bps > 0 else ""
            eta_txt = ""
            if dl.total and dl.speed_bps > 0 and dl.downloaded < dl.total:
                eta_s = (dl.total - dl.downloaded) / dl.speed_bps
                eta_txt = f"ETA {format_short_duration(eta_s)}"

        core_parts: list[str] = [f"{_BOLD}{pct}{_RESET}", amount]
        if speed_txt:
            core_parts.append(f"{_CYAN}{speed_txt}{_RESET}")
        optional_parts: list[str] = []
        if eta_txt:
            optional_parts.append(f"{_GRAY}{eta_txt}{_RESET}")
        if dl.unit == "bytes" and dl.streams > 1:
            optional_parts.append(f"{_BLUE}×{dl.streams}{_RESET}")
        if dl.resumed > 0 and dl.unit == "bytes":
            optional_parts.append(f"{_GREEN}↺{format_bytes(dl.resumed, compact=True)}{_RESET}")

        # Keep as many optional metrics as fit while preserving at least a 10-cell bar.
        chosen = list(core_parts)
        for opt in optional_parts:
            candidate = " ".join([*chosen, opt])
            if width - name_w - _display_width(candidate) - 6 >= 10:
                chosen.append(opt)
        right = " ".join(chosen)
        bar_w = max(8, width - name_w - _display_width(right) - 6)
        bar = _render_bar(frac, bar_w, frame)
        spin = SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]
        return f"  {_CYAN}{spin}{_RESET} {name} {bar} {right}"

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


class _TerminatedError(BaseException):
    """Internal signal raised when the parent process receives SIGTERM during a build."""


@contextmanager
def _handle_sigterm() -> Iterator[None]:
    """Convert SIGTERM into ``_TerminatedError`` on the main thread so child groups are reaped."""

    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGTERM"):
        yield
        return

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        raise _TerminatedError

    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _terminate_process_group(proc: subprocess.Popen[Any], *, grace_s: float = 5.0) -> None:
    """Terminate ``proc`` and every descendant in its POSIX session/process group."""

    if os.name == "posix" and hasattr(os, "killpg"):
        pgid = proc.pid
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGTERM)
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGKILL)
            proc.wait()
        # Ensure grandchildren (e.g. build_fetch / curl / uv) have also exited before returning.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(0.05)
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)
        return

    proc.terminate()
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_build_command(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    benchmark: str,
    install_dir: Path,
    mirrors_summary: str | None = None,
    concurrency_summary: str | None = None,
    verbose: bool = False,
    stream: TextIO | None = None,
) -> tuple[int, Path | None, list[str]]:
    """Run ``build-runtime.sh`` with live TTY progress UI, event streaming, and full log capture.

    Returns ``(returncode, log_path, error_tail_lines)``.
    """

    target_stream = sys.stderr if stream is None else stream
    rich = is_rich_tty(target_stream, verbose=verbose)

    # Create event file & raw log file in a temp directory (install_dir may not exist yet).
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"roboscope-build-{benchmark}-"))
    events_file = tmp_dir / "events.jsonl"
    events_file.touch()
    raw_log = tmp_dir / "build.log"

    child_env = {**env, EVENTS_ENV: str(events_file)}
    new_session = os.name == "posix"

    if not rich:
        # Plain / verbose / non-TTY mode: stream output directly and preserve classic behavior.
        proc = subprocess.Popen(list(argv), env=child_env, start_new_session=new_session)
        try:
            with _handle_sigterm():
                return proc.wait(), None, []
        except KeyboardInterrupt:
            _terminate_process_group(proc)
            raise
        except _TerminatedError:
            _terminate_process_group(proc)
            return 143, None, []
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    dashboard = BuildDashboard(
        benchmark,
        install_dir,
        mirrors_summary=mirrors_summary,
        concurrency_summary=concurrency_summary,
        stream=target_stream,
        rich=True,
    )
    dashboard.set_stage("preflight", "done", "Preflight & mirrors")
    dashboard.set_stage("build", "running", f"Build {benchmark} runtime", placeholder=True)

    stop_render = threading.Event()
    event_offset = 0

    def poll_events() -> None:
        nonlocal event_offset
        try:
            with events_file.open("r", encoding="utf-8", errors="replace") as handle:
                handle.seek(event_offset)
                for line in handle:
                    if not line.endswith("\n"):
                        break
                    event_offset += len(line.encode("utf-8"))
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(payload, dict):
                        dashboard.apply_event(payload)
        except OSError:
            pass

    def render_loop() -> None:
        while not stop_render.is_set():
            poll_events()
            dashboard.draw()
            stop_render.wait(0.1)

    renderer = threading.Thread(target=render_loop, daemon=True)
    proc = subprocess.Popen(
        list(argv),
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=new_session,
    )

    renderer.start()
    returncode = 1
    final_log: Path | None = None
    try:
        with _handle_sigterm(), raw_log.open("w", encoding="utf-8") as log_handle:
            assert proc.stdout is not None
            for line in proc.stdout:
                log_handle.write(line)
                dashboard.ingest_log_line(line)
            returncode = proc.wait()
    except KeyboardInterrupt:
        _terminate_process_group(proc)
        returncode = 130
        raise
    except _TerminatedError:
        _terminate_process_group(proc)
        returncode = 143
    finally:
        stop_render.set()
        renderer.join(timeout=2.0)
        poll_events()
        dashboard.finish(ok=(returncode == 0))
        dashboard.draw()
        dashboard.close()
        try:
            if install_dir.is_dir() and raw_log.is_file():
                final_log = install_dir / ".roboscope-build.log"
                shutil.copyfile(raw_log, final_log)
        except OSError:
            final_log = None
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return returncode, final_log, dashboard.error_lines()


class MultiHostBuildDashboard:
    """Live updating TTY panel for ``roboscope build BENCHMARK --hosts a,b``."""

    def __init__(
        self,
        benchmark: str,
        builds: Sequence[dict[str, Any]],
        *,
        stream: TextIO | None = None,
        rich: bool = True,
        width: int | None = None,
    ) -> None:
        self.benchmark = benchmark
        self.builds = builds
        self.stream = sys.stderr if stream is None else stream
        self.rich = rich
        self._fixed_width = width
        self.started_at = time.monotonic()
        self._frame = 0
        self._last_lines = 0
        self._cursor_hidden = False

    def _box_width(self) -> int:
        if self._fixed_width is not None:
            return max(_MIN_BOX_WIDTH, min(_MAX_BOX_WIDTH, self._fixed_width))
        cols = shutil.get_terminal_size((88, 24)).columns
        return max(_MIN_BOX_WIDTH, min(_MAX_BOX_WIDTH, cols - 2))

    def render_lines(self) -> list[str]:
        self._frame += 1
        frame = self._frame
        box_w = self._box_width()
        inner = box_w - 4
        now_wall = time.time()
        elapsed = format_duration(time.monotonic() - self.started_at)

        done_count = sum(1 for b in self.builds if b["state"] in ("built", "already built"))
        total_count = len(self.builds)
        any_building = any(b["state"] == "building" for b in self.builds)
        badge = (
            f"{_CYAN}{SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]}{_RESET}"
            if any_building
            else f"{_GREEN}✓{_RESET}"
        )

        left_hdr = (
            f" {badge} {_BOLD}roboscope build{_RESET} {_GRAY}·{_RESET} "
            f"{_CYAN}{_BOLD}{self.benchmark}{_RESET} {_GRAY}({done_count}/{total_count} hosts){_RESET} "
        )
        right_hdr = f" {_GRAY}{elapsed}{_RESET} "
        fill = max(1, box_w - 2 - _display_width(left_hdr) - _display_width(right_hdr))
        lines = [
            f"{_BORDER}╭─{_RESET}{left_hdr}"
            f"{_BORDER}{'─' * (fill - 1)}{_RESET}{right_hdr}{_BORDER}╮{_RESET}"
        ]

        host_w = max(8, min(18, max((len(str(b["host"])) for b in self.builds), default=8)))
        for build in self.builds:
            state = build["state"]
            if state in ("built", "already built"):
                icon = f"{_GREEN}✓{_RESET}"
                state_txt = f"{_GREEN}{state}{_RESET}"
            elif state == "building":
                icon = f"{_CYAN}{SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]}{_RESET}"
                dur = format_short_duration(now_wall - build["started_at"]) if "started_at" in build else ""
                state_txt = f"{_CYAN}building{_RESET}" + (f" {_GRAY}{dur}{_RESET}" if dur else "")
            elif state == "skipped":
                icon = f"{_YELLOW}–{_RESET}"
                state_txt = f"{_YELLOW}skipped{_RESET}"
            else:
                icon = f"{_RED}✗{_RESET}"
                state_txt = f"{_RED}{state}{_RESET}"

            host_name = _pad_visible(_truncate_plain(str(build["host"]), host_w), host_w)
            detail = build.get("line") or build.get("error") or ""
            prefix = f"{icon} {_BOLD}{host_name}{_RESET}  {state_txt}"
            rem = inner - _display_width(prefix) - 2
            detail_txt = f"  {_GRAY}{_truncate_plain(str(detail), rem)}{_RESET}" if detail and rem > 6 else ""
            row_txt = _pad_visible(prefix + detail_txt, inner)
            lines.append(f"{_BORDER}│{_RESET} {row_txt} {_BORDER}│{_RESET}")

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
