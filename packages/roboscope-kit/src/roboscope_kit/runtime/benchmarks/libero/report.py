# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Render a LIBERO failure-attribution summary as a self-contained, offline HTML report.

The report embeds its data as JSON and uses only locally installed fonts, so it opens without network access
and prints to a clean PDF. When episode videos are available, every inspected attempt gets a player linked to
its timeline (a button jumps to just before the decisive step, and clicking the timeline seeks to that step).
When ``ffmpeg`` is available, three keyframes per attempt are embedded as small JPEGs so a printed or PDF copy
still shows the decisive moment.
"""

from __future__ import annotations

import base64
import html
import json
import math
import os
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_VIDEO_FPS = 10.0
KEYFRAME_LEAD_STEPS = 15
KEYFRAME_WIDTH = 224
SERIES_STRIDE = 2
TEMPLATE_PATH = Path(__file__).with_name("report_template.html")

# <record_id>--<anything>--<success|failure>.mp4, record_id = task-<T>-episode-<E>[-attempt-<A>]
_VIDEO_NAME = re.compile(
    r"^task-(?P<task>\d+)-episode-(?P<episode>\d+)(?:-attempt-(?P<attempt>\d+))?"
    r"(?:--.*)?--(?P<outcome>success|failure)\.mp4$"
)
# Legacy worker naming: task-<TT>-episode-<EE>-<success|failure>.mp4 (first attempt only).
_LEGACY_VIDEO_NAME = re.compile(
    r"^task-(?P<task>\d+)-episode-(?P<episode>\d+)-(?P<outcome>success|failure)\.mp4$"
)


def find_videos(video_dir: Path | None) -> dict[tuple[int, int, int], Path]:
    """Map ``(task_id, episode_index, attempt)`` to the episode's MP4 under ``video_dir``.

    Both the ``<record_id>--...--<outcome>.mp4`` naming and the legacy ``task-TT-episode-EE-<outcome>.mp4``
    naming are recognized; when both exist for one attempt, the former wins.
    """
    videos: dict[tuple[int, int, int], Path] = {}
    if video_dir is None or not video_dir.is_dir():
        return videos
    legacy: dict[tuple[int, int, int], Path] = {}
    for path in sorted(video_dir.glob("*.mp4")):
        match = _VIDEO_NAME.match(path.name)
        if match is not None:
            key = (int(match["task"]), int(match["episode"]), int(match["attempt"] or 0))
            videos.setdefault(key, path)
            continue
        match = _LEGACY_VIDEO_NAME.match(path.name)
        if match is not None:
            legacy.setdefault((int(match["task"]), int(match["episode"]), 0), path)
    for key, path in legacy.items():
        videos.setdefault(key, path)
    return videos


def default_video_dir(trace_dir: Path) -> Path | None:
    """Return ``<trace-dir>/../videos`` or ``<trace-dir>/../video``, whichever exists first."""
    for name in ("videos", "video"):
        candidate = trace_dir.parent / name
        if candidate.is_dir():
            return candidate
    return None


def find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    try:
        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except (OSError, RuntimeError):
        return None


def extract_frame(ffmpeg: str, video: Path, seconds: float, width: int = KEYFRAME_WIDTH) -> bytes | None:
    """Return one JPEG frame of ``video`` at ``seconds``, or None when ffmpeg yields nothing."""
    command = [
        ffmpeg,
        "-v",
        "error",
        "-ss",
        f"{max(0.0, seconds):.3f}",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-vf",
        f"scale={width}:-2",
        "-q:v",
        "6",
        "-f",
        "image2pipe",
        "-c:v",
        "mjpeg",
        "-",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0 or not completed.stdout:
        return None
    return completed.stdout


def keyframe_steps(decisive_step: int | None, steps: int) -> list[tuple[int, str]]:
    """Pick the steps the keyframe strip shows: before the decisive step, at it, and the last frame."""
    last = max(0, steps - 1)
    if decisive_step is None:
        return [(0, "start"), (last // 2, "middle"), (last, "last frame")]
    decisive = min(max(0, int(decisive_step)), last)
    lead = max(0, decisive - KEYFRAME_LEAD_STEPS)
    return [(lead, "before"), (decisive, "decisive"), (last, "last frame")]


def _keyframes(
    ffmpeg: str | None, video: Path, decisive_step: int | None, steps: int, fps: float
) -> list[dict[str, Any]]:
    if ffmpeg is None:
        return []
    frames = []
    for step, label in keyframe_steps(decisive_step, steps):
        data = extract_frame(ffmpeg, video, step / fps)
        if data is None:
            continue
        encoded = base64.b64encode(data).decode("ascii")
        frames.append({"step": step, "label": label, "src": f"data:image/jpeg;base64,{encoded}"})
    return frames


def _distance(first: Sequence[float] | None, second: Sequence[float] | None, dims: int) -> float | None:
    if not first or not second:
        return None
    return math.dist(first[:dims], second[:dims])


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(float(value), digits)


def _series(trace: dict[str, Any], goal_index: int) -> list[list[Any]]:
    """Downsample one goal's timeline to ``[step, bits, touch, destination XY distance, z, eef distance]``.

    ``bits`` packs the goal predicates; ``touch`` is 0 (no contact), 1 (touching) or 2 (grasping) the goal
    object.
    """
    steps = trace["steps"]
    if not steps:
        return []
    goal = trace["goal_state"][goal_index]
    target = trace["goal_objects"][goal_index]
    destination = goal[2] if len(goal) > 2 else None
    final_positions = trace.get("goal_positions_final", {})
    chosen = list(steps[::SERIES_STRIDE])
    if chosen[-1] is not steps[-1]:
        chosen.append(steps[-1])
    rows = []
    for row in chosen:
        bits = sum(1 << index for index, value in enumerate(row["predicates"]) if value)
        touch = 2 if target in row["grasp"] else 1 if target in row["contact"] else 0
        position = row["positions"].get(target)
        destination_position = None
        if destination is not None:
            destination_position = row["positions"].get(destination, final_positions.get(destination))
        rows.append(
            [
                int(row["step"]),
                bits,
                touch,
                _round(_distance(position, destination_position, 2)),
                _round(position[2]) if position else None,
                _round(_distance(row.get("eef_pos"), position, 3)),
            ]
        )
    return rows


def _goal_tuple(goal: dict[str, Any]) -> list[Any]:
    return [
        goal["predicate"],
        goal["cause"],
        goal.get("decisive_step"),
        goal.get("release_distance_m"),
        goal.get("touched"),
    ]


def build_report_data(
    traces: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    *,
    video_dir: Path | None = None,
    html_dir: Path | None = None,
    video_fps: float = DEFAULT_VIDEO_FPS,
    near_target_m: float = 0.10,
    ffmpeg: str | None = None,
) -> dict[str, Any]:
    """Build the JSON the report template renders.

    The inspector covers every failed attempt and every attempt of a flaky episode; video paths are
    written relative to ``html_dir``.
    """
    by_key = {
        (int(trace["task_id"]), int(trace["episode_index"]), int(trace.get("attempt", 0))): trace
        for trace in traces
    }
    verdicts = {
        (int(row["task_id"]), int(row["episode_index"])): row["verdict"]
        for row in summary["episode_stability"]
    }
    attributions = summary["episode_attributions"]
    attempts = 1 + max((int(row["attempt"]) for row in attributions), default=0)
    attempt_success = [0] * attempts
    all_causes: Counter = Counter()
    per_task: dict[int, Counter] = defaultdict(Counter)
    task_episodes: Counter = Counter()
    for row in attributions:
        task = int(row["task_id"])
        if row["success"]:
            attempt_success[int(row["attempt"])] += 1
        else:
            all_causes[row["cause"]] += 1
            per_task[task][row["cause"]] += 1
        if int(row["attempt"]) == 0:
            task_episodes[task] += 1
    stab_task: dict[int, Counter] = defaultdict(Counter)
    for (task, _episode), verdict in verdicts.items():
        stab_task[task][verdict] += 1
    divergence: dict[str, Counter] = {"bitwise": Counter(), "material": Counter()}
    for row in summary["episode_stability"]:
        for entry in row["divergence"]:
            for kind in divergence:
                origin = (entry[kind] or {"origin": "identical"})["origin"]
                divergence[kind][(row["verdict"], origin)] += 1

    videos = find_videos(video_dir)
    episodes = []
    for row in attributions:
        key = (int(row["task_id"]), int(row["episode_index"]), int(row["attempt"]))
        verdict = verdicts.get(key[:2])
        if row["success"] and verdict != "flaky":
            continue
        trace = by_key.get(key)
        if trace is None:
            continue
        goals = row.get("goals", [])
        focus = goals[0]["goal_index"] if goals else 0
        goal_objects = trace.get("goal_objects") or [""]
        goal_state = trace.get("goal_state", [])
        entry: dict[str, Any] = {
            "task": key[0],
            "ep": key[1],
            "att": key[2],
            "success": bool(row["success"]),
            "steps": int(row["steps"]),
            "cause": row.get("cause"),
            "goals": [_goal_tuple(goal) for goal in goals],
            "goal_state": goal_state,
            "focus": focus,
            "obj": goal_objects[focus] if focus < len(goal_objects) else "",
            "verdict": verdict,
            "series": _series(trace, focus) if goal_state else [],
        }
        video = videos.get(key)
        if video is not None:
            source = video.resolve()
            if html_dir is not None:
                source_text = Path(os.path.relpath(source, html_dir.resolve())).as_posix()
            else:
                source_text = source.as_uri()
            decisive = goals[0].get("decisive_step") if goals else None
            entry["video"] = {
                "src": source_text,
                "frames": _keyframes(ffmpeg, video, decisive, int(row["steps"]), video_fps),
            }
        episodes.append(entry)

    first = traces[0] if traces else {}
    tasks = {
        str(task): trace["task_description"]
        for (task, _episode, _attempt), trace in sorted(by_key.items(), reverse=True)
    }
    suite = str(first.get("suite", "")) or "libero"
    return {
        "meta": {
            "title": f"{suite} failure attribution",
            "runline": [
                f"suite {suite}",
                f"{summary['episodes']} episodes × {attempts} attempt{'s' if attempts > 1 else ''}",
                f"max {int(first.get('max_steps', 0))} steps",
                "trace on",
                f"{len(videos)} videos" if videos else "no videos",
            ],
            "episodes": summary["episodes"],
            "attempts": attempts,
            "max_steps": int(max((trace.get("max_steps", 0) for trace in traces), default=0))
            or max((int(trace.get("steps_taken", 0)) for trace in traces), default=1),
            "task_episodes": {str(task): count for task, count in sorted(task_episodes.items())},
            "near_target_m": near_target_m,
            "fps": video_fps,
        },
        "summary": {key: value for key, value in summary.items() if not key.startswith("episode_")},
        "all_causes": dict(all_causes),
        "per_task": {str(task): dict(counter) for task, counter in sorted(per_task.items())},
        "stab_task": {str(task): dict(counter) for task, counter in sorted(stab_task.items())},
        "bitwise": [[verdict, origin, count] for (verdict, origin), count in divergence["bitwise"].items()],
        "material": [[verdict, origin, count] for (verdict, origin), count in divergence["material"].items()],
        "attempt_success": attempt_success,
        "tasks": dict(sorted(tasks.items(), key=lambda item: int(item[0]))),
        "episodes": episodes,
    }


def render_html(data: dict[str, Any]) -> str:
    """Return the self-contained HTML report for data from :func:`build_report_data`."""
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    # Keep the JSON inside its <script> element whatever the strings contain.
    payload = payload.replace("</", "<\\/").replace("<!--", "<\\!--")
    title = html.escape(str(data.get("meta", {}).get("title", "LIBERO failure attribution")))
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    return template.replace("__TITLE__", title).replace("__DATA__", payload)


def write_report(
    path: Path,
    traces: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    *,
    video_dir: Path | None = None,
    video_fps: float = DEFAULT_VIDEO_FPS,
    near_target_m: float = 0.10,
) -> dict[str, Any]:
    """Write the HTML report to ``path`` and return the embedded data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = build_report_data(
        traces,
        summary,
        video_dir=video_dir,
        html_dir=path.parent,
        video_fps=video_fps,
        near_target_m=near_target_m,
        ffmpeg=find_ffmpeg() if video_dir is not None else None,
    )
    path.write_text(render_html(data), encoding="utf-8")
    return data
