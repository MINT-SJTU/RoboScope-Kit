# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Frozen LIBERO-Max track specifications, manifest checks, and paired outcome aggregation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LIBERO_MAX_UPSTREAM_REPO = "https://github.com/liberomax/LIBERO-MAX"
LIBERO_MAX_UPSTREAM_COMMIT = "01625e290b1aa07511bdc820781e635e851353cc"

LIBERO_MAX_EVENTS = (
    "target_relocation",
    "receptacle_relocation",
    "camera_shift",
    "sensor_noise_onset",
    "illumination_switch",
    "visual_theme_switch",
    "distractor_burst",
    "obstacle_insertion",
)
LIBERO_MAX_BASE_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
LIBERO_MAX_SOURCES = ("plus", "pro")

LIBERO_MAX_QUERY_INTERVAL: dict[str, int] = {
    "libero_spatial": 9,
    "libero_object": 15,
    "libero_goal": 13,
    "libero_10": 11,
}
LIBERO_MAX_MAX_STEPS: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


@dataclass(frozen=True)
class LiberoMaxTrackSpec:
    name: str
    relative_path: str
    expected_cases: int
    sha256: str


LIBERO_MAX_TRACKS: dict[str, LiberoMaxTrackSpec] = {
    "max8000": LiberoMaxTrackSpec(
        name="max8000",
        relative_path="benchmark/max8000/libero_max_8000.json",
        expected_cases=8000,
        sha256="d26c38517b08709645a44b7fcf572f47eca056f7d01f1a7f5555dacf159dd1ed",
    ),
    "lite": LiberoMaxTrackSpec(
        name="lite",
        relative_path="benchmark/lite/libero_max_lite.json",
        expected_cases=800,
        sha256="0f2b7fc879e91f1ab85156f005adbb708c68966c631603f179f8153f4f2e22f7",
    ),
}


def case_source(case: Mapping[str, Any]) -> str:
    variant = case.get("substrate_variant")
    if variant is None:
        return "plus"
    if isinstance(variant, Mapping) and variant.get("benchmark") == "LIBERO-PRO":
        return "pro"
    raise ValueError(f"unknown LIBERO-Max substrate_variant: {variant!r}")


def load_track(upstream_root: Path, track: str) -> list[dict[str, Any]]:
    """Load and cryptographically verify a frozen LIBERO-Max track manifest."""

    spec = LIBERO_MAX_TRACKS.get(track)
    if spec is None:
        raise ValueError(f"unsupported LIBERO-Max track: {track!r}")
    path = upstream_root / spec.relative_path
    raw = path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != spec.sha256:
        raise ValueError(
            f"LIBERO-Max manifest SHA-256 mismatch for {path}: got {actual_sha}, expected {spec.sha256}"
        )
    payload = json.loads(raw.decode("utf-8"))
    cases = payload["cases"]
    if len(cases) != spec.expected_cases or len({c["case_id"] for c in cases}) != spec.expected_cases:
        raise ValueError(
            f"LIBERO-Max track {track!r} has invalid case coverage: {len(cases)} vs {spec.expected_cases}"
        )
    per_event = spec.expected_cases // len(LIBERO_MAX_EVENTS)
    expected_event_counts = Counter({event: per_event for event in LIBERO_MAX_EVENTS})
    actual_event_counts = Counter(c["scenario"]["change_type"] for c in cases)
    if actual_event_counts != expected_event_counts:
        raise ValueError(f"LIBERO-Max track {track!r} event quotas mismatch")
    pro_count = sum(case_source(c) == "pro" for c in cases)
    if pro_count != spec.expected_cases * 3 // 10:
        raise ValueError(f"LIBERO-Max track {track!r} source quota mismatch: {pro_count} pro cases")
    return list(cases)


def _metric_block(
    cases: int,
    base_success: int,
    dynamic_success: int,
    regressed: int,
    triggered: int,
    response_reached: int,
) -> dict[str, Any]:
    base_sr = base_success / cases if cases else 0.0
    dynamic_sr = dynamic_success / cases if cases else 0.0
    return {
        "cases": cases,
        "base_success": base_success,
        "dynamic_success": dynamic_success,
        "regressed": regressed,
        "triggered": triggered,
        "response_reached": response_reached,
        "base_sr": base_sr,
        "dynamic_sr": dynamic_sr,
        "sr_drop_pp": (dynamic_sr - base_sr) * 100.0,
        "conditional_regression_rate": (regressed / base_success) if base_success else 0.0,
        "trigger_rate": (triggered / cases) if cases else 0.0,
        "response_query_rate": (response_reached / cases) if cases else 0.0,
    }


def aggregate_paired_cells(
    cells: Mapping[tuple[str, str, str], Sequence[int]],
    *,
    formal_target: int,
) -> dict[str, Any]:
    """Compute full paired LIBERO-Max metrics from additive (source, suite, event) count cells.

    Each cell holds ``(cases, base_success, dynamic_success, regressed, triggered, response_reached)``.
    """

    tot = [0, 0, 0, 0, 0, 0]
    by_event_acc: dict[str, list[int]] = {}
    by_suite_acc: dict[str, list[int]] = {}
    by_source_acc: dict[str, list[int]] = {}

    for (src, suite, event), vals in sorted(cells.items()):
        c, b, d, reg, trig, resp = (int(v) for v in vals)
        if c < 0 or b < 0 or d < 0 or reg < 0 or trig < 0 or resp < 0:
            raise ValueError("LIBERO-Max counts must be non-negative")
        if b > c or d > c or reg > b or trig > c or resp > trig:
            raise ValueError(f"inconsistent LIBERO-Max cell counts for {(src, suite, event)}: {vals}")
        for idx, val in enumerate((c, b, d, reg, trig, resp)):
            tot[idx] += val
            by_event_acc.setdefault(event, [0, 0, 0, 0, 0, 0])[idx] += val
            by_suite_acc.setdefault(suite, [0, 0, 0, 0, 0, 0])[idx] += val
            by_source_acc.setdefault(src, [0, 0, 0, 0, 0, 0])[idx] += val

    overall = _metric_block(*tot)
    return {
        **overall,
        "formal": tot[0] == formal_target,
        "by_event": {k: _metric_block(*v) for k, v in sorted(by_event_acc.items())},
        "by_suite": {k: _metric_block(*v) for k, v in sorted(by_suite_acc.items())},
        "by_source": {k: _metric_block(*v) for k, v in sorted(by_source_acc.items())},
    }


def aggregate_paired_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    formal_target: int,
) -> dict[str, Any]:
    cells: dict[tuple[str, str, str], list[int]] = {}
    for row in rows:
        key = (str(row["source"]), str(row["task_suite_name"]), str(row["change_type"]))
        acc = cells.setdefault(key, [0, 0, 0, 0, 0, 0])
        base_ok = bool(row["control_success"])
        dyn_ok = bool(row["intervention_success"])
        trig = bool(row["trigger_reached"])
        resp = bool(row["response_query_reached"])
        acc[0] += 1
        acc[1] += int(base_ok)
        acc[2] += int(dyn_ok)
        acc[3] += int(base_ok and not dyn_ok)
        acc[4] += int(trig)
        acc[5] += int(resp)
    return aggregate_paired_cells(cells, formal_target=formal_target)


__all__ = [
    "LIBERO_MAX_BASE_SUITES",
    "LIBERO_MAX_EVENTS",
    "LIBERO_MAX_MAX_STEPS",
    "LIBERO_MAX_QUERY_INTERVAL",
    "LIBERO_MAX_SOURCES",
    "LIBERO_MAX_TRACKS",
    "LIBERO_MAX_UPSTREAM_COMMIT",
    "LIBERO_MAX_UPSTREAM_REPO",
    "LiberoMaxTrackSpec",
    "aggregate_paired_cells",
    "aggregate_paired_rows",
    "case_source",
    "load_track",
]
