# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Frozen LIBERO-Max track specifications, manifest checks, and paired outcome aggregation."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LIBERO_MAX_UPSTREAM_REPO = "https://github.com/liberomax/LIBERO-MAX"
LIBERO_MAX_UPSTREAM_COMMIT = "01625e290b1aa07511bdc820781e635e851353cc"

# SHA-256 of benchmarks/libero_max/upstream-files.sha256, the per-file SHA-256 list of every upstream file
# the evaluation runs or depends on at LIBERO_MAX_UPSTREAM_COMMIT: both frozen track manifests and their
# release metadata (including pro_source_lock.json), the JSON schemas, the libero_max package the Worker
# imports, the LIBERO source overlay, the PRO substrate setup script, and the pair classifier and validity
# rules of the official aggregator. The build, `roboscope check` and every Worker verify the tree against it.
LIBERO_MAX_UPSTREAM_CHECKSUMS = "upstream-files.sha256"
LIBERO_MAX_UPSTREAM_CHECKSUMS_SHA256 = "14d27e50425c2ddcc8b8a35824fe1b0fd81c8a2d4bbf40c5e7f8dc34f24061a8"
LIBERO_MAX_UPSTREAM_CHECKSUMS_FILES = 29
LIBERO_MAX_CHECKED_TREES = ("benchmark", "schemas", "scripts/libero_source_overlay", "src/libero_max")

# Substrate source revisions the upstream release gate was run on: LIBERO-plus from
# docs/RUNTIME_INTEGRATION.md, and LIBERO-PRO from benchmark/max8000/pro_source_lock.json
# (`pro_runtime_revision_tested`, branch codex/pr1-bddl-robustness; covered by the checksum list above).
LIBERO_MAX_SUBSTRATE_REVISIONS: dict[str, str] = {
    "plus": "4976dc30028e805ff8094b55501d532c48fec182",
    "pro": "2b910b5b5f53016bef9907632f6f840f1ce2229c",
}

# LIBERO-PRO task files: every BDDL and initial-state file that scripts/setup_libero_pro_substrate.py
# downloads from the Hugging Face dataset (bddl_files/** and init_files/** at the pinned revision),
# listed with SHA-256 in benchmarks/libero_max/pro-files.sha256; the list itself has the SHA-256 below.
LIBERO_MAX_PRO_DATASET = "zhouxueyang/LIBERO-Pro"
LIBERO_MAX_PRO_DATASET_REVISION = "c86fc3b8293185a6f373677018ff3e37f8391602"
LIBERO_MAX_PRO_CHECKSUMS = "pro-files.sha256"
LIBERO_MAX_PRO_CHECKSUMS_SHA256 = "d2d0edf7aaa198435a6b758bc970393e62e2144613d404e688a264c99f9dcf2d"
LIBERO_MAX_PRO_CHECKSUMS_FILES = 670
LIBERO_MAX_PRO_CHECKED_TREES = ("bddl_files", "init_files")

# Episode constants of the upstream persistent shard runners (scripts/run_*_persistent_shard.py): MAX_STEPS
# policy steps per base suite after `warmup_steps` dummy steps, and the frozen manifests'
# `protocol.query_interval`, the default open-loop length (runners take the model's native length instead).
LIBERO_MAX_WARMUP_STEPS = 10
LIBERO_MAX_DEFAULT_QUERY_INTERVAL = 16
LIBERO_MAX_DUMMY_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)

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


_CHECKSUM_LINE = re.compile(r"^([0-9a-f]{64})  ([^\n]+)$")


def parse_upstream_checksums(text: str) -> dict[str, str]:
    """Parse a sorted ``sha256sum`` listing into ``{relative_path: sha256}``, rejecting anything ambiguous."""

    entries: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        match = _CHECKSUM_LINE.match(line)
        if match is None:
            raise ValueError(f"malformed LIBERO-Max checksum line {number}: {line!r}")
        digest, relative = match.groups()
        if relative.startswith("/") or ".." in Path(relative).parts or relative in entries:
            raise ValueError(f"invalid or duplicate LIBERO-Max checksum path: {relative!r}")
        entries[relative] = digest
    if list(entries) != sorted(entries):
        raise ValueError("LIBERO-Max checksum list must be sorted by path")
    return entries


def verify_checksum_tree(
    root: Path,
    checksums_path: Path,
    *,
    expected_sha256: str,
    expected_files: int,
    checked_trees: Sequence[str],
    label: str,
) -> int:
    """Check every listed file byte for byte; return the number of files verified.

    The checksum list itself must hash to ``expected_sha256``. Every listed file must match its SHA-256, and
    ``checked_trees`` below ``root`` must hold no file the list does not name.
    """

    raw = checksums_path.read_bytes()
    actual_list_sha = hashlib.sha256(raw).hexdigest()
    if actual_list_sha != expected_sha256:
        raise RuntimeError(f"{checksums_path} has SHA-256 {actual_list_sha}, expected {expected_sha256}")
    entries = parse_upstream_checksums(raw.decode("utf-8"))
    if len(entries) != expected_files:
        raise RuntimeError(f"{checksums_path} lists {len(entries)} files, expected {expected_files}")
    drifted: list[str] = []
    for relative, expected in entries.items():
        path = root / relative
        if not path.is_file() or path.is_symlink():
            drifted.append(f"{relative} (missing)")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            drifted.append(relative)
    for tree in checked_trees:
        for path in sorted((root / tree).rglob("*")):
            if "__pycache__" in path.parts or path.is_dir():
                continue
            relative = path.relative_to(root).as_posix()
            if relative not in entries:
                drifted.append(f"{relative} (not in the pinned list)")
    if drifted:
        shown = ", ".join(drifted[:10]) + (f" and {len(drifted) - 10} more" if len(drifted) > 10 else "")
        raise RuntimeError(f"{label} files drifted from their pinned SHA-256: {shown}")
    return len(entries)


def verify_upstream_tree(upstream_root: Path, checksums_path: Path) -> int:
    """Check the pinned LIBERO-MAX files at LIBERO_MAX_UPSTREAM_COMMIT."""

    return verify_checksum_tree(
        upstream_root,
        checksums_path,
        expected_sha256=LIBERO_MAX_UPSTREAM_CHECKSUMS_SHA256,
        expected_files=LIBERO_MAX_UPSTREAM_CHECKSUMS_FILES,
        checked_trees=LIBERO_MAX_CHECKED_TREES,
        label=f"LIBERO-MAX {LIBERO_MAX_UPSTREAM_COMMIT[:8]}",
    )


def verify_pro_dataset(data_root: Path, checksums_path: Path) -> int:
    """Check the LIBERO-PRO BDDL and initial-state files at LIBERO_MAX_PRO_DATASET_REVISION."""

    return verify_checksum_tree(
        data_root,
        checksums_path,
        expected_sha256=LIBERO_MAX_PRO_CHECKSUMS_SHA256,
        expected_files=LIBERO_MAX_PRO_CHECKSUMS_FILES,
        checked_trees=LIBERO_MAX_PRO_CHECKED_TREES,
        label=f"LIBERO-PRO dataset {LIBERO_MAX_PRO_DATASET_REVISION[:8]}",
    )


def verify_substrate_revisions(roots: Mapping[str, Path]) -> dict[str, str]:
    """Require each substrate checkout to sit at the revision the upstream release gate was run on."""

    found: dict[str, str] = {}
    for source, root in roots.items():
        expected = LIBERO_MAX_SUBSTRATE_REVISIONS[source]
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        actual = result.stdout.strip()
        if result.returncode != 0 or actual != expected:
            raise RuntimeError(
                f"LIBERO-Max {source} substrate {root} is at {actual or 'an unknown revision'}, expected "
                f"{expected}, the revision LIBERO-MAX {LIBERO_MAX_UPSTREAM_COMMIT[:8]} was released with"
            )
        found[source] = actual
    return found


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
        if (
            src not in LIBERO_MAX_SOURCES
            or suite not in LIBERO_MAX_BASE_SUITES
            or event not in LIBERO_MAX_EVENTS
        ):
            raise ValueError(f"out-of-protocol LIBERO-Max cell dimensions: {(src, suite, event)!r}")
        c, b, d, reg, trig, resp = (int(v) for v in vals)
        if c < 0 or b < 0 or d < 0 or reg < 0 or trig < 0 or resp < 0:
            raise ValueError("LIBERO-Max counts must be non-negative")
        if (
            b > c
            or d > c
            or reg < max(0, b - d)
            or reg > min(b, c - d)
            or trig > c
            or resp > trig
        ):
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
    "LIBERO_MAX_CHECKED_TREES",
    "LIBERO_MAX_DEFAULT_QUERY_INTERVAL",
    "LIBERO_MAX_DUMMY_ACTION",
    "LIBERO_MAX_EVENTS",
    "LIBERO_MAX_MAX_STEPS",
    "LIBERO_MAX_PRO_CHECKED_TREES",
    "LIBERO_MAX_PRO_CHECKSUMS",
    "LIBERO_MAX_PRO_CHECKSUMS_FILES",
    "LIBERO_MAX_PRO_CHECKSUMS_SHA256",
    "LIBERO_MAX_PRO_DATASET",
    "LIBERO_MAX_PRO_DATASET_REVISION",
    "LIBERO_MAX_SOURCES",
    "LIBERO_MAX_SUBSTRATE_REVISIONS",
    "LIBERO_MAX_TRACKS",
    "LIBERO_MAX_UPSTREAM_CHECKSUMS",
    "LIBERO_MAX_UPSTREAM_CHECKSUMS_FILES",
    "LIBERO_MAX_UPSTREAM_CHECKSUMS_SHA256",
    "LIBERO_MAX_UPSTREAM_COMMIT",
    "LIBERO_MAX_UPSTREAM_REPO",
    "LIBERO_MAX_WARMUP_STEPS",
    "LiberoMaxTrackSpec",
    "aggregate_paired_cells",
    "aggregate_paired_rows",
    "case_source",
    "load_track",
    "parse_upstream_checksums",
    "verify_checksum_tree",
    "verify_pro_dataset",
    "verify_substrate_revisions",
    "verify_upstream_tree",
]
