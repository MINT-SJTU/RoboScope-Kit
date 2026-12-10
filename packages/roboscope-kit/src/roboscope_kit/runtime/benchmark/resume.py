# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""What a run directory holds, and whether a command may continue the run in it (``--resume``)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import WorkItem

MANIFEST_NAME = "manifest.json"
RESULT_NAME = "result.json"


class ResumeRefused(ValueError):
    """The run directory holds no run this command can continue."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")  # noqa: UP017 - kept explicit


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, json.JSONDecodeError) as exc:
        raise ResumeRefused(f"{path} cannot be read: {exc}") from exc
    return value if isinstance(value, dict) else None


def is_complete(output_dir: Path) -> bool:
    """A finished run: its ``result.json`` counts every episode, and no item waits or runs."""

    result = read_json(output_dir / RESULT_NAME)
    if result is None or (result.get("result") or {}).get("state") != "complete":
        return False
    queue = output_dir / "queue"
    return not any((queue / "pending").glob("*.json")) and not any((queue / "running").glob("*.json"))


def has_run_state(output_dir: Path) -> bool:
    """Whether ``output_dir`` holds a run that ``--resume`` can continue or refuse by its request."""

    manifest = read_json(output_dir / MANIFEST_NAME)
    return manifest is not None and isinstance(manifest.get("request"), dict)


def differing_fields(previous: Mapping[str, Any], current: Mapping[str, Any], prefix: str = "") -> list[str]:
    """The names of the fields that differ, descending one level into the Policy and the shard."""

    names = []
    for key in sorted(set(previous) | set(current)):
        before, after = previous.get(key), current.get(key)
        if before == after:
            continue
        if key in ("policy", "shard") and isinstance(before, Mapping) and isinstance(after, Mapping):
            names += differing_fields(before, after, f"{prefix}{key}.")
        else:
            names.append(f"{prefix}{key}")
    return names


def check_resume(
    output_dir: Path, request: Mapping[str, Any], *, allow_complete: bool = False,
) -> dict[str, Any]:
    """The manifest of the interrupted run in ``output_dir`` that ``request`` may continue.

    Refuses, naming why, a directory without a run, a run another command started, and a finished run
    (unless ``allow_complete``).
    """

    manifest = read_json(output_dir / MANIFEST_NAME)
    if manifest is None or not isinstance(manifest.get("request"), dict):
        raise ResumeRefused(
            f"--resume: {output_dir} holds no run to resume (no {MANIFEST_NAME} with the run's request); "
            "run without --resume and a new --output-dir"
        )
    differing = differing_fields(manifest["request"], request)
    if differing:
        raise ResumeRefused(
            f"--resume: this command differs from the run in {output_dir} in {', '.join(differing)}; "
            "run the run's own command with --resume, or this one with a new --output-dir"
        )
    if not allow_complete and is_complete(output_dir):
        raise ResumeRefused(f"--resume: the run in {output_dir} is already complete; its results are in "
                            f"{output_dir / RESULT_NAME}")
    return manifest


def resumed_items(manifest: Mapping[str, Any], items: list[WorkItem]) -> list[WorkItem]:
    """The run's work items, which must be the ones this command would evaluate."""

    recorded = [WorkItem.from_dict(dict(item)) for item in manifest.get("items") or ()]

    def key(item: WorkItem) -> str:
        # The run may have handed its items out longest first, numbering them in that order.
        return json.dumps({**item.to_dict(), "ordinal": None}, sort_keys=True, default=str)

    if sorted(map(key, recorded)) != sorted(map(key, items)):
        raise ResumeRefused(
            "--resume: the work items of this command differ from the run's (a changed benchmark runtime "
            "or selection); run it with a new --output-dir"
        )
    return recorded
