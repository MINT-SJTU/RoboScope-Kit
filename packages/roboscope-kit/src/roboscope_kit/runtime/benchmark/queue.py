# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Atomic filesystem queue used by benchmark worker processes."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from .schema import WorkItem, WorkResult


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def item_filename(item: WorkItem) -> str:
    return f"item-{item.ordinal:06d}-{group_token(item.group_id)}.json"


def _path_group(path: Path) -> str:
    return path.stem.rsplit("-", 1)[1]


def group_token(group_id: str) -> str:
    return hashlib.blake2s(group_id.encode("utf-8"), digest_size=6).hexdigest()


@dataclass(frozen=True)
class ClaimedWork:
    path: Path
    item: WorkItem


class WorkQueue:
    """Durable work queue with atomic claims and idempotent completions."""

    def __init__(self, root: Path):
        self.root = root

    @property
    def pending_dir(self) -> Path:
        return self.root / "pending"

    @property
    def running_dir(self) -> Path:
        return self.root / "running"

    @property
    def completed_dir(self) -> Path:
        return self.root / "completed"

    @property
    def partial_dir(self) -> Path:
        return self.root / "partial"

    @property
    def schedule_path(self) -> Path:
        return self.root / "schedule.json"

    def initialize(self, items: list[WorkItem]) -> None:
        ordinals = [item.ordinal for item in items]
        item_ids = [item.item_id for item in items]
        if len(ordinals) != len(set(ordinals)):
            raise ValueError("work-item ordinals must be unique")
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("work-item ids must be unique")
        for directory in (self.pending_dir, self.running_dir, self.partial_dir, self.completed_dir):
            directory.mkdir(parents=True, exist_ok=True)
            for existing in directory.glob("*.json"):
                existing.unlink()
        (self.root / "start").unlink(missing_ok=True)
        (self.root / "stop").unlink(missing_ok=True)
        self.schedule_path.unlink(missing_ok=True)
        for item in items:
            atomic_json(self.pending_dir / item_filename(item), item.to_dict())

    def resume(self, *, keep_partial: bool) -> dict[str, int]:
        """Continue an interrupted run: items it left running are pending again, completed ones stay.

        ``keep_partial`` keeps the episodes an interrupted item published, for a Worker that continues
        the item after them (:meth:`kept_partial`); otherwise the item starts over. A partial result of
        an item that is pending or running is kept; one of an item that completed is redundant.
        """

        for directory in (self.pending_dir, self.running_dir, self.partial_dir, self.completed_dir):
            directory.mkdir(parents=True, exist_ok=True)
            for temporary in directory.glob("*.tmp"):
                temporary.unlink()
        (self.root / "start").unlink(missing_ok=True)
        (self.root / "stop").unlink(missing_ok=True)
        self.schedule_path.unlink(missing_ok=True)
        requeued = 0
        for claimed_path in sorted(self.running_dir.glob("worker-*-item-*.json")):
            name = claimed_path.name.split("-", 2)[2]
            if (self.completed_dir / name).exists():
                claimed_path.unlink()
                continue
            claimed_path.replace(self.pending_dir / name)
            requeued += 1
        kept = discarded = 0
        for partial_path in sorted(self.partial_dir.glob("item-*.json")):
            if keep_partial and not (self.completed_dir / partial_path.name).exists():
                kept += len(json.loads(partial_path.read_text(encoding="utf-8"))["records"])
                continue
            if not (self.completed_dir / partial_path.name).exists():
                discarded += len(json.loads(partial_path.read_text(encoding="utf-8"))["records"])
            partial_path.unlink()
        return {
            "completed_items": len(list(self.completed_dir.glob("item-*.json"))),
            "pending_items": len(list(self.pending_dir.glob("item-*.json"))),
            "requeued_items": requeued,
            "kept_partial_episodes": kept,
            "discarded_partial_episodes": discarded,
        }

    def kept_partial(self, item: WorkItem) -> WorkResult | None:
        """The episodes of ``item`` an interrupted run published, kept by :meth:`resume`."""

        path = self.partial_dir / item_filename(item)
        try:
            result = WorkResult.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return None
        self._validate_result(item, result)
        return result

    def discard_partial(self, item: WorkItem) -> None:
        (self.partial_dir / item_filename(item)).unlink(missing_ok=True)

    def start(self) -> None:
        (self.root / "start").touch()

    def request_stop(self) -> None:
        (self.root / "stop").touch()

    def update_schedule(
        self,
        *,
        active_workers: int | None = None,
        group_seconds: Mapping[str, float] | None = None,
    ) -> None:
        """Publish live worker count and measured per-episode group durations for online scheduling."""

        cur_workers, cur_groups, _ = self._read_schedule()
        workers = max(1, int(active_workers)) if active_workers is not None else cur_workers
        if group_seconds is not None:
            encoded = {
                group_token(str(group)): float(seconds)
                for group, seconds in group_seconds.items()
                if isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds > 0
            }
        else:
            encoded = cur_groups
        unmeasured: float | None = None
        if encoded:
            ordered = sorted(encoded.values())
            pos = 0.75 * (len(ordered) - 1)
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            unmeasured = ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
        atomic_json(
            self.schedule_path,
            {
                "active_workers": workers,
                "group_seconds": encoded,
                "unmeasured_seconds": unmeasured,
            },
        )

    def _read_schedule(self) -> tuple[int, dict[str, float], float | None]:
        try:
            payload = json.loads(self.schedule_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return 1, {}, None
        if not isinstance(payload, dict):
            return 1, {}, None
        raw_workers = payload.get("active_workers", 1)
        workers = int(raw_workers) if isinstance(raw_workers, int) and raw_workers >= 1 else 1
        raw_groups = payload.get("group_seconds")
        groups: dict[str, float] = {}
        if isinstance(raw_groups, dict):
            for key, value in raw_groups.items():
                if (
                    isinstance(key, str)
                    and isinstance(value, (int, float))
                    and math.isfinite(value)
                    and value > 0
                ):
                    groups[key] = float(value)
        raw_unmeasured = payload.get("unmeasured_seconds")
        unmeasured = (
            float(raw_unmeasured)
            if (
                isinstance(raw_unmeasured, (int, float))
                and math.isfinite(raw_unmeasured)
                and raw_unmeasured > 0
            )
            else None
        )
        return workers, groups, unmeasured

    def claim(
        self, worker_id: int, preferred_group: str | None = None, *, spread_groups: bool = False,
    ) -> ClaimedWork | None:
        while True:
            for pending_path in self._pending_candidates(preferred_group, spread_groups):
                claimed_path = self.running_dir / f"worker-{worker_id:03d}-{pending_path.name}"
                try:
                    pending_path.replace(claimed_path)
                except FileNotFoundError:
                    # Another Worker claimed this item. A spreading Worker chooses its group
                    # again, because that claim changed how many Workers run each group.
                    if spread_groups:
                        break
                    continue
                with contextlib.suppress(OSError):
                    os.utime(claimed_path, None)
                payload = json.loads(claimed_path.read_text(encoding="utf-8"))
                return ClaimedWork(claimed_path, WorkItem.from_dict(payload))
            else:
                return None

    def claim_batch(
        self,
        worker_id: int,
        max_items: int = 1,
        preferred_group: str | None = None,
        *,
        spread_groups: bool = False,
        align_to: int = 1,
    ) -> list[ClaimedWork]:
        """Atomically claim 1..target pending items from a single group.

        Batch size shrinks via Guided Self-Scheduling (``total_pending // (2 * active_workers)``)
        as the queue drains so idle workers automatically split and steal tail episodes.
        When the entire initial workload fits in one launch per idle worker, it is divided evenly
        across idle workers to avoid fragmenting small/medium runs into extra cold starts.
        """
        with self._claim_lock():
            return self._claim_batch_locked(
                worker_id,
                max_items=max_items,
                preferred_group=preferred_group,
                spread_groups=spread_groups,
                align_to=align_to,
            )

    @contextlib.contextmanager
    def _claim_lock(self):
        if fcntl is None:
            yield
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".claim.lock").open("a", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)

    def _claim_batch_locked(
        self,
        worker_id: int,
        max_items: int = 1,
        preferred_group: str | None = None,
        *,
        spread_groups: bool = False,
        align_to: int = 1,
    ) -> list[ClaimedWork]:

        total_pending = sum(1 for _ in self.pending_dir.glob("item-*.json"))
        if total_pending == 0:
            return []
        active_workers, _, _ = self._read_schedule()
        if max_items <= 1:
            target = 1
        elif active_workers > 1:
            # Never split below ``align_to`` (e.g. a single GPU-batched simulator step of N envs):
            # splitting a SIMD/GPU batch multiplies worker-seconds without cutting latency.
            floor = max(1, min(align_to, max_items))
            busy_workers = len({
                path.name.split("-", 2)[1]
                for path in self.running_dir.glob("worker-*-item-*.json")
            })
            idle_workers = max(1, active_workers - busy_workers)
            has_completed = any(self.completed_dir.glob("item-*.json"))
            if not has_completed and total_pending <= idle_workers * max_items:
                # When the entire initial workload fits in a single launch per idle worker,
                # divide it evenly across idle workers instead of fragmenting into extra cold starts.
                raw = min(max_items, max(floor, math.ceil(total_pending / idle_workers)))
            else:
                raw = min(max_items, max(floor, total_pending // (2 * active_workers)))
            target = max(floor, (raw // align_to) * align_to) if align_to > 1 else raw
        else:
            target = max_items
        first = self.claim(worker_id, preferred_group, spread_groups=spread_groups)
        if first is None:
            return []
        claimed = [first]
        if target <= 1:
            return claimed
        token = group_token(first.item.group_id)
        for pending_path in sorted(self.pending_dir.glob(f"item-*-{token}.json")):
            if len(claimed) >= target:
                break
            claimed_path = self.running_dir / f"worker-{worker_id:03d}-{pending_path.name}"
            try:
                pending_path.replace(claimed_path)
            except FileNotFoundError:
                continue
            with contextlib.suppress(OSError):
                os.utime(claimed_path, None)
            payload = json.loads(claimed_path.read_text(encoding="utf-8"))
            claimed.append(ClaimedWork(claimed_path, WorkItem.from_dict(payload)))
        return claimed

    def complete(self, claimed: ClaimedWork, result: WorkResult) -> None:
        self._validate_result(claimed.item, result)
        # An episode the benchmark's evaluator excluded accounts for itself without a record.
        if len(result.records) + len(result.excluded) != claimed.item.expected_results:
            raise ValueError(
                f"work item {claimed.item.item_id} expected {claimed.item.expected_results} "
                f"records, received {len(result.records)}"
                + (f" and {len(result.excluded)} excluded episodes" if result.excluded else "")
            )
        completed_path = self.completed_dir / item_filename(claimed.item)
        if completed_path.exists():
            existing = WorkResult.from_dict(json.loads(completed_path.read_text(encoding="utf-8")))
            if existing != result:
                raise RuntimeError(f"conflicting completion for {claimed.item.item_id}")
        else:
            atomic_json(completed_path, result.to_dict())
        (self.partial_dir / item_filename(claimed.item)).unlink(missing_ok=True)
        claimed.path.unlink(missing_ok=True)

    def publish_partial(self, item: WorkItem, result: WorkResult) -> None:
        self._validate_result(item, result)
        if result.excluded or not 0 < len(result.records) <= item.expected_results:
            raise ValueError(
                f"partial work result for {item.item_id} must contain between 1 and "
                f"{item.expected_results} records"
            )
        partial_path = self.partial_dir / item_filename(item)
        if partial_path.exists():
            existing = WorkResult.from_dict(json.loads(partial_path.read_text(encoding="utf-8")))
            existing_count = len(existing.records)
            if existing.records != result.records[:existing_count]:
                raise RuntimeError(f"partial work result for {item.item_id} is not append-only")
            if existing.records == result.records:
                return
        atomic_json(partial_path, result.to_dict())

    def requeue_worker(self, worker_id: int) -> int:
        count = 0
        pattern = f"worker-{worker_id:03d}-item-*.json"
        for claimed_path in sorted(self.running_dir.glob(pattern)):
            payload = json.loads(claimed_path.read_text(encoding="utf-8"))
            item = WorkItem.from_dict(payload)
            if (self.completed_dir / item_filename(item)).exists():
                (self.partial_dir / item_filename(item)).unlink(missing_ok=True)
                claimed_path.unlink()
                continue
            (self.partial_dir / item_filename(item)).unlink(missing_ok=True)
            claimed_path.replace(self.pending_dir / item_filename(item))
            count += 1
        return count

    def completed_results(self) -> list[WorkResult]:
        paths = sorted(self.completed_dir.glob("item-*.json"))
        return [WorkResult.from_dict(json.loads(path.read_text(encoding="utf-8"))) for path in paths]

    def observe(self) -> tuple[list[WorkResult], set[str]]:
        """Return the observable results and the ids of completed items, from one scan."""

        completed = {path.name for path in self.completed_dir.glob("item-*.json")}
        names = completed | {path.name for path in self.partial_dir.glob("item-*.json")}
        results: list[WorkResult] = []
        completed_ids: set[str] = set()
        for name in sorted(names):
            result = self._observable_result(name)
            if result is None:
                continue
            results.append(result)
            if name in completed:
                completed_ids.add(result.item_id)
        return results, completed_ids

    def observable_results(self) -> list[WorkResult]:
        return self.observe()[0]

    def is_drained(self) -> bool:
        return not any(self.pending_dir.glob("*.json")) and not any(self.running_dir.glob("*.json"))

    def _pending_candidates(self, preferred_group: str | None, spread_groups: bool = False) -> list[Path]:
        paths = sorted(self.pending_dir.glob("item-*.json"))
        if preferred_group is not None:
            preferred = sorted(self.pending_dir.glob(f"item-*-{group_token(preferred_group)}.json"))
            if preferred:
                return preferred
        _, group_seconds, unmeasured_seconds = self._read_schedule()
        if not spread_groups and not group_seconds:
            return paths
        pending: dict[str, list[Path]] = {}
        for path in paths:
            pending.setdefault(_path_group(path), []).append(path)
        running_workers: dict[str, set[str]] = {}
        running_age: dict[str, float] = {}
        now = time.time()
        if spread_groups:
            for path in self.running_dir.glob("worker-*-item-*.json"):
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    continue
                token = _path_group(path)
                parts = path.name.split("-", 2)
                worker_key = parts[1] if len(parts) >= 2 else path.name
                running_workers.setdefault(token, set()).add(worker_key)
                age = max(0.0, now - mtime)
                if age > running_age.get(token, 0.0):
                    running_age[token] = age
        running = {token: len(workers) for token, workers in running_workers.items()}
        if group_seconds:
            fallback = unmeasured_seconds if unmeasured_seconds is not None else max(group_seconds.values())
            if spread_groups:
                # Online LPT + live running-age straggler stealing: measured groups use their
                # per-episode duration; unmeasured groups use max(p75, live_age) so slow
                # in-flight groups are stolen before their first batch even finishes.
                def _est(token: str) -> float:
                    if token in group_seconds:
                        return group_seconds[token]
                    return max(fallback, running_age.get(token, 0.0))

                groups = sorted(
                    pending,
                    key=lambda token: (
                        -(_est(token) / (running.get(token, 0) + 1)),
                        -len(pending[token]),
                        pending[token][0].name,
                    ),
                )
            else:
                groups = sorted(
                    pending,
                    key=lambda token: (-group_seconds.get(token, fallback), pending[token][0].name),
                )
        else:
            # Start the group with the most pending items per Worker already on it, so Workers
            # that pay for every group change spread over groups instead of moving together.
            groups = sorted(pending, key=lambda token: -len(pending[token]) / (running.get(token, 0) + 1))
        return [path for token in groups for path in pending[token]]

    @staticmethod
    def _validate_result(item: WorkItem, result: WorkResult) -> None:
        if result.item_id != item.item_id:
            raise ValueError("work result item_id does not match the claimed item")
        if result.group_id != item.group_id:
            raise ValueError("work result group_id does not match the claimed item")

    def _observable_result(self, name: str) -> WorkResult | None:
        for path in (self.completed_dir / name, self.partial_dir / name, self.completed_dir / name):
            try:
                return WorkResult.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except FileNotFoundError:
                continue
        return None
