# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Worker-side loop for adapting arbitrary evaluation scripts."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path

from .queue import WorkQueue, atomic_json
from .schema import WorkItem, WorkResult


class WorkerLoop:
    """Claim SDK work items and invoke user evaluation code for each item."""

    def __init__(
        self,
        *,
        worker_id: int,
        queue_dir: Path,
        state_dir: Path,
        poll_interval_s: float = 0.05,
        recycle_after_records: int | None = None,
        recycle_on_context_change: bool = False,
        prefer_previous_group: bool = True,
    ) -> None:
        if worker_id < 0:
            raise ValueError("worker_id must be non-negative")
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive")
        if recycle_after_records is not None and recycle_after_records <= 0:
            raise ValueError("recycle_after_records must be positive")
        self.worker_id = worker_id
        self.queue = WorkQueue(queue_dir)
        self.state_dir = state_dir
        self.poll_interval_s = poll_interval_s
        self.recycle_after_records = recycle_after_records
        self.recycle_on_context_change = recycle_on_context_change
        self.prefer_previous_group = prefer_previous_group
        self.state_path = state_dir / f"worker-{worker_id:03d}.json"

    def run(self, evaluate: Callable[[WorkItem], WorkResult]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._write_state("ready")
        self._wait_for_start()
        preferred_group: str | None = None
        preferred_width: int | None = None
        completed_records = 0
        while True:
            # A Worker recycled on every group change spreads over groups instead of following
            # the others into the next one.
            claimed = self.queue.claim(
                self.worker_id, preferred_group if self.prefer_previous_group else None,
                spread_groups=self.recycle_on_context_change,
            )
            if claimed is None:
                if (self.queue.root / "stop").exists():
                    return
                time.sleep(self.poll_interval_s)
                continue
            if (self.recycle_on_context_change and preferred_group is not None
                    and (claimed.item.group_id != preferred_group
                         or claimed.item.expected_results != preferred_width)):
                # The orchestrator requeues this unevaluated claim when recycling.
                self._write_state("recycling", completed_records=completed_records)
                return
            self._write_state("running", item_id=claimed.item.item_id)
            result = evaluate(claimed.item)
            if result.worker_id != self.worker_id:
                raise ValueError("evaluate returned a result for a different worker")
            self.queue.complete(claimed, result)
            completed_records += len(result.records)
            preferred_group = claimed.item.group_id
            preferred_width = claimed.item.expected_results
            self._write_state("idle", completed_item_id=claimed.item.item_id)
            if self.recycle_after_records is not None and completed_records >= self.recycle_after_records:
                self._write_state("recycling", completed_records=completed_records)
                return

    def run_batch(
        self,
        evaluate_batch: Callable[[Sequence[WorkItem]], Sequence[WorkResult]],
        *,
        max_batch_size: int = 1,
        align_to: int = 1,
        spread_groups: bool = False,
    ) -> None:
        """Claim coalesced single-group batches with adaptive tail splitting and complete each item."""

        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._write_state("ready")
        self._wait_for_start()
        preferred_group: str | None = None
        preferred_width: int | None = None
        completed_records = 0
        while True:
            claimed = self.queue.claim_batch(
                self.worker_id,
                max_items=max_batch_size,
                preferred_group=preferred_group if self.prefer_previous_group else None,
                spread_groups=spread_groups or self.recycle_on_context_change,
                align_to=align_to,
            )
            if not claimed:
                if (self.queue.root / "stop").exists():
                    return
                time.sleep(self.poll_interval_s)
                continue
            if (
                self.recycle_on_context_change
                and preferred_group is not None
                and (
                    claimed[0].item.group_id != preferred_group
                    or sum(work.item.expected_results for work in claimed) != preferred_width
                )
            ):
                # The orchestrator requeues this unevaluated batch claim when recycling.
                self._write_state("recycling", completed_records=completed_records)
                return
            self._write_state("running", item_id=claimed[0].item.item_id)
            results = list(evaluate_batch([work.item for work in claimed]))
            if len(results) != len(claimed):
                raise ValueError(
                    f"evaluate_batch returned {len(results)} results for {len(claimed)} claimed items"
                )
            by_id = {result.item_id: result for result in results}
            for work in claimed:
                result = by_id.get(work.item.item_id)
                if result is None:
                    raise ValueError(f"evaluate_batch omitted result for {work.item.item_id}")
                if result.worker_id != self.worker_id:
                    raise ValueError("evaluate_batch returned a result for a different worker")
                self.queue.complete(work, result)
                completed_records += len(result.records)
            preferred_group = claimed[-1].item.group_id
            preferred_width = sum(work.item.expected_results for work in claimed)
            self._write_state("idle", completed_item_id=claimed[-1].item.item_id)
            if self.recycle_after_records is not None and completed_records >= self.recycle_after_records:
                self._write_state("recycling", completed_records=completed_records)
                return

    def _wait_for_start(self) -> None:
        while not (self.queue.root / "start").exists():
            time.sleep(self.poll_interval_s)

    def _write_state(self, state: str, **values: object) -> None:
        atomic_json(
            self.state_path,
            {
                "state": state,
                "worker_id": self.worker_id,
                "heartbeat_unix_ns": time.time_ns(),
                **values,
            },
        )
