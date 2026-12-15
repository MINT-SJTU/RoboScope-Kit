"""Work-queue claim order and out-of-memory handling for Workers that recycle."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from roboscope_kit.runtime.benchmark import orchestrator
from roboscope_kit.runtime.benchmark.adapters import ProcessSpec
from roboscope_kit.runtime.benchmark.orchestrator import ParallelBenchmarkRuntime, RuntimeConfig
from roboscope_kit.runtime.benchmark.processes import ManagedProcess, ProcessFailureKind
from roboscope_kit.runtime.benchmark.queue import WorkQueue
from roboscope_kit.runtime.benchmark.schema import WorkItem


def _queue(tmp_path: Path, groups: int = 3, items_per_group: int = 2) -> WorkQueue:
    queue = WorkQueue(tmp_path / "queue")
    queue.initialize(
        [
            WorkItem(
                ordinal=group * items_per_group + index,
                item_id=f"g{group}-{index}",
                group_id=f"g{group}",
                payload={},
            )
            for group in range(groups)
            for index in range(items_per_group)
        ]
    )
    return queue


def _claimed_group(queue: WorkQueue, worker_id: int, **kwargs) -> str:
    claimed = queue.claim(worker_id, **kwargs)
    assert claimed is not None
    return claimed.item.group_id


def test_claim_keeps_ordinal_order_without_spreading(tmp_path: Path) -> None:
    queue = _queue(tmp_path)

    claimed = [queue.claim(worker_id) for worker_id in range(6)]

    assert [work.item.ordinal for work in claimed if work is not None] == [0, 1, 2, 3, 4, 5]
    assert queue.claim(6) is None


def test_spreading_workers_start_on_different_groups(tmp_path: Path) -> None:
    queue = _queue(tmp_path)

    groups = [_claimed_group(queue, worker_id, spread_groups=True) for worker_id in range(3)]

    assert sorted(groups) == ["g0", "g1", "g2"]


def test_spreading_worker_keeps_its_preferred_group(tmp_path: Path) -> None:
    queue = _queue(tmp_path, items_per_group=3)
    assert _claimed_group(queue, 0, spread_groups=True) == "g0"

    assert _claimed_group(queue, 0, preferred_group="g0", spread_groups=True) == "g0"


def test_spreading_worker_that_loses_a_claim_chooses_its_group_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    # Worker 1 lists the candidates before worker 0 claims, as when Workers start together.
    stale = queue._pending_candidates(None, True)
    assert _claimed_group(queue, 0, spread_groups=True) == "g0"
    current = queue._pending_candidates
    listings = iter([stale])
    monkeypatch.setattr(
        queue, "_pending_candidates", lambda *args: next(listings, None) or current(*args)
    )

    assert _claimed_group(queue, 1, spread_groups=True) == "g1"


def _managed(tmp_path: Path, log: str) -> ManagedProcess:
    log_path = tmp_path / "worker.log"
    log_path.write_text(log, encoding="utf-8")
    return ManagedProcess(
        process=SimpleNamespace(returncode=1, poll=lambda: 1),
        log_file=io.StringIO(),
        log_path=log_path,
        spec=ProcessSpec(command=("unused",)),
    )


@pytest.mark.parametrize(
    "line",
    [
        "[2026-11-13 10:00:00.000] [SAPIEN] [critical] /physx/gpucommon/src/PxgCudaMemoryAllocator.cpp",
        "[SAPIEN] [critical] /physx/gpucommon/src/PxgCudaMemoryAllocator.cpp:112 allocation failed",
        "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate`",
        "RuntimeError: CUSOLVER_STATUS_INTERNAL_ERROR, when calling `cusolverDnCreate(handle)`",
    ],
)
def test_gpu_allocation_failures_are_out_of_memory(tmp_path: Path, line: str) -> None:
    log = f"Traceback (most recent call last):\n{line}\nCUDA error: an illegal memory access\n"

    assert _managed(tmp_path, log).failure_kind() == ProcessFailureKind.OOM


@pytest.mark.parametrize(
    "line",
    [
        "[SAPIEN] [warning] PxgCudaMemoryAllocator.cpp is slow",
        "RuntimeError: CUSOLVER_STATUS_INTERNAL_ERROR when calling `cusolverDnSgetrf`",
    ],
)
def test_other_gpu_errors_are_not_out_of_memory(tmp_path: Path, line: str) -> None:
    assert _managed(tmp_path, f"{line}\n").failure_kind() == ProcessFailureKind.OTHER


class _Worker:
    def __init__(self, returncode: int | None) -> None:
        self.process = SimpleNamespace(returncode=returncode, poll=lambda: returncode)

    def stop(self) -> None:
        return None


def test_oom_scale_down_does_not_fail_a_worker_that_recycled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(orchestrator, "OOM_RESTART_DELAY_S", 0.0)
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.config = RuntimeConfig(output_dir=tmp_path, gpu_devices=("0",), replicas=1, concurrency=3)
    runtime.benchmark = SimpleNamespace()
    failed, recycled, running = _Worker(1), _Worker(0), _Worker(None)
    runtime.workers = {0: failed, 1: recycled, 2: running}
    runtime.worker_contexts = {worker_id: SimpleNamespace(gpu_slot=0) for worker_id in range(3)}
    runtime.worker_start_order = {0: 0, 1: 1, 2: 2}
    runtime.state_dir = tmp_path / "state"
    runtime.state_dir.mkdir()
    (runtime.state_dir / "worker-001.json").write_text(json.dumps({"state": "recycling"}), encoding="utf-8")
    runtime.queue = SimpleNamespace(requeue_worker=lambda worker_id: 0)
    runtime.failure_events = []
    started: list[int] = []
    runtime._start_worker = started.append
    runtime._worker_failure_payload = lambda worker_id, managed: {"worker_id": worker_id}

    runtime._handle_gpu_oom(0, [(0, failed)], tmp_path / "events.jsonl")

    event = runtime.failure_events[-1]
    assert event["type"] == "worker-oom-scale-down"
    assert event["failed_worker_ids"] == [0]
    assert event["retired_worker_id"] == 2
    assert started == [0]
    assert 1 in runtime.workers


@pytest.mark.parametrize("declared", [True, False])
def test_cuda_mps_attaches_only_the_workers_of_a_benchmark_that_declares_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declared: bool
) -> None:
    calls: list[str] = []

    class Session:
        simulator_workers = False

        def client_env(self, gpu_slot: int) -> dict[str, str]:
            return {"CUDA_MPS_PIPE_DIRECTORY": "/tmp/mps", "CUDA_VISIBLE_DEVICES": str(gpu_slot)}

        def terminate_clients(self, process_group: int) -> None:
            calls.append(f"terminate {process_group}")

    class Worker:
        process = SimpleNamespace(pid=42)

        def stop(self) -> None:
            calls.append("stop")

    session, specs = Session(), []
    monkeypatch.setattr(orchestrator, "start_process", lambda spec, *_: specs.append(spec) or Worker())
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.config = RuntimeConfig(output_dir=tmp_path, gpu_devices=("3", "5"), replicas=1, concurrency=2)
    runtime.benchmark = SimpleNamespace(
        simulator_cuda_mps=declared,
        worker_process=lambda context: ProcessSpec(
            ("worker",), env={"CUDA_VISIBLE_DEVICES": context.gpu_device}
        ),
    )
    runtime.server_pool = SimpleNamespace(cuda_mps=session)
    runtime.state_dir = tmp_path / "state"
    runtime.workers, runtime.worker_attempts, runtime.worker_start_order = {}, orchestrator.Counter(), {}
    runtime.next_worker_start_order = 0
    runtime.worker_contexts = {0: SimpleNamespace(gpu_slot=1, gpu_device="5")}

    runtime._start_worker(0)
    runtime._stop_workers()

    # Under MPS a simulator selects its GPU by its slot among the session's devices.
    assert specs[0].env == (
        {"CUDA_MPS_PIPE_DIRECTORY": "/tmp/mps", "CUDA_VISIBLE_DEVICES": "1"} if declared
        else {"CUDA_VISIBLE_DEVICES": "5"}
    )
    assert session.simulator_workers is declared
    assert calls == (["terminate 42", "stop"] if declared else ["stop"])


def test_an_item_accounts_for_its_episodes_with_records_or_declared_exclusions(tmp_path: Path) -> None:
    from roboscope_kit.runtime.benchmark.orchestrator import aggregate_standard_results
    from roboscope_kit.runtime.benchmark.schema import (
        EvaluationRecord,
        WorkResult,
        validate_terminal_accounting,
    )

    queue = WorkQueue(tmp_path / "queue")
    queue.initialize([WorkItem(ordinal=0, item_id="i", group_id="g", payload={}, expected_results=3)])
    claimed = queue.claim(0)
    assert claimed is not None
    records = tuple(
        EvaluationRecord(record_id=f"r{index}", success=index == 0, steps=1, elapsed_s=1.0)
        for index in range(2)
    )
    short = WorkResult(item_id="i", group_id="g", worker_id=0, records=records)
    with pytest.raises(ValueError, match="expected 3 records, received 2"):
        queue.complete(claimed, short)

    excluded = WorkResult(
        item_id="i", group_id="g", worker_id=0, records=records,
        excluded=({"record_id": "r2", "reason": "not_evaluated_by_robodojo"},),
    )
    queue.complete(claimed, excluded)

    results = queue.completed_results()
    assert results == [excluded]
    validate_terminal_accounting(results, 3)
    standard = aggregate_standard_results(results, 3)
    assert (standard["state"], standard["episodes"], standard["excluded_episodes"]) == ("complete", 2, 1)
    assert standard["success_rate"] == 0.5


def test_online_lpt_schedule_prioritizes_slowest_and_unmeasured_groups(tmp_path: Path) -> None:
    queue = _queue(tmp_path, groups=4, items_per_group=2)
    # g0 is fast (10s), g1 is medium (30s), g2 is slow (120s), g3 is unmeasured (falls back to p75).
    queue.update_schedule(active_workers=2, group_seconds={"g0": 10.0, "g1": 30.0, "g2": 120.0})

    order = [_claimed_group(queue, worker_id) for worker_id in range(8)]
    # Slowest measured group (g2) first, then unmeasured (g3, at p75 >= g1), then g1, then g0.
    assert order[:2] == ["g2", "g2"]
    assert order[2:4] == ["g3", "g3"]
    assert order[4:6] == ["g1", "g1"]
    assert order[6:8] == ["g0", "g0"]


def test_claim_batch_coalesces_group_and_shrinks_at_tail_guided_self_scheduling(tmp_path: Path) -> None:
    # 6 groups x 12 items = 72 items with active_workers=3, max_items=6, align_to=3.
    queue = _queue(tmp_path, groups=6, items_per_group=12)
    queue.update_schedule(active_workers=3)

    # Bulk phase (72 // 6 = 12 -> capped at max_items=6): claims full 6-item (2x3) batch.
    first = queue.claim_batch(0, max_items=6, spread_groups=True, align_to=3)
    assert len(first) == 6
    assert len({w.item.group_id for w in first}) == 1

    # Mid-tail (pending < 36 -> shrinks from 6 down to align_to=3, never breaking N=3 GPU batch).
    while sum(1 for _ in queue.pending_dir.glob("item-*.json")) >= 36:
        queue.claim_batch(1, max_items=6, spread_groups=True, align_to=3)
    tail = queue.claim_batch(2, max_items=6, spread_groups=True, align_to=3)
    assert len(tail) == 3

    # With align_to=1 (single-env mode), shrinks all the way down to 1 at the tail.
    while sum(1 for _ in queue.pending_dir.glob("item-*.json")) >= 12:
        queue.claim_batch(1, max_items=6, spread_groups=True, align_to=1)
    single = queue.claim_batch(2, max_items=6, spread_groups=True, align_to=1)
    assert len(single) == 1


def test_online_lpt_steals_slow_in_flight_group_by_live_running_age(tmp_path: Path) -> None:
    import os

    queue = _queue(tmp_path, groups=3, items_per_group=3)
    # g0 is measured fast (20s), g1 is unmeasured (p75=20s), g2 is running and already 180s old!
    queue.update_schedule(active_workers=2, group_seconds={"g0": 20.0})
    in_flight = queue.claim(0, preferred_group="g2")
    assert in_flight is not None
    old_ts = os.path.getmtime(in_flight.path) - 180.0
    os.utime(in_flight.path, (old_ts, old_ts))

    # Even before g2 completes its first item, worker 1 steals g2 because 180 / (1 + 1) = 90 > 20!
    stolen = queue.claim_batch(1, max_items=1, spread_groups=True)
    assert stolen[0].item.group_id == "g2"


def test_online_lpt_work_stealing_spreads_and_steals_slow_group(tmp_path: Path) -> None:
    queue = _queue(tmp_path, groups=3, items_per_group=3)
    # g2 is 10x slower than g0/g1: once worker 0 takes 1 item of g2, worker 1 should steal from g2 too
    # because 200 / (1 + 1) = 100 > 20 / (0 + 1).
    queue.update_schedule(active_workers=2, group_seconds={"g0": 20.0, "g1": 20.0, "g2": 200.0})

    first = queue.claim_batch(0, max_items=1, spread_groups=True)
    second = queue.claim_batch(1, max_items=1, spread_groups=True)
    assert [first[0].item.group_id, second[0].item.group_id] == ["g2", "g2"]


def test_claim_and_claim_batch_refresh_running_file_mtime(tmp_path: Path) -> None:
    import os
    import time

    queue = _queue(tmp_path, groups=2, items_per_group=3)
    old_ts = time.time() - 600.0
    for path in queue.pending_dir.glob("item-*.json"):
        os.utime(path, (old_ts, old_ts))

    before = time.time() - 5.0
    single = queue.claim(0)
    assert single is not None
    assert single.path.stat().st_mtime >= before

    batch = queue.claim_batch(1, max_items=2)
    assert len(batch) == 2
    assert all(work.path.stat().st_mtime >= before for work in batch)


def test_spread_groups_counts_distinct_workers_not_batched_items(tmp_path: Path) -> None:
    queue = _queue(tmp_path, groups=3, items_per_group=12)
    # Worker 0 claims a 6-item batch of g2 (200s); g0/g1 are 50s.
    # Counting distinct workers gives 200 / (1 + 1) = 100 > 50, so worker 1 still steals g2.
    queue.update_schedule(active_workers=2, group_seconds={"g0": 50.0, "g1": 50.0, "g2": 200.0})

    batch0 = queue.claim_batch(0, max_items=6, spread_groups=True, align_to=3)
    assert len(batch0) == 6 and batch0[0].item.group_id == "g2"

    batch1 = queue.claim_batch(1, max_items=6, spread_groups=True, align_to=3)
    assert batch1[0].item.group_id == "g2"


def test_running_age_does_not_override_measured_group_seconds(tmp_path: Path) -> None:
    import os

    queue = _queue(tmp_path, groups=2, items_per_group=3)
    queue.update_schedule(active_workers=2, group_seconds={"g0": 20.0, "g1": 60.0})
    in_flight = queue.claim(0, preferred_group="g0")
    assert in_flight is not None
    old_ts = os.path.getmtime(in_flight.path) - 300.0
    os.utime(in_flight.path, (old_ts, old_ts))

    # g0 is already measured at 20s; its running-file age must not inflate it past g1 (60s).
    chosen = queue.claim(1, spread_groups=True)
    assert chosen is not None and chosen.item.group_id == "g1"


def test_steady_throughput_drops_entire_first_completed_batch() -> None:
    from roboscope_kit.runtime.benchmark.orchestrator import steady_throughput
    from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkResult

    # One worker completes a 3-item batch at t=10s (warm) and a 3-item batch at t=20s (100 steps each).
    results = [
        WorkResult(
            item_id=f"item-{idx}",
            group_id="g0",
            worker_id=0,
            records=(EvaluationRecord(record_id=f"r{idx}", success=True, steps=100, elapsed_s=10.0),),
        )
        for idx in range(6)
    ]
    completion_s = {f"item-{idx}": (10.0 if idx < 3 else 20.0) for idx in range(6)}
    metrics = steady_throughput(results, completion_s)
    assert metrics is not None
    assert metrics["measured_items"] == 3
    assert metrics["steps_per_s"] == pytest.approx(30.0)


def test_worker_loop_run_batch_recycles_on_context_change(tmp_path: Path) -> None:
    from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkResult
    from roboscope_kit.runtime.benchmark.worker import WorkerLoop

    queue = _queue(tmp_path, groups=2, items_per_group=2)
    queue.start()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    evaluated: list[list[str]] = []

    def evaluate_batch(items):
        evaluated.append([item.group_id for item in items])
        return [
            WorkResult(
                item_id=item.item_id,
                group_id=item.group_id,
                worker_id=0,
                records=(EvaluationRecord(record_id=item.item_id, success=True, steps=1, elapsed_s=1.0),),
            )
            for item in items
        ]

    loop = WorkerLoop(
        worker_id=0,
        queue_dir=queue.root,
        state_dir=state_dir,
        poll_interval_s=0.01,
        recycle_on_context_change=True,
    )
    loop.run_batch(evaluate_batch, max_batch_size=2)

    assert evaluated == [["g0", "g0"]]
    state = json.loads((state_dir / "worker-000.json").read_text(encoding="utf-8"))
    assert state["state"] == "recycling"
    assert queue.requeue_worker(0) == 2


def test_online_schedule_preserves_seeded_group_seconds(tmp_path: Path) -> None:
    from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkResult

    queue = _queue(tmp_path, groups=2, items_per_group=2)
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.queue = queue
    runtime.workers = {0: _Worker(None), 1: _Worker(None)}
    runtime.prior_item_ids = set()
    runtime._seed_group_seconds = {"g0": 15.0, "g1": 180.0}
    runtime._group_elapsed_sum = {}
    runtime._group_record_count = {}
    runtime._prioritized_item_ids = set()
    runtime._last_schedule_workers = 2

    done = WorkResult(
        item_id="g0-0",
        group_id="g0",
        worker_id=0,
        records=(EvaluationRecord(record_id="r0", success=True, steps=10, elapsed_s=22.0),),
    )
    runtime._update_online_schedule([done], {"g0-0"})

    _, groups, _ = queue._read_schedule()
    from roboscope_kit.runtime.benchmark.queue import group_token

    assert groups[group_token("g0")] == pytest.approx(22.0)
    assert groups[group_token("g1")] == pytest.approx(180.0)


def test_claim_batch_even_split_avoids_fragmentation_on_single_wave_runs(tmp_path: Path) -> None:
    # 8 items across 4 workers with max_items=10: fits in 1 launch per worker -> [2, 2, 2, 2].
    q8 = _queue(tmp_path / "q8", groups=1, items_per_group=8)
    q8.update_schedule(active_workers=4)
    batches_8 = [len(q8.claim_batch(w, max_items=10, spread_groups=True, align_to=1)) for w in range(4)]
    assert batches_8 == [2, 2, 2, 2]
    assert q8.claim_batch(0, max_items=10) == []

    # 4 items across 2 workers with max_items=10 -> [2, 2], avoiding 4x 1-item cold starts.
    q4 = _queue(tmp_path / "q4", groups=1, items_per_group=4)
    q4.update_schedule(active_workers=2)
    batches_4 = [len(q4.claim_batch(w, max_items=10, spread_groups=True, align_to=1)) for w in range(2)]
    assert batches_4 == [2, 2]
    assert q4.claim_batch(0, max_items=10) == []
