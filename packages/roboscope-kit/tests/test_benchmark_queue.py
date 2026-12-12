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
