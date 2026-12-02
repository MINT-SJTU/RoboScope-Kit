# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from roboscope_kit import PolicyExecutionContract
from roboscope_kit.runtime.benchmark.adapters import ProcessSpec, WorkerContext
from roboscope_kit.runtime.benchmark.autotune import (
    AutotuneBounds,
    AutotuneLimits,
    BenchmarkAutotuneController,
    ProbeCapacityReached,
    ProbeLimits,
    ProbeStopped,
    ProbeTimedOut,
)
from roboscope_kit.runtime.benchmark.orchestrator import (
    ParallelBenchmarkRuntime,
    RuntimeConfig,
)
from roboscope_kit.runtime.benchmark.processes import (
    ManagedProcess,
    ProcessFailureKind,
    start_process,
)
from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkItem
from roboscope_kit.runtime.benchmarks.robotwin.worker import (
    _EvalSession,
    _failed_task_result,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _bounds(*, max_workers: int = 16, max_replicas: int = 8) -> AutotuneBounds:
    return AutotuneBounds(
        gpu_count=4,
        cpu_cores=80.0,
        max_workers=max_workers,
        max_replicas=max_replicas,
        worker_cpu_cores=2.0,
        vram_per_gpu_bytes=48 * 1024**3,
    )


def _health(k: int, *, final: int | None = None, failures: int = 0, oom: int = 0) -> dict[str, int]:
    return {
        "requested_workers": k,
        "initial_workers": k,
        "final_workers": k if final is None else final,
        "worker_failures": failures,
        "oom_events": oom,
        "completed_episodes": k,
        "expected_episodes": k,
    }


def _output(
    k: int,
    throughput: float,
    *,
    gpu_utilization: float = 0.6,
    steady: float | None = None,
    peak_memory_bytes: int = 12 * 1024**3,
) -> dict:
    return {
        "benchmark": {"bound_hint": "gpu_infer"},
        "result": {
            "steps_per_s": throughput,
            **({} if steady is None else {"steady_steps_per_s": steady}),
            "episodes": k,
            "successes": k,
            "success_rate": 1.0,
            "total_episodes": k,
        },
        "resources": {
            "cpu": {"cpu_cores": k * 0.5, "throttle_time_ratio": 0.0},
            "gpu": {
                "mean_utilization": gpu_utilization,
                "peak_memory_bytes": peak_memory_bytes,
            },
        },
        "recovery": {
            "worker_failures": [],
            "oom_events": 0,
            "initial_workers_per_gpu": {"0": k},
            "final_workers_per_gpu": {"0": k},
        },
    }


def _selection(path: Path) -> dict:
    return json.loads((path / "selection.json").read_text(encoding="utf-8"))


def test_controller_persists_each_candidate_and_falls_back_after_oom(tmp_path: Path) -> None:
    clock = FakeClock()
    calls = []

    def measure(k: int, g: int, limits: ProbeLimits, progress):
        running = _selection(tmp_path)
        assert running["candidates"][-1]["status"] == "running"
        calls.append((k, g, limits.timeout_s))
        clock.advance(1.0)
        progress(
            {
                "episodes": 1,
                "total_episodes": k,
                "successes": 1,
                "failures": 0,
            }
        )
        if (k, g) == (16, 4):
            raise ProbeCapacityReached(
                "simulator worker cannot create buffer",
                stop_reason="worker_oom",
                health=_health(k, final=15, failures=1, oom=1),
            )
        throughput = {(4, 4): 40.0, (8, 4): 60.0, (8, 8): 70.0}[k, g]
        return _output(k, throughput), 9 * 1024**3

    result = BenchmarkAutotuneController(
        measure=measure,
        output_dir=tmp_path,
        bounds=_bounds(),
        limits=AutotuneLimits(candidate_timeout_s=30.0, total_budget_s=120.0, strategy="two-phase"),
        clock=clock,
    ).run()

    assert result["k"] == 8
    assert result["g"] == 8
    assert calls == [(4, 4, 30.0), (8, 4, 30.0), (16, 4, 30.0), (8, 8, 30.0)]
    selection = _selection(tmp_path)
    assert selection["status"] == "complete"
    assert [candidate["status"] for candidate in selection["candidates"]] == [
        "accepted",
        "accepted",
        "rejected",
        "accepted",
    ]
    rejected = selection["candidates"][2]
    assert rejected["stop_reason"] == "worker_oom"
    assert rejected["health"]["completed_episodes"] == 16
    assert selection["candidates"][0]["progress"]["completed_episodes"] == 1
    assert "worker_oom" in selection["k_stop_reason"]


def test_controller_times_out_candidate_and_keeps_last_healthy_k(tmp_path: Path) -> None:
    clock = FakeClock()

    def measure(k: int, _g: int, _limits: ProbeLimits, _progress):
        clock.advance(10.0 if k == 8 else 1.0)
        return _output(k, 40.0 if k == 4 else 70.0, gpu_utilization=0.9), 9 * 1024**3

    result = BenchmarkAutotuneController(
        measure=measure,
        output_dir=tmp_path,
        bounds=_bounds(max_workers=8),
        limits=AutotuneLimits(candidate_timeout_s=10.0, total_budget_s=100.0, strategy="two-phase"),
        clock=clock,
    ).run()

    assert (result["k"], result["g"]) == (4, 4)
    selection = _selection(tmp_path)
    assert selection["candidates"][1]["status"] == "timed_out"
    assert selection["candidates"][1]["stop_reason"] == "candidate_timeout"


def test_controller_caps_last_candidate_at_remaining_total_budget(tmp_path: Path) -> None:
    clock = FakeClock()
    observed_limits = []

    def measure(k: int, _g: int, limits: ProbeLimits, _progress):
        observed_limits.append(limits)
        clock.advance(10.0 if k == 4 else limits.timeout_s)
        return _output(k, 40.0 if k == 4 else 70.0, gpu_utilization=0.9), 9 * 1024**3

    result = BenchmarkAutotuneController(
        measure=measure,
        output_dir=tmp_path,
        bounds=_bounds(max_workers=16),
        limits=AutotuneLimits(candidate_timeout_s=100.0, total_budget_s=15.0, strategy="two-phase"),
        clock=clock,
    ).run()

    assert (result["k"], result["g"]) == (4, 4)
    assert observed_limits[1].timeout_s == 5.0
    assert observed_limits[1].timeout_reason == "total_budget_exhausted"
    timed_out = _selection(tmp_path)["candidates"][1]
    assert timed_out["status"] == "timed_out"
    assert timed_out["stop_reason"] == "total_budget_exhausted"


def test_controller_keeps_failed_audit_when_first_candidate_is_unhealthy(tmp_path: Path) -> None:
    def measure(k: int, _g: int, _limits: ProbeLimits, _progress):
        raise ProbeCapacityReached(
            "minimum concurrency failed",
            stop_reason="worker_failure",
            health=_health(k, final=3, failures=1),
        )

    controller = BenchmarkAutotuneController(
        measure=measure,
        output_dir=tmp_path,
        bounds=_bounds(max_workers=4),
        limits=AutotuneLimits(candidate_timeout_s=10.0, total_budget_s=20.0, strategy="two-phase"),
    )
    with pytest.raises(ProbeCapacityReached, match="minimum concurrency failed"):
        controller.run()

    selection = _selection(tmp_path)
    assert selection["status"] == "failed"
    assert selection["candidates"][0]["status"] == "rejected"
    assert selection["candidates"][0]["health"]["final_workers"] == 3


def _diagonal_tune(
    tmp_path: Path,
    rates: dict[tuple[int, int], tuple[float, float | None]],
    *,
    stopped: dict[tuple[int, int], ProbeStopped] | None = None,
) -> tuple[dict, list[tuple[int, int]]]:
    """Run the diagonal search on one GPU; ``rates`` holds (elapsed, steady) per K/g."""

    calls = []

    def measure(k: int, g: int, _limits: ProbeLimits, _progress):
        calls.append((k, g))
        if stopped and (k, g) in stopped:
            raise stopped[k, g]
        elapsed, steady = rates[k, g]
        return _output(k, elapsed, steady=steady), 9 * 1024**3

    result = BenchmarkAutotuneController(
        measure=measure,
        output_dir=tmp_path,
        bounds=AutotuneBounds(
            gpu_count=1,
            cpu_cores=80.0,
            max_workers=64,
            max_replicas=8,
            worker_cpu_cores=2.0,
            vram_per_gpu_bytes=48 * 1024**3,
        ),
        limits=AutotuneLimits(candidate_timeout_s=30.0, total_budget_s=120.0),
    ).run()
    return result, calls


# The K ramp of the RoboCasa run that found the bug: K=16 has no steady-state window.
_K_RAMP = {
    (1, 1): (20.0, 24.8),
    (2, 1): (38.0, 47.3),
    (4, 1): (70.0, 91.6),
    (8, 1): (100.0, 147.7),
    (16, 1): (110.0, None),
}


def test_diagonal_k_probe_without_steady_window_still_runs_the_replica_phase(tmp_path: Path) -> None:
    result, calls = _diagonal_tune(
        tmp_path,
        {**_K_RAMP, (16, 2): (150.0, 240.0), (24, 3): (160.0, 245.0)},
    )

    assert calls == [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (16, 2), (24, 3)]
    assert (result["k"], result["g"]) == (16, 2)
    assert result["workers_per_replica"] == 8
    assert [(trial["k"], trial["g"]) for trial in result["g_trials"]] == [(16, 2)]
    assert result["stop_reason"].startswith("no_steady_window: probe K=16")
    assert "replica gain 2.1% at K=24, g=3" in result["stop_reason"]
    candidates = _selection(tmp_path)["candidates"]
    assert candidates[4]["status"] == "rejected"
    assert candidates[4]["stop_reason"] == "no_steady_window"
    assert candidates[5]["metrics"]["throughput_estimator"] == "steady"


def test_diagonal_replica_probe_without_steady_window_compares_elapsed_rates(tmp_path: Path) -> None:
    # 125 elapsed is below the incumbent's 147.7 steady, but 25% above its 100 elapsed.
    result, calls = _diagonal_tune(
        tmp_path,
        {**_K_RAMP, (16, 2): (125.0, None), (24, 3): (126.0, None)},
    )

    assert calls[-2:] == [(16, 2), (24, 3)]
    assert (result["k"], result["g"]) == (16, 2)
    assert result["path"][-2]["gain"] == pytest.approx(0.25)
    assert "replica gain 0.8% at K=24, g=3" in result["stop_reason"]
    candidates = _selection(tmp_path)["candidates"]
    assert candidates[5]["status"] == "accepted"
    assert candidates[5]["metrics"]["throughput_estimator"] == "elapsed"
    assert candidates[5]["metrics"]["throughput"] == 125.0
    assert candidates[6]["status"] == "rejected"


def test_diagonal_steady_replica_probe_after_elapsed_one_compares_elapsed_rates(tmp_path: Path) -> None:
    result, _calls = _diagonal_tune(
        tmp_path,
        {**_K_RAMP, (16, 2): (125.0, None), (24, 3): (126.0, 300.0)},
    )

    assert (result["k"], result["g"]) == (16, 2)
    assert result["path"][-1]["gain"] == pytest.approx(126.0 / 125.0 - 1)


def test_diagonal_replica_killed_in_the_replica_phase_keeps_the_last_accepted(tmp_path: Path) -> None:
    stop = ProbeCapacityReached("replica exited with -9", stop_reason="policy_replica_failure")

    result, calls = _diagonal_tune(
        tmp_path,
        {**_K_RAMP, (16, 2): (125.0, None)},
        stopped={(24, 3): stop},
    )

    assert calls[-1] == (24, 3)
    assert (result["k"], result["g"]) == (16, 2)
    assert "policy_replica_failure" in result["stop_reason"]


@pytest.mark.parametrize(
    "stop",
    (
        ProbeCapacityReached("cannot create buffer", stop_reason="worker_oom"),
        ProbeCapacityReached("worker exited", stop_reason="worker_failure"),
        ProbeTimedOut("out of time", stop_reason="total_budget_exhausted"),
    ),
    ids=lambda stop: stop.stop_reason,
)
def test_diagonal_real_limit_in_the_k_phase_ends_the_search(tmp_path: Path, stop: ProbeStopped) -> None:
    result, calls = _diagonal_tune(tmp_path, _K_RAMP, stopped={(16, 1): stop})

    assert calls[-1] == (16, 1)
    assert (result["k"], result["g"]) == (8, 1)
    assert result["g_trials"] == []
    assert result["stop_reason"] == f"{stop.stop_reason}: {stop}"


class _FakeProcess:
    returncode = 1

    @staticmethod
    def poll() -> int:
        return 1


class _FakeManagedProcess:
    def __init__(self, log_path: Path) -> None:
        self.process = _FakeProcess()
        self.log_path = log_path

    @staticmethod
    def failure_kind() -> ProcessFailureKind:
        return ProcessFailureKind.OOM

    @staticmethod
    def failure_detail() -> str:
        return "RuntimeError: cannot create buffer"


class _FakeQueue:
    @staticmethod
    def observable_results() -> list:
        return []

    @staticmethod
    def is_drained() -> bool:
        return False


class _FakeServerPool:
    @staticmethod
    def check() -> None:
        return None


def test_probe_runtime_rejects_oom_before_recovery(tmp_path: Path) -> None:
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.config = RuntimeConfig(
        output_dir=tmp_path,
        gpu_devices=("0",),
        replicas=1,
        concurrency=1,
        probe_limits=ProbeLimits(timeout_s=10.0),
    )
    managed = _FakeManagedProcess(tmp_path / "worker.log")
    runtime.server_pool = _FakeServerPool()
    runtime.workers = {0: managed}
    runtime.worker_contexts = {
        0: WorkerContext(
            worker_id=0,
            gpu_slot=0,
            gpu_device="0",
            replica_id=0,
            replica_port=16694,
            replica_socket=tmp_path / "replica.sock",
            queue_dir=tmp_path / "queue",
            state_dir=tmp_path / "state",
            output_dir=tmp_path,
            execution_contract=PolicyExecutionContract(
                benchmark="libero",
                action_representation="libero.delta-eef-v1",
            ),
        )
    }
    runtime.state_dir = tmp_path / "state"
    runtime.state_dir.mkdir()
    runtime.initial_workers_per_gpu = {"0": 1}
    runtime.failure_events = []
    runtime.queue = _FakeQueue()

    with pytest.raises(ProbeCapacityReached) as raised:
        runtime._check_processes(tmp_path / "events.jsonl", total_records=1)

    assert raised.value.stop_reason == "worker_oom"
    assert raised.value.health["final_workers"] == 0
    assert raised.value.health["oom_events"] == 1
    event = json.loads((tmp_path / "events.jsonl").read_text(encoding="utf-8"))
    assert event["action"] == "abort-probe"
    assert event["stop_reason"] == "worker_oom"


class _DeadReplicaPool:
    @staticmethod
    def check() -> None:
        raise RuntimeError("inference replica 0 exited with -9")


def _runtime_with_dead_replica(tmp_path: Path, probe_limits: ProbeLimits | None):
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.config = RuntimeConfig(
        output_dir=tmp_path,
        gpu_devices=("0",),
        replicas=2,
        concurrency=1,
        probe_limits=probe_limits,
    )
    runtime.server_pool = _DeadReplicaPool()
    runtime.workers = {}
    runtime.initial_workers_per_gpu = {"0": 1}
    runtime.failure_events = []
    runtime.queue = _FakeQueue()
    return runtime


def test_probe_runtime_rejects_a_dead_replica(tmp_path: Path) -> None:
    runtime = _runtime_with_dead_replica(tmp_path, ProbeLimits(timeout_s=10.0))

    with pytest.raises(ProbeCapacityReached, match="exited with -9") as raised:
        runtime._check_processes(tmp_path / "events.jsonl", total_records=1)

    assert raised.value.stop_reason == "policy_replica_failure"
    error = json.loads((tmp_path / "errors.jsonl").read_text(encoding="utf-8"))
    assert error["type"] == "policy-server-error"


def test_evaluation_runtime_still_stops_on_a_dead_replica(tmp_path: Path) -> None:
    runtime = _runtime_with_dead_replica(tmp_path, None)

    with pytest.raises(RuntimeError, match="exited with -9") as raised:
        runtime._check_processes(tmp_path / "events.jsonl", total_records=1)

    assert not isinstance(raised.value, ProbeCapacityReached)


def test_probe_runtime_reports_deadline_with_partial_health(tmp_path: Path) -> None:
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.config = RuntimeConfig(
        output_dir=tmp_path,
        gpu_devices=("0",),
        replicas=1,
        concurrency=1,
        probe_limits=ProbeLimits(timeout_s=5.0, timeout_reason="total_budget_exhausted"),
    )
    runtime.workers = {}
    runtime.initial_workers_per_gpu = {"0": 1}
    runtime.failure_events = []
    runtime.queue = _FakeQueue()

    with pytest.raises(ProbeTimedOut) as raised:
        runtime._raise_probe_timeout(-1.0, total_records=3, events_path=tmp_path / "events.jsonl")

    assert raised.value.stop_reason == "total_budget_exhausted"
    assert raised.value.health["completed_episodes"] == 0
    assert raised.value.health["expected_episodes"] == 3


def test_managed_process_stops_its_descendant_process_group(tmp_path: Path) -> None:
    child_pid_path = tmp_path / "child.pid"
    parent_code = (
        "import subprocess,sys,time; "
        f"child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        f"open({str(child_pid_path)!r},'w').write(str(child.pid)); "
        "time.sleep(60)"
    )
    managed = start_process(
        ProcessSpec(command=(sys.executable, "-c", parent_code)),
        tmp_path / "managed.log",
        ready_timeout_s=1.0,
        wait_until_ready=False,
    )
    child_pid: int | None = None
    try:
        deadline = time.monotonic() + 5.0
        while not child_pid_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        child_pid = int(child_pid_path.read_text(encoding="utf-8"))
        assert os.getpgid(managed.process.pid) == managed.process.pid
        assert os.getpgid(child_pid) == managed.process.pid

        managed.stop()

        deadline = time.monotonic() + 5.0
        while _process_is_running(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _process_is_running(child_pid)
    finally:
        if managed.process.poll() is None:
            managed.stop()
        if child_pid is not None and _process_is_running(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_robotwin_eval_session_inherits_worker_process_group(tmp_path: Path) -> None:
    launcher = tmp_path / "launcher.py"
    environment_path = tmp_path / "launcher-environment.txt"
    launcher.write_text(
        "import os\n"
        "import time\n"
        "from pathlib import Path\n"
        f"Path({str(environment_path)!r}).write_text("
        "os.environ['ROBOTWIN_DISABLE_VIDEO'] + ' ' + "
        "os.environ['ROBOTWIN_SEED_CACHE_ENABLED'], encoding='utf-8')\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    args = SimpleNamespace(
        gpu_id=0,
        policy_socket=tmp_path / "policy.sock",
        robotwin_python=sys.executable,
        launcher=launcher,
        robotwin_dir=tmp_path,
        disable_video=True,
        seed_cache_dir=tmp_path / "seed-cache",
    )
    session = _EvalSession(args)
    process = session._spawn()
    try:
        deadline = time.monotonic() + 5.0
        while not environment_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert os.getpgid(process.pid) == os.getpgrp()
        assert environment_path.read_text(encoding="utf-8") == "1 1"
    finally:
        session.stop()


def test_robotwin_failed_window_fills_only_its_global_episode_indices(tmp_path: Path) -> None:
    item = WorkItem(
        ordinal=0,
        item_id="demo-randomized-adjust-bottle-episodes-0010-0013",
        group_id="demo-randomized-adjust-bottle-episodes-0010-0013",
        payload={},
        expected_results=3,
    )
    existing = EvaluationRecord(
        record_id="demo_randomized-adjust_bottle-episode-0011",
        success=True,
        steps=42,
        elapsed_s=1.0,
        metadata={"episode_index": 11},
    )

    result = _failed_task_result(
        item,
        2,
        task="adjust_bottle",
        suite="demo_randomized",
        episode_start=10,
        episodes=3,
        records=[existing],
        returncode=1,
        log_path=tmp_path / "native.log",
        detail="setup failed",
    )

    assert [record.metadata["episode_index"] for record in result.records] == [10, 11, 12]
    assert [record.success for record in result.records] == [False, True, False]
    assert result.metadata["episode_start"] == 10
    assert result.metadata["episode_stop"] == 13


def test_managed_process_oom_detection_reads_before_last_traceback(tmp_path: Path) -> None:
    log_path = tmp_path / "worker.log"
    log_path.write_text(
        "Traceback (most recent call last):\n"
        "RuntimeError: CUDA error: out of memory\n"
        "Traceback (most recent call last):\n"
        "ImportError: cannot import name 'CuroboPlanner'\n",
        encoding="utf-8",
    )
    managed = ManagedProcess(
        process=_FakeProcess(),
        log_file=io.StringIO(),
        log_path=log_path,
        spec=ProcessSpec(command=("unused",)),
    )

    assert managed.failure_kind() == ProcessFailureKind.OOM
    assert managed.failure_detail().startswith("Traceback (most recent call last):\nImportError")


def _process_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("backoff", [True, False])
def test_diagonal_replica_step_backs_off_workers_when_r_times_g_does_not_fit(
    tmp_path: Path, backoff: bool
) -> None:
    # Four RTX PRO 5000 GPUs on RoboTwin: renderer memory per worker, not the replicas,
    # rules out K=64 at two replicas per GPU. K=60 is predicted to fit but runs out of
    # memory, so the step falls back to K=56.
    gib = 1024**3
    probes = {
        (4, 4): (76.0, 53.1),
        (8, 4): (168.0, 65.9),
        (16, 4): (265.0, 93.4),
        (32, 4): (391.0, 145.1),
        (64, 4): (400.0, 250.0),
        (56, 8): (515.0, 220.0),
    }
    oom = ProbeCapacityReached("renderer out of memory", stop_reason="worker_oom")
    calls = []

    def measure(k: int, g: int, _limits: ProbeLimits, _progress):
        calls.append((k, g))
        if (k, g) == (60, 8):
            raise oom
        rate, peak = probes[k, g]
        output = _output(k, rate, steady=rate, peak_memory_bytes=int(peak * gib))
        return output, int(9.54 * gib)

    result = BenchmarkAutotuneController(
        measure=measure,
        output_dir=tmp_path,
        bounds=AutotuneBounds(
            gpu_count=4,
            cpu_cores=200.0,
            max_workers=64,
            max_replicas=16,
            worker_cpu_cores=2.0,
            vram_per_gpu_bytes=int(71.7 * gib),
        ),
        limits=AutotuneLimits(candidate_timeout_s=30.0, total_budget_s=600.0, replica_memory_backoff=backoff),
    ).run()

    if not backoff:
        assert calls == [(4, 4), (8, 4), (16, 4), (32, 4), (64, 4)]
        assert (result["k"], result["g"]) == (32, 4)
        assert "trying" not in result["stop_reason"]
        return

    assert calls == [(4, 4), (8, 4), (16, 4), (32, 4), (64, 4), (60, 8), (56, 8)]
    assert (result["k"], result["g"]) == (56, 8)
    assert "K=64, g=8 predicted GPU memory" in result["stop_reason"]
    assert "trying K=60; worker_oom: renderer out of memory, trying K=56" in result["stop_reason"]
    assert "K=64, g=12 predicted GPU memory" in result["stop_reason"].rsplit(";", 1)[-1]


def test_diagonal_replica_step_stops_when_no_smaller_k_fits(tmp_path: Path) -> None:
    gib = 1024**3
    calls = []

    def measure(k: int, g: int, _limits: ProbeLimits, _progress):
        calls.append((k, g))
        peak = {4: 53.1, 8: 90.0}[k]
        return _output(k, 100.0 * k, steady=100.0 * k, peak_memory_bytes=int(peak * gib)), int(30 * gib)

    result = BenchmarkAutotuneController(
        measure=measure,
        output_dir=tmp_path,
        bounds=AutotuneBounds(
            gpu_count=4,
            cpu_cores=200.0,
            max_workers=8,
            max_replicas=16,
            worker_cpu_cores=2.0,
            vram_per_gpu_bytes=int(71.7 * gib),
            max_workers_hard=8,
        ),
        limits=AutotuneLimits(candidate_timeout_s=30.0, total_budget_s=600.0, replica_memory_backoff=True),
    ).run()

    assert calls == [(4, 4), (8, 4)]
    assert (result["k"], result["g"]) == (8, 4)
    assert "trying" not in result["stop_reason"]


class _ManagedWorkerStub:
    def __init__(self, returncode: int | None, log_path: Path) -> None:
        self.process = SimpleNamespace(returncode=returncode, poll=lambda: returncode)
        self.log_path = log_path

    def stop(self) -> None:
        return None


def _worker_context(
    tmp_path: Path, worker_id: int, gpu_slot: int = 0, gpu_device: str = "0"
) -> WorkerContext:
    return WorkerContext(
        worker_id=worker_id,
        gpu_slot=gpu_slot,
        gpu_device=gpu_device,
        replica_id=0,
        replica_port=16694,
        replica_socket=tmp_path / "replica.sock",
        queue_dir=tmp_path / "queue",
        state_dir=tmp_path / "state",
        output_dir=tmp_path,
        execution_contract=PolicyExecutionContract(
            benchmark="behavior",
            action_representation="behavior.r1pro-23d-v1",
        ),
    )


def test_probe_allows_planned_recycle_retirement_when_no_pending_work_remains(tmp_path: Path) -> None:
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.config = RuntimeConfig(
        output_dir=tmp_path,
        gpu_devices=("0",),
        replicas=1,
        concurrency=2,
        probe_limits=ProbeLimits(timeout_s=10.0),
    )
    runtime.server_pool = _FakeServerPool()
    runtime.state_dir = tmp_path / "state"
    runtime.state_dir.mkdir()
    pending_dir = tmp_path / "queue" / "pending"
    pending_dir.mkdir(parents=True)
    runtime.queue = SimpleNamespace(
        pending_dir=pending_dir,
        observable_results=lambda: [],
        is_drained=lambda: False,
        requeue_worker=lambda worker_id: 0,
    )
    runtime.initial_workers_per_gpu = {"0": 2}
    runtime.retired_workers_per_gpu = Counter()
    runtime.failure_events = []
    runtime.recycle_events = []
    runtime.worker_contexts = {
        0: _worker_context(tmp_path, 0),
        1: _worker_context(tmp_path, 1),
    }
    runtime.workers = {
        0: _ManagedWorkerStub(0, tmp_path / "worker-0.log"),
        1: _ManagedWorkerStub(None, tmp_path / "worker-1.log"),
    }
    (runtime.state_dir / "worker-000.json").write_text(
        json.dumps({"state": "recycling", "completed_records": 1}),
        encoding="utf-8",
    )

    events_path = tmp_path / "events.jsonl"
    runtime._check_processes(events_path, total_records=6)

    assert 0 not in runtime.workers
    assert runtime.recycle_events[-1]["action"] == "retire"
    assert runtime.retired_workers_per_gpu == Counter({"0": 1})
    assert runtime._probe_health(total_records=6)["final_workers"] == 2
    assert runtime._surviving_workers_per_gpu() == {"0": 2}

    runtime.workers[1] = _ManagedWorkerStub(0, tmp_path / "worker-1.log")
    (runtime.state_dir / "worker-001.json").write_text(
        json.dumps({"state": "recycling", "completed_records": 1}),
        encoding="utf-8",
    )
    runtime._check_processes(events_path, total_records=6)

    assert runtime.workers == {}
    assert runtime.retired_workers_per_gpu == Counter({"0": 2})
    assert runtime._probe_health(total_records=6)["final_workers"] == 2
    assert runtime._surviving_workers_per_gpu() == {"0": 2}


def test_probe_still_rejects_worker_loss_after_another_worker_retired(tmp_path: Path) -> None:
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.config = RuntimeConfig(
        output_dir=tmp_path,
        gpu_devices=("0",),
        replicas=1,
        concurrency=3,
        probe_limits=ProbeLimits(timeout_s=10.0),
    )
    runtime.state_dir = tmp_path / "state"
    runtime.state_dir.mkdir()
    runtime.queue = _FakeQueue()
    runtime.initial_workers_per_gpu = {"0": 3}
    runtime.retired_workers_per_gpu = Counter({"0": 1})
    runtime.failure_events = []
    runtime.workers = {1: _ManagedWorkerStub(None, tmp_path / "worker-1.log")}

    with pytest.raises(ProbeCapacityReached) as raised:
        runtime._reject_probe_worker_loss(total_records=6, events_path=tmp_path / "events.jsonl")

    assert raised.value.stop_reason == "worker_loss"
    assert raised.value.health["initial_workers"] == 3
    assert raised.value.health["final_workers"] == 2


def test_surviving_workers_per_gpu_tracks_retired_workers_per_device(tmp_path: Path) -> None:
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.config = RuntimeConfig(
        output_dir=tmp_path,
        gpu_devices=("0", "1"),
        replicas=2,
        concurrency=4,
    )
    runtime.state_dir = tmp_path / "state"
    runtime.state_dir.mkdir()
    runtime.queue = _FakeQueue()
    runtime.initial_workers_per_gpu = {"0": 2, "1": 2}
    runtime.retired_workers_per_gpu = Counter({"0": 1, "1": 2})
    runtime.failure_events = []
    runtime.worker_contexts = {
        0: _worker_context(tmp_path, 0, gpu_slot=0, gpu_device="0"),
    }
    runtime.workers = {0: _ManagedWorkerStub(None, tmp_path / "worker-0.log")}

    assert runtime._surviving_workers_per_gpu() == {"0": 2, "1": 2}
    assert runtime._probe_health(total_records=12)["final_workers"] == 4
