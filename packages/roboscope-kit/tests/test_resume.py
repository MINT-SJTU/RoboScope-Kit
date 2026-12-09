# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""``roboscope eval --resume``: the run lock, the queue, the request check, and toy end to end."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import roboscope_kit
from roboscope_kit import cli
from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import cli as runtime_cli
from roboscope_kit.runtime.benchmark.output import lock_held, reserve_output_directory
from roboscope_kit.runtime.benchmark.queue import WorkQueue, item_filename
from roboscope_kit.runtime.benchmark.resume import (
    ResumeRefused,
    check_resume,
    differing_fields,
    resumed_items,
)
from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkItem, WorkResult

# Use the active installation (the wheel in CI, or src/ locally) so subprocesses and in-process CLI match.
PACKAGE_ROOT = Path(roboscope_kit.__file__).resolve().parents[1]


def _hold_lock(directory: Path) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(directory / ".run.lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return descriptor


def test_a_held_lock_refuses_the_directory_and_stays(tmp_path):
    descriptor = _hold_lock(tmp_path)
    try:
        assert lock_held(tmp_path)
        for resume in (False, True):
            with (pytest.raises(FileExistsError, match="in use by a running evaluation"),
                  reserve_output_directory(tmp_path, resume=resume)):
                pytest.fail("a held lock was accepted")
        assert (tmp_path / ".run.lock").exists()
    finally:
        os.close(descriptor)
    assert not lock_held(tmp_path)


def test_the_lock_file_a_killed_run_left_is_free(tmp_path):
    (tmp_path / ".run.lock").write_text("")
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(FileExistsError, match="--resume"), reserve_output_directory(tmp_path):
        pytest.fail("run artifacts were accepted without --resume")
    with reserve_output_directory(tmp_path, resume=True) as descriptor:
        assert descriptor >= 0 and lock_held(tmp_path)
    assert not (tmp_path / ".run.lock").exists()
    assert (tmp_path / "manifest.json").read_text() == "{}"


def _item(ordinal: int, episodes: int = 1) -> WorkItem:
    return WorkItem(ordinal, f"task-{ordinal}", "task", {"seeds": list(range(episodes))}, episodes)


def _result(item: WorkItem, count: int) -> WorkResult:
    records = tuple(EvaluationRecord(f"{item.item_id}-{index}", True, 3, 0.1) for index in range(count))
    return WorkResult(item.item_id, item.group_id, 0, records)


@pytest.mark.parametrize("keep_partial", [False, True])
def test_queue_resume_requeues_running_items_and_keeps_completed_ones(tmp_path, keep_partial):
    queue = WorkQueue(tmp_path / "queue")
    items = [_item(0), _item(1, 3), _item(2), _item(3)]
    queue.initialize(items)
    queue.start()
    done = queue.claim(0)
    queue.complete(done, _result(done.item, 1))
    interrupted = queue.claim(1)
    queue.publish_partial(interrupted.item, _result(interrupted.item, 2))
    queue.claim(2)
    (queue.running_dir / "worker-002-x.json.tmp").write_text("")
    queue.request_stop()

    counts = queue.resume(keep_partial=keep_partial)

    assert counts == {
        "completed_items": 1, "pending_items": 3, "requeued_items": 2,
        "kept_partial_episodes": 2 if keep_partial else 0,
        "discarded_partial_episodes": 0 if keep_partial else 2,
    }
    assert not any(queue.running_dir.iterdir())
    assert not (queue.root / "start").exists() and not (queue.root / "stop").exists()
    assert sorted(path.name for path in queue.pending_dir.iterdir()) == sorted(
        item_filename(item) for item in items[1:]
    )
    kept = queue.kept_partial(items[1])
    assert (kept is not None) is keep_partial
    if keep_partial:
        assert [record.record_id for record in kept.records] == ["task-1-0", "task-1-1"]
        queue.discard_partial(items[1])
        assert queue.kept_partial(items[1]) is None


def test_a_completed_items_leftover_claim_and_partial_are_dropped(tmp_path):
    queue = WorkQueue(tmp_path / "queue")
    item = _item(0, 2)
    queue.initialize([item])
    claimed = queue.claim(0)
    queue.publish_partial(item, _result(item, 1))
    (queue.completed_dir / item_filename(item)).write_text(json.dumps(_result(item, 2).to_dict()))
    assert claimed.path.exists()
    counts = queue.resume(keep_partial=True)
    assert counts["requeued_items"] == 0 and counts["pending_items"] == 0
    assert queue.kept_partial(item) is None and not any(queue.running_dir.iterdir())


REQUEST = {
    "benchmark": "toy", "suite": "reach", "episodes": None, "tasks": None, "quick_test": False,
    "checkpoint": {"path": "/c", "files": []}, "policy": {"command": ["python", "p.py"], "cwd": "/w"},
    "shard": None,
}


def _run_dir(path: Path, *, complete: bool = False, request=REQUEST) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "manifest.json").write_text(json.dumps({"request": request}))
    if complete:
        (path / "result.json").write_text(json.dumps({"result": {"state": "complete"}}))
    return path


def test_check_resume_names_every_differing_field(tmp_path):
    run = _run_dir(tmp_path / "run")
    assert check_resume(run, REQUEST)["request"] == REQUEST
    other = {**REQUEST, "episodes": 5, "checkpoint": {"path": "/d", "files": []},
             "policy": {"command": ["python", "q.py"], "cwd": "/w"}}
    expected = r"differs from the run .* in checkpoint, episodes, policy\.command;"
    with pytest.raises(ResumeRefused, match=expected):
        check_resume(run, other)
    assert differing_fields({"shard": None}, {"shard": {"index": 1}}) == ["shard"]


def test_check_resume_refuses_a_directory_without_a_run_and_a_complete_run(tmp_path):
    with pytest.raises(ResumeRefused, match="holds no run to resume"):
        check_resume(tmp_path / "missing", REQUEST)
    (tmp_path / "errors").mkdir()
    (tmp_path / "errors" / "errors.jsonl").write_text("{}\n")
    with pytest.raises(ResumeRefused, match="holds no run to resume"):
        check_resume(tmp_path / "errors", REQUEST)
    done = _run_dir(tmp_path / "done", complete=True)
    with pytest.raises(ResumeRefused, match="already complete"):
        check_resume(done, REQUEST)
    assert check_resume(done, REQUEST, allow_complete=True)
    # A result.json of a pass whose items still wait is not complete.
    (done / "queue" / "pending").mkdir(parents=True)
    (done / "queue" / "pending" / "item-000000-x.json").write_text("{}")
    assert check_resume(done, REQUEST)


def test_resumed_items_keep_the_runs_order_and_refuse_other_items():
    items = [_item(0), _item(1), _item(2)]
    # The run handed its items out longest first and numbered them in that order.
    recorded = [WorkItem(index, item.item_id, item.group_id, item.payload, item.expected_results)
                for index, item in enumerate(reversed(items))]
    manifest = {"items": [item.to_dict() for item in recorded]}
    assert resumed_items(manifest, items) == recorded
    with pytest.raises(ResumeRefused, match="work items"):
        resumed_items(manifest, items[:2])


def test_the_reaper_stops_the_processes_of_a_killed_controller_and_then_frees_the_lock(tmp_path):
    controller = textwrap.dedent(f"""
        import subprocess, sys, os, signal
        from pathlib import Path
        from roboscope_kit.runtime.benchmark.output import reserve_output_directory
        from roboscope_kit.runtime.benchmark.processes import reap_children_on_exit, watch_process
        with reserve_output_directory(Path({str(tmp_path)!r})) as lock, reap_children_on_exit(lock):
            child = subprocess.Popen(["sleep", "300"], start_new_session=True)
            watch_process(child.pid)
            print(child.pid, flush=True)
            os.kill(os.getpid(), signal.SIGKILL)
    """)
    process = subprocess.run([sys.executable, "-c", controller], capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": str(PACKAGE_ROOT)}, timeout=60)
    assert process.returncode == -signal.SIGKILL
    child = int(process.stdout.split()[0])
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and (_alive(child) or lock_held(tmp_path)):
        time.sleep(0.1)
    assert not _alive(child)
    assert not lock_held(tmp_path)


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


# --- the toy benchmark end to end ---------------------------------------------------------------------

POLICY = textwrap.dedent("""
    import hashlib, json, sys, time
    from pathlib import Path
    import numpy as np
    from roboscope_kit import ActionChunk, BenchmarkName, Policy, PolicyCapabilities, run

    class Noisy(Policy):
        # Weak and noisy, so episodes differ, but a function of the episode and step alone.
        def load(self, context):
            with open(sys.argv[1], "a") as marker:
                marker.write("load\\n")
            controller = json.loads((Path(context.checkpoint_path) / "controller.json").read_text())
            self.gain = controller["gain"] * 0.35
            self.delay = float(Path(sys.argv[2]).read_text())
            return PolicyCapabilities(supported_benchmarks=(BenchmarkName.TOY,),
                                      required_features=("state.proprioception", "state.target"))

        def act(self, observation):
            time.sleep(self.delay)
            digest = hashlib.blake2s(f"{observation.episode_id}/{observation.step}".encode(), digest_size=8)
            noise = np.random.default_rng(int.from_bytes(digest.digest(), "little")).normal(0.0, 0.6, 2)
            features = observation.features
            action = self.gain * (features["state.target"] - features["state.proprioception"]) + noise
            return ActionChunk(np.clip(action, -1.0, 1.0).astype(np.float32))

    run(Noisy())
""")


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("ROBOSCOPE_HOME", raising=False)
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(PACKAGE_ROOT), os.environ.get("PYTHONPATH")])),
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "policy.py").write_text(POLICY)
    (tmp_path / "delay").write_text("0")
    return tmp_path


def _argv(root: Path, output: str, *, extra=()) -> list[str]:
    # The Policy notes each load in ``marker``, and waits ``delay`` seconds before every action.
    policy = f"{sys.executable} {root / 'policy.py'} {root / 'marker'} {root / 'delay'}"
    return ["eval", "toy", "reach", "--policy", policy, "--run-cache", "off", "--output-dir",
            str(root / output), *extra]


def _records(output: Path) -> dict[str, dict]:
    records = {}
    for path in (output / "queue" / "completed").glob("item-*.json"):
        for record in json.loads(path.read_text())["records"]:
            records[record["record_id"]] = {key: record[key] for key in ("success", "steps")} | {
                key: value for key, value in record["metadata"].items() if not key.endswith("_s")
            }
    return records


def test_a_run_killed_with_sigkill_resumes_to_the_uninterrupted_result(toy, capsys):
    assert cli.main(_argv(toy, "full")) == cli.EXIT_OK
    full = json.loads((toy / "full" / "result.json").read_text())

    (toy / "delay").write_text("0.01")  # Slow enough to be killed partway.
    process = subprocess.Popen([sys.executable, "-m", "roboscope_kit", *_argv(toy, "run")],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    completed = toy / "run" / "queue" / "completed"
    deadline = time.monotonic() + 120
    while len(list(completed.glob("item-*.json"))) < 8:
        assert process.poll() is None and time.monotonic() < deadline, "the run ended before it was killed"
        time.sleep(0.02)
    process.send_signal(signal.SIGKILL)
    process.wait()
    before = len(list(completed.glob("item-*.json")))
    assert before < full["result"]["total_episodes"]

    deadline = time.monotonic() + 60  # The reaper stops the Workers and Policy, then frees the lock.
    while lock_held(toy / "run"):
        assert time.monotonic() < deadline
        time.sleep(0.1)
    capsys.readouterr()
    (toy / "delay").write_text("0")
    assert cli.main([*_argv(toy, "run"), "--resume"]) == cli.EXIT_OK
    assert "succeeded" in capsys.readouterr().out

    resumed = json.loads((toy / "run" / "result.json").read_text())
    assert resumed["record_success"] == full["record_success"]
    assert _records(toy / "run") == _records(toy / "full")
    (event,) = resumed["resume"]["resumes"]
    assert event["completed_items"] == before and event["within_item"] is False
    assert event["completed_items"] + event["pending_items"] == full["result"]["total_episodes"]
    assert resumed["result"]["resumed_episodes"] == before
    assert [resumed["autotune"][key] for key in "kg"] == [full["autotune"][key] for key in "kg"]
    manifest = json.loads((toy / "run" / "manifest.json").read_text())
    assert manifest["request"]["benchmark"] == "toy" and len(manifest["resumes"]) == 1


def test_resume_refusals_happen_before_the_policy_loads(toy, capsys):
    assert cli.main(_argv(toy, "run")) == cli.EXIT_OK
    marker = toy / "marker"
    marker.unlink()

    # A complete run.
    assert cli.main([*_argv(toy, "run"), "--resume"]) == cli.EXIT_FAILED
    assert "already complete" in capsys.readouterr().err

    # A command that differs from the run's.
    assert cli.main([*_argv(toy, "run", extra=("--episodes", "5")), "--resume"]) == cli.EXIT_FAILED
    assert "differs from the run" in (error := capsys.readouterr().err) and "episodes, selection" in error

    # A run whose lock is held: it is still running.
    descriptor = _hold_lock(toy / "run")
    try:
        assert cli.main([*_argv(toy, "run"), "--resume"]) == cli.EXIT_FAILED
        assert "in use by a running evaluation" in capsys.readouterr().err
    finally:
        os.close(descriptor)

    # A directory without a run, and --resume without --output-dir.
    (toy / "empty").mkdir()
    assert cli.main([*_argv(toy, "empty"), "--resume"]) == cli.EXIT_FAILED
    assert "holds no run to resume" in capsys.readouterr().err
    argv = _argv(toy, "x")
    del argv[argv.index("--output-dir"):argv.index("--output-dir") + 2]
    assert cli.main([*argv, "--resume"]) == cli.EXIT_USAGE
    assert not marker.exists()

    # Without --resume the run's directory is refused, naming --resume.
    assert cli.main(_argv(toy, "run")) == cli.EXIT_FAILED
    assert "--resume" in capsys.readouterr().err
    assert not marker.exists()


# --- warnings and RoboCasa365 within an item ---------------------------------------------------------


@pytest.mark.parametrize("benchmark, partial, expected", [
    (BenchmarkName.LIBERO, False, ["libero: a resumed run may not reproduce"]),
    (BenchmarkName.RLBENCH, False, ["rlbench: a resumed run may not reproduce", "--resume does not help"]),
    (BenchmarkName.RLBENCH, True, ["rlbench: a resumed run may not reproduce"]),
    (BenchmarkName.ROBOCASA365, False, []),
])
def test_resume_warns_where_episodes_depend_on_the_process_history(monkeypatch, capsys, benchmark, partial,
                                                                   expected):
    counts = {"task": 1 if partial else 2}
    selection = runtime_cli.Selection(counts, {"task": 2},
                                      None if benchmark is BenchmarkName.ROBOCASA365 else "history")
    monkeypatch.setattr(runtime_cli, "_check_evaluation", lambda *args: (None, None, None, selection))
    monkeypatch.setattr(runtime_cli, "_run_identity", lambda *args: {})
    monkeypatch.setattr(runtime_cli, "detect_gpu_devices", lambda: ("0",))
    args = runtime_cli.parse_args(
        ["--benchmark", benchmark.value, "--output-dir", "o", "--benchmark-manifest", "m.json", "--resume"],
    )
    manifest = type("Manifest", (), {"defaults": {}})()
    runtime_cli._preflight_evaluation(args, benchmark, manifest, None)
    error = capsys.readouterr().err
    for text in expected:
        assert text in error
    if not expected:
        assert error == ""


def test_robocasa365_continues_a_task_after_its_kept_groups(tmp_path, monkeypatch):
    from roboscope_kit.runtime.benchmarks.robocasa365 import worker

    task = next(iter(worker.TASKS_BY_NAME.values()))
    count = worker.NATIVE_ENVS
    item = WorkItem(0, task.name, task.name, {"task": task.name, "episodes": 3 * count, "native_envs": count},
                    3 * count)
    queue = WorkQueue(tmp_path / "queue")
    queue.initialize([item])

    def record(index, fingerprint):
        return EvaluationRecord(worker.episode_id(task.name, index), False, 1, 0.1, {
            "initial_state_sha256": fingerprint, "scenario_metadata_sha256": "scene",
            "initial_observation_sha256": f"pixels-{index}",
        })

    kept = [record(index, f"state-{index}") for index in range(count)]
    queue.publish_partial(item, WorkResult(item.item_id, item.group_id, 0, tuple(kept)))
    assert worker.kept_groups(queue, item, task, count, 3 * count) == kept

    class Slots:
        def __init__(self, fingerprints):
            self.fingerprints = fingerprints
            self.resets = []

        def reset(self, identifiers):
            self.resets.append(identifiers)
            # A replay renders the same state with other pixels now and then; only the state counts.
            return [type("State", (), {"initial": {
                "initial_state_sha256": next(self.fingerprints), "scenario_metadata_sha256": "scene",
                "initial_observation_sha256": "other pixels",
            }})() for _ in identifiers]

    same = Slots(iter(f"state-{index}" for index in range(count)))
    assert worker.replay_group(task, same, count, 0, kept)
    assert same.resets == [[record.record_id for record in kept]]
    other = Slots(iter(f"other-{index}" for index in range(count)))
    assert not worker.replay_group(task, other, count, 0, kept)

    # Episodes that are not whole groups in stream order are discarded and the task starts over.
    queue.discard_partial(item)
    queue.publish_partial(item, WorkResult(item.item_id, item.group_id, 0, tuple(kept[1:])))
    assert worker.kept_groups(queue, item, task, count, 3 * count) == []
    assert queue.kept_partial(item) is None


def test_resume_cannot_be_combined_with_hosts(tmp_path, capsys):
    code = cli.main([
        "eval", "toy", "reach", "--policy", "python p.py", "--hosts", "h1,h2",
        "--output-dir", str(tmp_path / "run"), "--resume",
    ])
    assert code == cli.EXIT_USAGE
    assert "--resume cannot be combined with --hosts" in capsys.readouterr().err
