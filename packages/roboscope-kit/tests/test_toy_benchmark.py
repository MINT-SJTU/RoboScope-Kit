# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""The built-in toy benchmark: its simulator, its adapter, and one real evaluation without a GPU."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from roboscope_kit import BenchmarkName, cli, get_benchmark_spec
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkResult
from roboscope_kit.runtime.benchmark import cli as runtime_cli
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
from roboscope_kit.runtime.benchmark.registry import benchmark_factory
from roboscope_kit.runtime.benchmark.suite_sizes import suite_total_records
from roboscope_kit.runtime.benchmarks.toy.tasks import (
    EPISODES_PER_TASK,
    IMAGE_SIZE,
    TASKS,
    ReachEnv,
    reference_action,
)

REPOSITORY = Path(__file__).resolve().parents[3]
MANIFEST = REPOSITORY / "benchmarks" / "toy" / "benchmark-manifest.json"
EXAMPLE_POLICY = MANIFEST.parent / "reach_policy.py"

ZERO_POLICY = """
import numpy as np
from roboscope_kit import ActionChunk, BenchmarkName, Policy, PolicyCapabilities, run


class ZeroPolicy(Policy):
    def load(self, context):
        return PolicyCapabilities(
            supported_benchmarks=(BenchmarkName.TOY,), required_features=("images.primary",),
            supported_action_chunk_sizes=(3,),
        )

    def act(self, observation):
        assert observation.features["images.primary"].shape == (64, 64, 3)
        return ActionChunk(np.zeros((3, 2), dtype=np.float32))


if __name__ == "__main__":
    run(ZeroPolicy())
"""


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """A host without a GPU, a runtime registry or ROBOSCOPE_HOME, working in ``tmp_path``."""

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("ROBOSCOPE_HOME", raising=False)
    monkeypatch.delenv("ROBOSCOPE_RUN_CACHE_DIR", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _request(tmp_path: Path, **overrides) -> BenchmarkRunRequest:
    values = {
        "benchmark": BenchmarkName.TOY, "suite": "reach", "checkpoint_path": tmp_path,
        "output_dir": tmp_path, "episodes": None, "quick_test": False,
    }
    return BenchmarkRunRequest(**{**values, **overrides})


def _rollout(task, seed: int, controller) -> tuple[bool, int]:
    env = ReachEnv(task)
    env.reset(seed)
    for step in range(task.horizon):
        if env.step(controller(env)):
            return True, step + 1
    return False, task.horizon


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_layouts_are_reproducible_and_inside_the_task(task) -> None:
    for seed in range(EPISODES_PER_TASK):
        first, second = ReachEnv(task), ReachEnv(task)
        first.reset(seed)
        second.reset(seed)
        assert np.array_equal(first.position, second.position)
        assert np.array_equal(first.target, second.target)
        assert first.position.dtype == first.target.dtype == np.float32
        distance = float(np.linalg.norm(first.target - first.position))
        assert task.min_distance - 1e-6 <= distance <= task.max_distance + 1e-6
        assert not first.success()


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_reference_controller_succeeds_and_standing_still_fails(task) -> None:
    for seed in range(EPISODES_PER_TASK):
        success, steps = _rollout(task, seed, lambda env: reference_action(env.position, env.target))
        assert success and steps < task.horizon
        assert _rollout(task, seed, lambda env: np.zeros(2, dtype=np.float32)) == (False, task.horizon)


def test_actions_are_clipped_and_the_point_stays_in_the_square() -> None:
    env = ReachEnv(TASKS[0])
    env.reset(0)
    start = env.position.copy()
    env.step(np.array([100.0, -100.0]))
    assert np.allclose(env.position - start, [0.05, -0.05], atol=1e-6)
    for _ in range(100):
        env.step(np.array([1.0, 1.0]))
    assert np.array_equal(env.position, np.ones(2, dtype=np.float32))


def test_render_draws_the_target_and_the_point() -> None:
    env = ReachEnv(TASKS[2])
    env.reset(3)
    image = env.render()
    assert image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3) and image.dtype == np.uint8

    def pixel(point) -> tuple[int, ...]:
        column = int(round(float(point[0]) * (IMAGE_SIZE - 1)))
        row = int(round((1.0 - float(point[1])) * (IMAGE_SIZE - 1)))
        return tuple(int(value) for value in image[row, column])

    assert pixel(env.target) == (220, 40, 40)
    assert pixel(env.position) == (40, 80, 220)
    assert tuple(int(value) for value in image[0, 0]) == (255, 255, 255)


def test_spec_and_suite_size() -> None:
    spec = get_benchmark_spec("toy", "reach")
    assert [feature.name for feature in spec.features] == [
        "images.primary", "state.proprioception", "state.target", "language.instruction",
    ]
    assert spec.action.dimension == 2
    assert suite_total_records("toy", "reach") == len(TASKS) * EPISODES_PER_TASK


def test_adapter_workload_and_aggregation(tmp_path) -> None:
    manifest = load_benchmark_manifest(MANIFEST)
    factory = benchmark_factory(BenchmarkName.TOY)
    adapter = factory.create(_request(tmp_path), manifest)
    items = adapter.work_items()
    assert len(items) == len(TASKS) * EPISODES_PER_TASK
    assert len({item.item_id for item in items}) == len(items)
    assert len(factory.create(_request(tmp_path, quick_test=True), manifest).work_items()) == 1
    assert len(factory.create(_request(tmp_path, episodes=2), manifest).work_items()) == 2 * len(TASKS)
    with pytest.raises(ValueError, match="episodes per task"):
        factory.create(_request(tmp_path, episodes=EPISODES_PER_TASK + 1), manifest)
    with pytest.raises(ValueError, match="does not support suite"):
        factory.create(_request(tmp_path, suite="push"), manifest)

    def result(task, seed: int, success: bool, steps: int) -> WorkResult:
        record = EvaluationRecord(
            record_id=f"{task.name}-seed-{seed:04d}", success=success, steps=steps, elapsed_s=0.0,
            metadata={"task": task.name, "seed": seed},
        )
        return WorkResult(
            item_id=record.record_id, group_id=task.name, worker_id=0, records=(record,), metadata={},
        )

    near = TASKS[0]
    rows = adapter.aggregate([result(near, 0, True, 3), result(near, 1, False, near.horizon)])["tasks"]
    assert rows[0] == {"task": near.name, "episodes": 2, "successes": 1, "success_rate": 0.5}
    assert rows[1]["episodes"] == 0
    with pytest.raises(RuntimeError, match="failed before"):
        adapter.aggregate([result(near, 0, False, 3)])
    with pytest.raises(RuntimeError, match="duplicate"):
        adapter.aggregate([result(near, 0, True, 3), result(near, 0, True, 3)])


def test_self_test_checks_every_episode(tmp_path) -> None:
    report = benchmark_factory(BenchmarkName.TOY).self_test(load_benchmark_manifest(MANIFEST), tmp_path)
    assert report["episodes_verified"] == len(TASKS) * EPISODES_PER_TASK


def test_eval_plan_uses_the_shipped_manifest_and_checkpoint(isolated) -> None:
    args = cli.build_parser().parse_args(["eval", "toy", "reach", "--policy", str(EXAMPLE_POLICY)])
    invocation = cli.plan_eval(args)
    # An installed package ships its own copy; a source tree uses the repository's.
    shipped = cli.shipped_benchmark_dir(BenchmarkName.TOY, cli.MANIFEST_NAME)
    assert shipped is not None
    assert (shipped / cli.MANIFEST_NAME).read_bytes() == MANIFEST.read_bytes()
    assert invocation.manifest == shipped / cli.MANIFEST_NAME
    argv = invocation.argv
    assert argv[argv.index("--benchmark-manifest") + 1] == str(shipped / cli.MANIFEST_NAME)
    assert argv[argv.index("--checkpoint-source") + 1] == str(shipped / "checkpoint")
    assert (shipped / "checkpoint" / "controller.json").is_file()
    own = isolated / "my-checkpoint"
    args = cli.build_parser().parse_args(
        ["eval", "toy", "reach", "--policy", str(EXAMPLE_POLICY), "--checkpoint", str(own)]
    )
    argv = cli.plan_eval(args).argv
    assert argv[argv.index("--checkpoint-source") + 1] == str(own)


def test_other_benchmarks_still_require_a_checkpoint(isolated, capsys) -> None:
    assert cli.main(["eval", "libero", "libero_10", "--policy", str(EXAMPLE_POLICY)]) == cli.EXIT_USAGE
    assert "--checkpoint PATH" in capsys.readouterr().err


def test_build_installs_and_registers_the_runtime(isolated, capsys) -> None:
    runtime = isolated / "sim" / "toy"
    assert cli.main(["build", "toy", str(runtime)]) == cli.EXIT_OK
    assert (runtime / cli.MANIFEST_NAME).read_bytes() == MANIFEST.read_bytes()
    assert (runtime / "checkpoint" / "controller.json").is_file()
    assert (runtime / "reach_policy.py").read_bytes() == EXAMPLE_POLICY.read_bytes()
    assert (runtime / ".gitignore").read_text(encoding="utf-8") == cli.RUNTIME_GITIGNORE_TEXT
    assert f"eval toy reach --policy {runtime / 'reach_policy.py'}" in capsys.readouterr().out
    assert cli.registered_runtimes() == {"toy": str(runtime)}
    # A rebuild refreshes the directory and keeps the Policy and .gitignore the user edited.
    (runtime / "reach_policy.py").write_text("# edited\n", encoding="utf-8")
    (runtime / ".gitignore").write_text("# custom\n", encoding="utf-8")
    (runtime / cli.MANIFEST_NAME).write_text("{}", encoding="utf-8")
    assert cli.main(["build", "toy", str(runtime)]) == cli.EXIT_OK
    assert (runtime / "reach_policy.py").read_text(encoding="utf-8") == "# edited\n"
    assert (runtime / ".gitignore").read_text(encoding="utf-8") == "# custom\n"
    assert (runtime / cli.MANIFEST_NAME).read_bytes() == MANIFEST.read_bytes()
    (runtime / "reach_policy.py").unlink()
    assert cli.main(["build", "toy", str(runtime)]) == cli.EXIT_OK
    capsys.readouterr()

    args = cli.build_parser().parse_args(["eval", "toy", "reach", "--policy", str(EXAMPLE_POLICY)])
    argv = cli.plan_eval(args).argv
    assert argv[argv.index("--benchmark-manifest") + 1] == str(runtime / cli.MANIFEST_NAME)
    assert argv[argv.index("--checkpoint-source") + 1] == str(runtime / "checkpoint")
    assert cli.main(["check", "toy", "--output-dir", str(isolated / "check")]) == cli.EXIT_OK
    assert f"check toy: runtime {runtime} passed" in capsys.readouterr().out
    report = json.loads((isolated / "check" / "self-test.json").read_text(encoding="utf-8"))
    assert report["episodes_verified"] == len(TASKS) * EPISODES_PER_TASK

    # A registered runtime that was deleted falls back to the package's copy.
    shutil.rmtree(runtime)
    shipped = cli.shipped_benchmark_dir(BenchmarkName.TOY, cli.MANIFEST_NAME)
    assert cli.plan_eval(args).manifest == shipped / cli.MANIFEST_NAME


def test_built_policy_runs_from_the_install_directory(isolated) -> None:
    runtime = isolated / "sim" / "toy"
    assert cli.main(["build", "toy", str(runtime)]) == cli.EXIT_OK
    output = _evaluate(runtime / "reach_policy.py", isolated / "run")
    assert output["result"]["successes"] == len(TASKS) * EPISODES_PER_TASK


def test_readme_shows_the_shipped_policy() -> None:
    readme = (MANIFEST.parent / "README.md").read_text(encoding="utf-8")
    source = EXAMPLE_POLICY.read_text(encoding="utf-8")
    assert source[source.index("import json"):] in readme


def test_build_uses_roboscope_home(isolated, monkeypatch) -> None:
    monkeypatch.setenv("ROBOSCOPE_HOME", str(isolated / "home"))
    assert cli.main(["build", "toy"]) == cli.EXIT_OK
    assert (isolated / "home" / "benchmarks" / "toy" / cli.MANIFEST_NAME).is_file()


def test_build_without_a_directory_uses_the_default_home(isolated, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(isolated / "user"))
    assert cli.main(["build", "toy"]) == cli.EXIT_OK
    runtime = isolated / "user" / ".roboscope" / "benchmarks" / "toy"
    assert (runtime / cli.MANIFEST_NAME).is_file()
    assert (runtime / "reach_policy.py").is_file()
    assert cli.registered_runtimes() == {"toy": str(runtime)}
    assert f"--policy {runtime / 'reach_policy.py'}" in capsys.readouterr().out
    output = _evaluate(runtime / "reach_policy.py", isolated / "run")
    assert output["result"]["successes"] == len(TASKS) * EPISODES_PER_TASK


def test_no_gpu_is_detected_without_the_nvidia_driver(monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing)
    assert runtime_cli.detect_gpu_devices() == ()


def _evaluate(policy: Path, output_dir: Path, *options: str) -> dict:
    arguments = ["eval", "toy", "reach", "--policy", str(policy), "--output-dir", str(output_dir), *options]
    assert cli.main(arguments) == cli.EXIT_OK
    return json.loads((output_dir / "result.json").read_text(encoding="utf-8"))


def test_quick_start_policy_solves_every_episode_without_a_gpu(isolated) -> None:
    output = _evaluate(EXAMPLE_POLICY, isolated / "run")
    assert output["result"]["episodes"] == output["result"]["successes"] == len(TASKS) * EPISODES_PER_TASK
    assert output["official_result"]["formal"] is True
    assert [row["successes"] for row in output["official_result"]["tasks"]] == [EPISODES_PER_TASK] * 3
    assert output["autotune"] == {"k": 4, "g": 1, "mode": "fixed"}


def test_a_policy_that_stands_still_fails_every_episode(isolated) -> None:
    policy = isolated / "zero_policy.py"
    policy.write_text(ZERO_POLICY, encoding="utf-8")
    output = _evaluate(policy, isolated / "run", "--episodes", "2")
    assert (output["result"]["episodes"], output["result"]["successes"]) == (2 * len(TASKS), 0)
    assert output["official_result"]["formal"] is False


def test_rerun_failed_episodes_keeps_source_and_record_ids(isolated) -> None:
    policy = isolated / "zero_policy.py"
    policy.write_text(ZERO_POLICY, encoding="utf-8")
    source_dir = isolated / "source"
    source = _evaluate(policy, source_dir, "--episodes", "2", "--run-cache", "off")
    original_result = (source_dir / "result.json").read_bytes()
    assert source["result"]["successes"] == 0

    nested_output = source_dir / "nested"
    assert cli.main([
        "eval", "toy", "reach", "--policy", str(EXAMPLE_POLICY),
        "--rerun-failed", str(source_dir), "--output-dir", str(nested_output),
    ]) == cli.EXIT_FAILED
    assert not nested_output.exists()

    failed_dir = isolated / "failed-rerun"
    failed = _evaluate(policy, failed_dir, "--rerun-failed", str(source_dir / "result.json"))
    assert failed["result"]["episodes"] == 2 * len(TASKS)
    assert failed["result"]["successes"] == 0
    assert _records(failed_dir) == _records(source_dir)
    assert failed["selection"]["source_workload"] == {
        "tasks": None, "episodes": 2, "quick_test": False,
    }

    rerun_dir = isolated / "rerun"
    rerun = _evaluate(EXAMPLE_POLICY, rerun_dir, "--rerun-failed", str(failed_dir))
    assert rerun["result"]["episodes"] == rerun["result"]["successes"] == 2 * len(TASKS)
    assert set(rerun["record_success"]) == set(source["record_success"])
    assert rerun["selection"]["executed_record_ids"] == list(source["record_success"])
    assert rerun["selection"]["partial"] is True
    assert rerun["selection"]["formal"] is False
    assert rerun["selection"]["source_run"] == str(failed_dir)
    assert rerun["official_result"]["formal"] is False
    assert rerun["run_cache"]["mode"] == "off"
    assert (source_dir / "result.json").read_bytes() == original_result

    zero_dir = isolated / "zero"
    zero = _evaluate(EXAMPLE_POLICY, zero_dir, "--rerun-failed", str(rerun_dir))
    assert zero["result"]["episodes"] == 0
    assert zero["selection"]["executed_record_ids"] == []
    assert not (zero_dir / "queue").exists()
    assert zero["record_success"] == {}
    repeated = _evaluate(EXAMPLE_POLICY, isolated / "zero-again", "--rerun-failed", str(zero_dir))
    assert repeated["record_success"] == {}
    assert repeated["result"]["episodes"] == 0


def test_an_error_in_act_is_named_in_the_summary(isolated, capsys) -> None:
    policy = isolated / "broken_policy.py"
    source = EXAMPLE_POLICY.read_text(encoding="utf-8")
    marker = "        position = observation"
    assert marker in source
    policy.write_text(
        source.replace(marker, f'        raise KeyError("no such model output")\n{marker}'), encoding="utf-8",
    )
    code = cli.main(["eval", "toy", "reach", "--policy", str(policy), "--output-dir", str(isolated / "run")])
    assert code == cli.EXIT_FAILED
    # The terminal carries the cause in one line; the traceback is in the error record.
    stderr = capsys.readouterr().err
    assert "Traceback (most recent call last)" not in stderr
    summary = stderr.splitlines()[-1]
    assert "KeyError" in summary and "no such model output" in summary
    assert "(PolicyRemoteError: " in summary or "(RuntimeError: " in summary or "(policy " in summary
    records = (isolated / "run" / "errors.jsonl").read_text(encoding="utf-8").splitlines()
    assert "Traceback (most recent call last)" in json.loads(records[-1])["traceback"]


def test_default_run_directory_keeps_a_git_checkout_clean(isolated, monkeypatch) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    checkout = isolated / "checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    monkeypatch.chdir(checkout)
    evaluate = ["eval", "toy", "reach", "--policy", str(EXAMPLE_POLICY), "--episodes", "1"]
    assert cli.main(evaluate) == cli.EXIT_OK
    assert cli.main(["check", "toy"]) == cli.EXIT_OK
    runs = checkout / cli.RUNS_DIR_NAME
    assert (runs / ".gitignore").read_text(encoding="utf-8") == cli.RUNS_GITIGNORE_TEXT
    (evaluation,) = runs.glob("toy-reach-*")
    (check,) = runs.glob("toy-self-test-*")
    assert (evaluation / "result.json").is_file() and (check / "self-test.json").is_file()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"], cwd=checkout, check=True,
        capture_output=True, text=True,
    ).stdout
    assert status == ""


def test_check_passes(isolated) -> None:
    assert cli.main(["check", "toy", "--output-dir", str(isolated / "check")]) == cli.EXIT_OK
    report = json.loads((isolated / "check" / "self-test.json").read_text(encoding="utf-8"))
    assert report["episodes_verified"] == len(TASKS) * EPISODES_PER_TASK


# Half of the layouts are solved at full speed, the others are not solved at all or only slowly.
MIXED_POLICY = """
import numpy as np
from roboscope_kit import ActionChunk, BenchmarkName, Policy, PolicyCapabilities, run


class MixedPolicy(Policy):
    def load(self, context):
        self.speed = {}
        return PolicyCapabilities(
            supported_benchmarks=(BenchmarkName.TOY,), required_features=("state.target",),
            supported_action_chunk_sizes=(1,),
        )

    def reset(self, context):
        self.speed[context.episode_id] = (1.0, 0.0, 0.6)[context.metadata["seed"] % 3]

    def act(self, observation):
        features = observation.features
        delta = (features["state.target"] - features["state.proprioception"]) / 0.05
        speed = self.speed[observation.episode_id]
        return ActionChunk((np.clip(delta, -1, 1) * speed).astype(np.float32).reshape(1, 2))


if __name__ == "__main__":
    run(MixedPolicy())
"""


def _records(output_dir: Path) -> dict[str, tuple]:
    found = {}
    for path in (output_dir / "queue" / "completed").glob("*.json"):
        for row in json.loads(path.read_text(encoding="utf-8"))["records"]:
            found[row["record_id"]] = (row["success"], row["steps"], row["metadata"])
    return found


def test_reduced_runs_reproduce_the_full_evaluations_episodes(isolated, capsys) -> None:
    policy = isolated / "mixed_policy.py"
    policy.write_text(MIXED_POLICY, encoding="utf-8")

    def evaluate(name: str, *words: str) -> tuple[dict, dict[str, tuple], str]:
        capsys.readouterr()
        # Neither a suite nor a checkpoint: toy has one suite and ships its checkpoint.
        code = cli.main(
            ["eval", "toy", "--policy", str(policy), "--output-dir", str(isolated / name), *words]
        )
        output = capsys.readouterr()
        assert code == cli.EXIT_OK, output.err
        assert "no suite given, running reach" in output.err
        (line,) = output.out.splitlines()
        return json.loads((isolated / name / "result.json").read_text()), _records(isolated / name), line

    result, full, line = evaluate("full")
    assert result["selection"] == {"partial": False, "episodes": 30, "full_episodes": 30}
    assert "partial" not in line and result["official_result"]["formal"] is True
    # The comparison below can tell episodes apart: successes, failures and different step counts.
    assert {row[0] for row in full.values()} == {True, False}
    assert len({row[1] for row in full.values()}) > 5

    near, mid, far = (task.name for task in TASKS)
    for name, words, tasks, episodes in (
        ("a", ["--tasks", f"{far}, {near}", "--episodes", "3"], [near, far], 3),
        ("b", ["--tasks", mid], [mid], 10),
        ("c", ["--episodes", "4"], [near, mid, far], 4),
        ("d", ["--tasks", f"{mid},{far},{near}", "--episodes", "10"], [near, mid, far], 10),
        ("e", ["--quick-test", "--tasks", f"{far},{mid}"], [mid], 1),
    ):
        result, part, line = evaluate(name, *words)
        assert set(part) == {f"{task}-seed-{seed:04d}" for task in tasks for seed in range(episodes)}
        assert part == {record_id: full[record_id] for record_id in part}
        partial = len(part) < len(full)
        assert result["selection"]["partial"] is partial
        assert result["official_result"]["formal"] is not partial
        assert (f"[partial: {len(part)} of 30 episodes]" in line) is partial
        assert [row["task"] for row in result["official_result"]["tasks"]] == tasks

    words = ["--tasks", f"{far},{near}", "--episodes", "3"]
    for index in "01":
        evaluate(f"shard-{index}", *words, "--shard-index", index, "--shard-count", "2", "--run-cache", "off")
    merge = ["merge", "toy", "reach", *[f"--shard-dir={isolated / f'shard-{index}'}" for index in "01"]]
    assert cli.main([*merge, *words, "--output-dir", str(isolated / "merged")]) == cli.EXIT_OK
    assert {**_records(isolated / "shard-0"), **_records(isolated / "shard-1")} == _records(isolated / "a")
    assert cli.main([*merge, "--episodes", "3", "--output-dir", str(isolated / "bad")]) == cli.EXIT_FAILED


@pytest.mark.parametrize("options, problem", [
    (["--episodes", "11"], "every task has 10"),
    (["--tasks", "reach_up"], "the tasks of reach are reach_near, reach_mid, reach_far"),
])
def test_a_wrong_selection_is_named_in_one_line(isolated, capsys, options, problem) -> None:
    code = cli.main(["eval", "toy", "--policy", str(EXAMPLE_POLICY), "--output-dir", str(isolated / "run"),
                     *options])
    assert code == cli.EXIT_FAILED
    error = capsys.readouterr().err
    assert "Traceback" not in error and problem in error.splitlines()[-1]
    assert [path.name for path in (isolated / "run").iterdir()] == ["errors.jsonl"]


def test_same_mixed_policy_reruns_only_failures_with_identical_success_and_steps(isolated):
    policy = isolated / "mixed-rerun-policy.py"
    policy.write_text(MIXED_POLICY)
    source_dir, rerun_dir = isolated / "mixed-source", isolated / "mixed-rerun"
    source = _evaluate(policy, source_dir, "--episodes", "4", "--run-cache", "off")
    records = _records(source_dir)
    assert {record[0] for record in records.values()} == {True, False}
    original = {path: path.read_bytes() for path in source_dir.rglob("*") if path.is_file()}
    result = _evaluate(policy, rerun_dir, "--rerun-failed", str(source_dir))
    expected = {key: value for key, value in records.items() if not value[0]}
    assert _records(rerun_dir) == expected
    assert set(result["record_success"]) == set(expected)
    assert set(result["selection"]["failed_record_ids"]) == set(expected)
    assert result["runtime"]["concurrency"] == 3  # manifest K=4, capped to three failed items
    assert result["selection"]["granularity"] == "episode"
    assert result["selection"]["source_kind"] == "run"
    assert source["result"]["episodes"] > result["result"]["episodes"]
    assert original == {path: path.read_bytes() for path in source_dir.rglob("*") if path.is_file()}


def test_merge_writes_ledger_and_is_a_rerun_source_without_queues(isolated):
    from roboscope_kit.runtime.benchmark.shard_merge import merge_shards
    from roboscope_kit.runtime.benchmark.shard_reduce import merge_shard_results

    policy = isolated / "mixed-merge-policy.py"
    policy.write_text(MIXED_POLICY)
    directories = [isolated / f"shard-{i}" for i in range(2)]
    for index, directory in enumerate(directories):
        _evaluate(
            policy, directory, "--episodes", "3", "--run-cache", "off",
            "--shard-index", str(index), "--shard-count", "2",
        )
    merged = merge_shards(
        benchmark=BenchmarkName.TOY, suite="reach", episodes=3, manifest_path=MANIFEST,
        shard_dirs=directories,
    )
    reduced = merge_shard_results([
        json.loads((directory / "result.json").read_text()) for directory in directories
    ])
    assert reduced["record_success"] == merged["record_success"]
    merged_dir = isolated / "merged"
    merged_dir.mkdir()
    (merged_dir / "result.json").write_text(json.dumps(merged))
    all_records = {key: value for directory in directories for key, value in _records(directory).items()}
    assert merged["record_success"] == {key: value[0] for key, value in all_records.items()}
    rerun_dir = isolated / "merged-rerun"
    result = _evaluate(policy, rerun_dir, "--rerun-failed", str(merged_dir))
    assert result["selection"]["source_kind"] == "merge"
    assert _records(rerun_dir) == {key: value for key, value in all_records.items() if not value[0]}
    assert set(path.name for path in merged_dir.iterdir()) == {"result.json"}
