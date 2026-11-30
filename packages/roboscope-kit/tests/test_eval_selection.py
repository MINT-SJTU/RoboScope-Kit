# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""``--tasks`` and ``--episodes`` select episodes of the full evaluation; without them nothing changes."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
from roboscope_kit.runtime.benchmark.registry import benchmark_factory
from roboscope_kit.runtime.benchmark.selection import parse_tasks, select

REPOSITORY = Path(__file__).resolve().parents[3]
BENCHMARKS = [item.value for item in BenchmarkName]
ROBOINF_COUNTS = {"turn_switch": 101, "open_laptop": 160, "place_bottle": 600}


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """Build any benchmark's adapter from its committed manifest, without a simulator runtime."""

    from roboscope_kit.runtime.benchmarks.calvin import adapter as calvin
    from roboscope_kit.runtime.benchmarks.roboinf import factory as roboinf
    from roboscope_kit.runtime.benchmarks.robotwin import factory as robotwin

    sequences = tmp_path / "eval_sequences.json"
    sequences.write_text(json.dumps([[index] for index in range(1000)]))
    monkeypatch.setattr(calvin, "OFFICIAL_EVAL_SEQUENCES_SHA256",
                        hashlib.sha256(sequences.read_bytes()).hexdigest())
    tasks = [task for task, count in ROBOINF_COUNTS.items() for _ in range(count)]
    tasks = tasks[::2] + tasks[1::2]  # a task's cases are not contiguous
    rows = [{"case_id": f"case-{index:03d}", "task": task} for index, task in enumerate(tasks)]
    monkeypatch.setattr(roboinf, "cases", lambda manifest: list(rows))
    validated: list[tuple[int, int]] = []

    def validate(*, generation_dir, tasks, episodes, **_):
        validated.append((len(tasks), episodes))
        return {"generation_digest": generation_dir.name}

    monkeypatch.setattr(robotwin, "validate_seed_cache_generation", validate)
    for name, value in (("ROBOSCOPE_ROBOINF_METHOD", "m"), ("ROBOSCOPE_ROBOINF_JUDGE", sys.executable),
                        ("VK_ICD_FILENAMES", "/nvidia_icd.json"), ("PYTHONPATH", "/inherited"),
                        ("LD_LIBRARY_PATH", "/lib")):
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("ROBOSCOPE_ROBOMIMIC_MODEL_CACHE", raising=False)
    evaluation_config = tmp_path / "evaluation-config.json"

    def load(benchmark):
        manifest = load_benchmark_manifest(REPOSITORY / "benchmarks" / benchmark / "benchmark-manifest.json")
        if benchmark == "calvin":
            manifest.runtime["eval_sequences_path"] = str(sequences)
        if benchmark == "metaworld":
            from roboscope_kit.runtime.benchmarks.metaworld.config import default_evaluation_config

            evaluation_config.write_text(json.dumps(default_evaluation_config()))
        return manifest

    def request(benchmark, suite, **options):
        return BenchmarkRunRequest(**{
            "benchmark": BenchmarkName(benchmark), "suite": suite, "checkpoint_path": Path("/ckpt"),
            "output_dir": tmp_path / "out", "episodes": None, "quick_test": False,
            "evaluation_config_path": evaluation_config, **options,
        })

    def create(benchmark, suite, **options):
        return benchmark_factory(BenchmarkName(benchmark)).create(
            request(benchmark, suite, **options), load(benchmark))

    return SimpleNamespace(load=load, request=request, create=create, validated=validated, tmp=tmp_path)


def _items(adapter) -> dict[str, dict]:
    return {item.item_id: item.to_dict() for item in adapter.work_items()}


# ---------------------------------------------------------------------------------------------------------
# Without --tasks and --episodes: SHA-256 of every suite's work items, metadata and Worker command, full run
# and quick test, recorded from commit dc8a917.

UNCHANGED = {
    "libero": "10a05fced3097b4b791b12d695961f1af76b56bdb34a1bd71f32c34589b5ced8",
    "libero_plus": "3f0537b320cdda3e20efc83198fd84b079f34f6a946fb0ff6922fbbee0a633fa",
    "libero_pro": "5a15248edd05918aef7880500cbba94f32b49c70209e0bd2fae69f39217ce1d7",
    "robocasa": "b9db882c2b0612ba6e62184c31f58518c95387f3fb3d647e31819cc5056d8755",
    "robocasa365": "fea548231faf529163dd7973e31042ee7de07b19799f0d03dad3aee0f14e818c",
    "robotwin": "db0596068fc12dc6bf307fc3e149bf16695c99dbc6f59c464ddbca1e3f50e93f",
    "roboinf": "f374b077da40190c1088c3e10f95fca3c5db1a0696d9e7e1da152116f33cb998",
    "calvin": "1f96ce2fd2ae0ade86bf10bf644ad6e15ee7799ee6b280635137f55e6db5bdcb",
    "metaworld": "373965cc1a6cb8b1ea3bd96e18c4fe877868bbf8c29654785e5408dcdc8847ac",
    "robodojo": "11015351a7c72e6903a289bed934bb3366a0694078b6ab329827c83aa7e47a04",
    "rlbench": "bde136f41a31372737cc4d84edfdbdef0dd78ffecf70976f94c0425c13363b21",
    "robomimic": "0f6bc98cda88bc968e1aa13e48ceaf8f44193e474973340743899d38d73438ea",
    "maniskill": "a29ae04e42b19bb48b4a978544564d68975723607a3b6f36e4ac7fa67aef85be",
    "simpler_env": "9267acf6507e009ed8309e22c9bdd1cb43b7490f890d46833fc27a57408c8d46",
}


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_default_workload_is_unchanged(runtime, benchmark):
    digest = hashlib.sha256()
    action = {"robotwin": "robotwin.qpos-v1", "roboinf": "roboinf.joint14_absolute"}.get(benchmark, "a")
    context = SimpleNamespace(
        worker_id=0, gpu_slot=0, gpu_device="0", replica_id=0, replica_port=1,
        replica_socket=runtime.tmp / "s.sock", queue_dir=runtime.tmp / "q", state_dir=runtime.tmp / "state",
        output_dir=runtime.tmp / "out", execution_contract=SimpleNamespace(
            action_representation=action, image_sizes={}, step_observation_updates=False,
            observation_stride=1))
    for suite in runtime.load(benchmark).supported_suites[BenchmarkName(benchmark)]:
        for quick in (False, True):
            adapter = runtime.create(benchmark, suite, quick_test=quick)
            process = adapter.worker_process(context)
            text = json.dumps([
                [item.to_dict() for item in adapter.work_items()], adapter.metadata(),
                process.command, str(process.cwd), process.env,
            ], sort_keys=True, default=str)
            for path, name in ((sys.executable, "PY"), (os.path.abspath(sys.executable), "PY"),
                               (runtime.tmp, "TMP"), (REPOSITORY, "REPO"), (kit_import_root(), "KIT")):
                text = text.replace(str(path), name)
            digest.update(text.encode())
    assert digest.hexdigest() == UNCHANGED[benchmark]


def test_run_cache_key_is_unchanged_without_tasks(runtime, monkeypatch, tmp_path):
    from roboscope_kit.runtime.benchmark import cli
    from roboscope_kit.runtime.benchmark.run_cache import cache_key

    monkeypatch.setenv("ROBOSCOPE_RUN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(cli, "shard_build", lambda manifest: {"kit_version": "0", "manifest_sha256": "0"})
    monkeypatch.setattr(cli, "gpu_models", lambda devices: ["RTX 4090"])
    monkeypatch.setattr(cli, "cpu_quota", lambda: 20)
    monkeypatch.setattr(cli, "host_memory_limit", lambda: 1)
    (tmp_path / "policy.json").write_text("{}")
    (tmp_path / "ckpt").write_text("")
    manifest = runtime.load("robotwin")

    def open_cache(tasks=None, episodes=None, mode="use"):
        args = SimpleNamespace(
            suite="demo_clean", tasks=tasks, episodes=episodes, quick_test=False, profile=False,
            run_cache=mode, policy_config=tmp_path / "policy.json", cuda_mps=False)
        selected = factory.selection(
            runtime.request("robotwin", "demo_clean", tasks=parse_tasks(tasks), episodes=episodes), manifest)
        plan = SimpleNamespace(evaluation_config=None, gpu_devices=("0",), selection=selected)
        return cli._open_run_cache(args, BenchmarkName.ROBOTWIN, manifest, plan, tmp_path / "ckpt")

    factory = benchmark_factory(BenchmarkName.ROBOTWIN)
    for episodes in (None, 100, 10):  # the fields dc8a917 hashes
        fields = {
            "kit_version": "0", "manifest_sha256": "0", "benchmark": "robotwin", "suite": "demo_clean",
            "episodes": episodes, "evaluation_config": None,
            "checkpoint": cli.checkpoint_identity(tmp_path / "ckpt"), "policy_config": "{}",
            "gpu_models": ["RTX 4090"], "cpu_cores": 20, "host_memory_bytes": 1, "cuda_mps": False,
            "eval_mode": "strict",
        }
        assert open_cache(episodes=episodes).key == cache_key(fields)
    keys = {open_cache(tasks).key for tasks in (None, "click_bell", "click_alarmclock")}
    assert len(keys) == 3
    assert open_cache("click_bell, click_alarmclock").key == open_cache("click_alarmclock,click_bell").key

    # A reduced run borrows the full evaluation's K/g, and says so; a complete one has nothing to borrow.
    assert open_cache(episodes=10).reusable_selection() is None
    full = open_cache()
    full.store(selection={"k": 48, "g": 8, "mode": "dynamic-probe"}, task_seconds={"click_bell": 3.0})
    before = full.path.read_bytes()
    borrowed = open_cache(episodes=10).reusable_selection()
    assert borrowed == {"k": 48, "g": 8, "mode": "dynamic-probe", "full_evaluation": str(full.path)}
    assert open_cache(episodes=10).task_seconds == {}
    assert open_cache(episodes=100).reusable_selection() is None
    assert open_cache(episodes=10, mode="refresh").reusable_selection() is None
    # Its own K/g take over once the borrowed ones failed; the full evaluation's entry is left alone.
    open_cache(episodes=10).forget_selection(borrowed=True)
    assert open_cache(episodes=10).reusable_selection() is None
    open_cache(episodes=10).store(selection={"k": 4, "g": 1, "mode": "dynamic-probe"}, task_seconds={})
    assert open_cache(episodes=10).reusable_selection() == {"k": 4, "g": 1, "mode": "dynamic-probe"}
    open_cache("click_bell", mode="refresh").store(selection={"k": 2, "g": 1}, task_seconds={})
    assert open_cache("click_bell").reusable_selection() == {"k": 2, "g": 1}
    assert full.path.read_bytes() == before


# ---------------------------------------------------------------------------------------------------------
# Selection


@pytest.mark.parametrize("tasks, episodes", [
    (None, 10), (("click_bell",), None), (("click_bell",), 50), (("open_laptop", "adjust_bottle"), 3),
])
@pytest.mark.parametrize("suite", ["demo_clean", "demo_randomized"])
def test_robotwin_takes_the_first_seeds_of_the_formal_generation(runtime, suite, tasks, episodes):
    full = _items(runtime.create("robotwin", suite))
    runtime.validated.clear()
    adapter = runtime.create("robotwin", suite, tasks=tasks, episodes=episodes)
    assert runtime.validated == [(50, 100)]
    expected = {
        item_id: item for item_id, item in full.items()
        if (tasks is None or item["payload"]["task"] in tasks)
        and item["payload"]["episode_start"] < (episodes or 100)
    }
    items = _items(adapter)
    assert list(items) == list(expected)
    assert len(items) == len(tasks or range(50)) * (episodes or 100)
    for item_id, item in items.items():
        # The seed pool's required size is the only payload field that follows the run's episode count.
        assert item["payload"].pop("total_episodes") == (episodes or 100)
        expected[item_id]["payload"].pop("total_episodes")
        assert item["payload"] == expected[item_id]["payload"]
        assert item["payload"]["instruction_seed_limit"] == 100
    assert adapter.config.seed_generation_digest == runtime.create(
        "robotwin", suite).config.seed_generation_digest
    assert [row["task"] for row in adapter.aggregate([])["tasks"]] == list(adapter.config.tasks)


@pytest.mark.parametrize("tasks, episodes, problems", [
    (None, 101, ["robotwin --episodes 101 exceeds the full evaluation: every task has 100"]),
    (("click_bel", "open_laptop", "open_laptop"), 0, [
        "demo_clean has no task 'click_bel'", "repeated task 'open_laptop'", "episodes must be positive",
        "the tasks of demo_clean are adjust_bottle, beat_block_hammer"]),
])
def test_one_error_names_every_problem(runtime, tasks, episodes, problems):
    with pytest.raises(ValueError) as error:
        runtime.create("robotwin", "demo_clean", tasks=tasks, episodes=episodes)
    assert all(problem in str(error.value) for problem in problems)


@pytest.mark.parametrize("text", ["", "a,", " , a"])
def test_empty_task_names_are_refused(text):
    with pytest.raises(ValueError, match="comma-separated"):
        parse_tasks(text)


def test_an_exceeded_episode_count_names_tasks_and_limits(runtime):
    request = runtime.request("robodojo", "arx_x5", episodes=30)
    few = {"short": 25, "long": 50}
    with pytest.raises(ValueError, match="short has 25, long has 50"):
        select(request, few)
    many = {**{f"long{index}": 50 for index in range(10)}, "short": 25}
    with pytest.raises(ValueError, match="evaluation: short has 25$"):
        select(request, many)
    assert select(replace(request, tasks=("long",)), few).counts == {"long": 30}


@pytest.mark.parametrize("options", [
    ["--episodes", "101"], ["--tasks", "no_such_task"], ["--tasks", "click_bell,click_bell"],
])
def test_wrong_tasks_and_episodes_are_refused_before_the_policy_loads(
    runtime, monkeypatch, capsys, tmp_path, options,
):
    from roboscope_kit.runtime.benchmark import cli

    monkeypatch.setattr(cli, "detect_gpu_devices", lambda: ("0",))
    monkeypatch.setattr(cli, "_autotuned_run", lambda *a, **k: pytest.fail("the Policy was loaded"))
    (tmp_path / "policy.json").write_text(json.dumps(
        {"schema_version": 2, "command": [sys.executable, "p.py"], "cwd": str(tmp_path)}))
    code = cli.main([
        "--benchmark", "robotwin", "--suite", "demo_clean", "--checkpoint-source", str(tmp_path),
        "--policy-config", str(tmp_path / "policy.json"), "--output-dir", str(tmp_path / "run"),
        "--benchmark-manifest", str(REPOSITORY / "benchmarks/robotwin/benchmark-manifest.json"), *options])
    assert code == 1
    assert {path.name for path in (tmp_path / "run").iterdir()} == {"errors.jsonl"}
    assert "benchmark failed: " in capsys.readouterr().err
