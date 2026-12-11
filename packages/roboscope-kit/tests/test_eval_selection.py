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

import numpy as np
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
    from roboscope_kit.runtime.benchmarks.libero_max import factory as libero_max
    from roboscope_kit.runtime.benchmarks.libero_max import protocol as libero_max_proto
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
    max_rows = [
        {
            "case_id": f"max-{idx:03d}",
            "task_suite_name": libero_max_proto.LIBERO_MAX_BASE_SUITES[idx % 4],
            "scenario": {"change_type": event, "scenario_id": f"s-{idx}", "seed": idx},
            "substrate_variant": {"benchmark": "LIBERO-PRO"} if idx % 10 < 3 else None,
        }
        for idx, event in enumerate(libero_max_proto.LIBERO_MAX_EVENTS * 2)
    ]
    monkeypatch.setattr(libero_max, "load_cases", lambda manifest, suite: list(max_rows))
    validated: list[tuple[int, int]] = []

    def validate(*, generation_dir, tasks, episodes, **_):
        validated.append((len(tasks), episodes))
        return {"generation_digest": generation_dir.name}

    monkeypatch.setattr(robotwin, "validate_seed_cache_generation", validate)
    for name, value in (("VK_ICD_FILENAMES", "/nvidia_icd.json"), ("PYTHONPATH", "/inherited"),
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
# Without --tasks and --episodes: SHA-256 of every suite's work items, metadata and Worker command, for the
# full run, the quick test and two autotune probes, recorded from commit dc8a917 (RoboInF: 8b6304ac,
# toy: 9c2fdcd8).

UNCHANGED = {
    "libero": "a72a88669875526029e1b59dfe833f0a8e331b6d205c115c3e34494e890caf61",
    "libero_plus": "40af4cadefab4d6478711a3f859d608533740009d85c2957141c9ac02755b3bd",
    "libero_pro": "24c8c8b1b3156a5a7bf99c641d3ebb3e2b872ae5074b8efa01cb8a2039abae31",
    "libero_pro_2": "22c935a1b8ddae31c0a9cebddaf5212acf1f92b1208e1e7d7d5ea183c82e9ef5",
    "libero_max": "4799a0341f3b933d9a8c01dd61feeb2c232e1281f77a1660bdbb3e94cb1db9d0",
    "vla_arena": "2f2e173e15a868c9b1ef6db660d9d3c4cf7c7f083baae1b55a6aa55e3da7b399",
    "robocasa": "f7d269ceb815a2b9c3a9e8909f787c53bae71dd6051b01a9aa68cbc573187a91",
    "robocasa365": "5469ead7f76330e086e3552ae7484be0c76c4d68562c2b462c54e48bf246a67a",
    "robotwin": "d9e479fed80938fe73852de93e5923f0151837dabd7c785b9a6b626a1f7e8884",
    "roboinf": "453a021a533a4f51ba41aab63ce0b1d17d64f46e39b94934c8167b8c316ce5ae",
    "calvin": "6d955dc59b9924f9ec78ccb5f7b85210b72137d5fb73099b1e14f517d2de143d",
    "metaworld": "762c688f13fc5d91306264980c2a5925cff667e4d0a109bb083a67a7f9089911",
    "robodojo": "2a28b2590600f0d1b4762d43c39cf9b9ef724ca6e1b502c8291cbf97dac9efda",
    "rlbench": "545dca0931f3505e281b706f93b2b42021a8e510d3b5ba2a349e44be1b469162",
    "robomimic": "0104298793eaccb7359838e0b869628847f1ef8df44e4af2f7c959c3a98cb6e5",
    "maniskill": "9d66701aade089ece6c7e53321579ed5dd502e6d3e53e56ad1818b07a3038f99",
    "simpler_env": "5a68f5200fec32be39eee080a067c9f192b85d5f93af3909e7f188c1a1e404e0",
    "toy": "fc1be5da4bf1d62d2075082be24434a7febff78b3b3df19b31b4c4c0a8d87ff9",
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
            observation_stride=1, policy_name=None))
    for suite in runtime.load(benchmark).supported_suites[BenchmarkName(benchmark)]:
        factory, manifest = benchmark_factory(BenchmarkName(benchmark)), runtime.load(benchmark)
        request = runtime.request(benchmark, suite)
        for adapter in (
            factory.create(request, manifest), factory.create(replace(request, quick_test=True), manifest),
            *(factory.create_probe(request, manifest, concurrency) for concurrency in (1, 8)),
        ):
            process = adapter.worker_process(context)
            text = json.dumps([
                [item.to_dict() for item in adapter.work_items()], adapter.metadata(),
                process.command, str(process.cwd), process.env,
            ], sort_keys=True, default=str)
            for path, name in ((sys.executable, "PY"), (os.path.abspath(sys.executable), "PY"),
                               (runtime.tmp, "TMP"), (kit_import_root(), "KIT"), (REPOSITORY, "REPO")):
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


def _episodes(benchmark: str, adapter) -> list[tuple]:
    """(task, whatever fixes the episode's inputs) of every episode, in work-item order."""

    found: list[tuple] = []
    for item in adapter.work_items():
        p, task = item.payload, item.group_id
        if benchmark.startswith("libero"):
            start = p["start_episode"]
            rows = [(str(p["task_id"]), start + index) for index in range(p["num_trials"])]
        elif benchmark == "calvin":
            rows = [(adapter.config.suite, p["start_sequence"] + i) for i in range(p["num_sequences"])]
        elif benchmark == "maniskill":
            rows = [(task, p["episode_start"] + i, seed) for i, seed in enumerate(p["seeds"])]
        elif benchmark == "rlbench":
            segments = p.get("segments", [p])
            rows = [(row["task"], index) for row in segments for index in row["episodes"]]
        elif benchmark == "robodojo":
            rows = [(p["task"], p["seed"], p["start"] + index) for index in range(p["count"])]
        elif benchmark == "roboinf":
            rows = [(task, item.item_id)]
        elif benchmark in ("robomimic", "toy"):
            rows = [(task, seed) for seed in p["seeds"]]
        elif benchmark == "simpler_env":
            rows = [(task, p["variant"], index) for index in p["indices"]]
        elif benchmark == "robotwin":
            rows = [(p["task"], p["seed"], p["episode_start"], p["instruction_seed_limit"])]
        else:  # One item per task, whose episodes follow from the payload and their index.
            fixed = sorted((key, value) for key, value in p.items() if key != "episodes")
            rows = [(task, tuple(fixed), index) for index in range(p["episodes"])]
        assert len(rows) == item.expected_results
        found += rows
    return found


# benchmark, suite, two tasks out of suite order, episodes per task, a count that is refused and why
SUBSETS = [
    ("libero", "libero_10", ("7", "2"), 10, 51, "every task has 50"),
    ("libero_plus", "libero_goal", ("2590", "0"), 1, 2, "every task has 1"),
    ("libero_pro", "libero_goal_task", ("9", "0"), 5, 51, "every task has 50"),
    ("calvin", "task_D_D", None, 10, 1001, "task_D_D has 1000"),
    ("maniskill", "tabletop_state_v1", None, 10, 15, "a multiple of 10"),
    ("metaworld", "mt50", ("window-open-v3", "assembly-v3"), 10, 51, "every task has 50"),
    ("rlbench", "peract_18", ("turn_tap", "open_drawer"), 3, 26, "every task has 25"),
    ("robocasa", "tabletop", ("PosttrainTrayToPot", "PosttrainPlateToBowl"), 5, 51, "every task has 50"),
    ("robocasa365", "target50", None, 10, 7, "a multiple of 5"),
    ("robodojo", "arx_x5", ("stack_bowls", "align_blocks"), 25, 26, "arrange_largest_number has 25"),
    ("roboinf", "test", ("place_bottle", "turn_switch"), 7, 102, "turn_switch has 101, open_laptop has 160"),
    ("robomimic", "ph_low_dim", ("square", "can"), 10, 51, "every task has 50"),
    ("robotwin", "demo_clean", ("open_laptop", "click_bell"), 10, 101, "every task has 100"),
    ("toy", "reach", ("reach_far", "reach_near"), 4, 11, "every task has 10"),
    ("simpler_env", "google_robot_visual_matching", None, 2, 0, "must be positive"),
]


@pytest.mark.parametrize("benchmark, suite, tasks, episodes, refused, reason", SUBSETS)
def test_a_reduced_run_takes_the_full_evaluations_first_episodes(
    runtime, benchmark, suite, tasks, episodes, refused, reason,
):
    factory, manifest = benchmark_factory(BenchmarkName(benchmark)), runtime.load(benchmark)
    full_adapter = runtime.create(benchmark, suite)
    full = _episodes(benchmark, full_adapter)
    names = list(factory.selection(runtime.request(benchmark, suite), manifest).full)
    assert set(names) == {row[0] for row in full}
    tasks = tasks or (names[-1], names[0])
    selections = [(None, episodes)]
    if benchmark != "calvin":
        selections += [(tasks, None), (tasks, episodes), (tuple(names), None)]
    for chosen, count in selections:
        request = runtime.request(benchmark, suite, tasks=chosen, episodes=count)
        adapter = factory.create(request, manifest)
        rank: dict = {}
        expected = []
        for row in full:
            # SimplerEnv counts the episodes of each variant, every other benchmark those of each task.
            key = row[:2] if benchmark == "simpler_env" else row[0]
            rank[key] = rank.get(key, -1) + 1
            if (chosen is None or row[0] in chosen) and (count is None or rank[key] < count):
                expected.append(row)
        actual = _episodes(benchmark, adapter)
        if benchmark == "rlbench":  # Its full evaluation is one item in the native evaluator's order.
            actual, expected = sorted(actual), sorted(expected)
        assert actual == expected and actual
        described = factory.selection(request, manifest).describe()
        assert described["episodes"] == len(actual) and described["full_episodes"] == len(full)
        assert described["partial"] == (len(actual) != len(full))
        # A run is formal only when it is complete, and no task is listed that did not run.
        metadata = adapter.metadata()
        for flag in ("formal", "full_profile", "full_suite", "complete_named_suite", "formal_selection"):
            assert not (metadata.get(flag) and described["partial"])
        if benchmark not in ("calvin", "maniskill", "metaworld", "roboinf", "rlbench"):
            rows = adapter.aggregate([])["tasks"]
            assert {str(row.get("task", row.get("task_id"))) for row in rows} == {row[0] for row in actual}
        assert set(described) >= {"partial", "episodes", "full_episodes"}
        assert ("tasks" in described) == (described["partial"] and {*names} != {row[0] for row in actual})
    if benchmark == "calvin":
        with pytest.raises(ValueError, match="calvin does not take --tasks"):
            runtime.create(benchmark, suite, tasks=("task_D_D",))
    else:
        quick = _episodes(benchmark, runtime.create(benchmark, suite, tasks=tasks, quick_test=True))
        assert {row[0] for row in quick} == {next(name for name in names if name in tasks)}
        if benchmark != "robotwin":  # Its quick test draws instructions without the protocol, as before.
            assert set(quick) <= set(full)
        # Autotune probes the same episodes whatever is selected.
        probes = [factory.create_probe(runtime.request(benchmark, suite, tasks=value), manifest, 2)
                  for value in (None, tasks)]
        assert _items(probes[0]) == _items(probes[1])
    with pytest.raises(ValueError, match=reason):
        runtime.create(benchmark, suite, episodes=refused)


@pytest.mark.parametrize("benchmark, default, reason", [
    ("metaworld", 60, "every task has 50"), ("metaworld", 0, "must be positive"),
    ("rlbench", 30, "every task has 25"), ("robomimic", 60, "every task has 50"),
    ("calvin", 1001, "task_D_D has 1000"), ("robocasa365", 55, "every task has 50"),
    ("robocasa365", 7, "must be a multiple of 5"), ("robotwin", 101, "every task has 100"),
    ("libero_pro", 51, "every task has 50"), ("libero", 51, "every task has 50"),
    ("libero_plus", 2, "every task has 1"), ("robocasa", 51, "every task has 50"),
    ("toy", 11, "every task has 10"),
])
def test_a_wrong_manifest_default_is_refused_before_the_policy_loads(
    runtime, monkeypatch, capsys, benchmark, default, reason,
):
    from roboscope_kit.runtime.benchmark import cli

    manifest = runtime.load(benchmark)
    manifest.defaults["episodes"] = default
    factory = benchmark_factory(BenchmarkName(benchmark))
    request = runtime.request(benchmark, manifest.supported_suites[BenchmarkName(benchmark)][0])
    refused = f"{benchmark} manifest defaults.episodes {default} exceeds" if "has" in reason else reason
    for attempt in (factory.selection, factory.create):
        with pytest.raises(ValueError, match=refused) as error:
            attempt(request, manifest)
        assert reason in str(error.value) and "manifest defaults.episodes" in str(error.value)
    # An explicit count and a quick test do not use the default.
    factory.selection(replace(request, episodes=5 if benchmark != "libero_plus" else 1), manifest)
    factory.selection(replace(request, quick_test=True), manifest)
    # The command refuses it before it would load the Policy.
    monkeypatch.setattr(cli, "detect_gpu_devices", lambda: ("0",))
    monkeypatch.setattr(cli, "_autotuned_run", lambda *a, **k: pytest.fail("the Policy was loaded"))
    monkeypatch.setattr(cli, "load_benchmark_manifest", lambda path: manifest)
    (runtime.tmp / "policy.json").write_text(json.dumps(
        {"schema_version": 2, "command": [sys.executable, "p.py"], "cwd": str(runtime.tmp)}))
    assert cli.main(["--benchmark", benchmark, "--suite", request.suite, "--benchmark-manifest", "m.json",
                     "--checkpoint-source", str(runtime.tmp), "--output-dir", str(runtime.tmp / "run"),
                     "--policy-config", str(runtime.tmp / "policy.json")]) == 1
    assert "manifest defaults.episodes" in capsys.readouterr().err


def test_simpler_env_still_clamps_to_each_variant(runtime):
    request = runtime.request("simpler_env", "widowx_visual_matching", episodes=10_000)
    factory, manifest = benchmark_factory(BenchmarkName.SIMPLER_ENV), runtime.load("simpler_env")
    assert not factory.selection(request, manifest).partial
    assert _items(factory.create(request, manifest)) == _items(
        runtime.create("simpler_env", "widowx_visual_matching"))


def test_libero_plus_refuses_more_episodes_than_a_variant_has_states(runtime, monkeypatch):
    """Upstream gives ``_add_`` and ``_level`` variants one state; a second episode breaks the Worker."""

    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace())
    from roboscope_kit.runtime.benchmarks.libero import worker

    env = SimpleNamespace(reset=lambda: None, set_init_state=lambda state: {})
    states = np.zeros(90).reshape(1, -1)
    # The Worker has run episode 0 on this environment.
    task = SimpleNamespace(
        task_id=0, task_description="", env=env, initial_states=states,
        resets=1, history=None, expected_outcome=None,
    )
    policy = SimpleNamespace(reset=lambda context: None, end_episode=lambda: None)
    with pytest.raises(IndexError):
        worker.run_episode(task, policy, 1, max_steps=1, settle_steps=0, save_frames=False)
    with pytest.raises(ValueError, match="libero_plus --episodes 2 exceeds the full evaluation"):
        runtime.create("libero_plus", "libero_goal", episodes=2)


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_a_quick_test_needs_no_episode_default_or_suite_protocol(runtime, benchmark):
    manifest = runtime.load(benchmark)
    suite = manifest.supported_suites[BenchmarkName(benchmark)][0]
    manifest.defaults["episodes"] = None
    if benchmark == "robotwin":
        tasks = manifest.benchmark_protocols[BenchmarkName.ROBOTWIN]["tasks"]
        manifest.benchmark_protocols[BenchmarkName.ROBOTWIN] = {"tasks": tasks}
    adapter = benchmark_factory(BenchmarkName(benchmark)).create(
        runtime.request(benchmark, suite, quick_test=True), manifest)
    assert _items(adapter) == _items(runtime.create(benchmark, suite, quick_test=True))


@pytest.mark.parametrize("tasks, episodes, problems", [
    (None, 101, ["robotwin --episodes 101 exceeds the full evaluation", "every task has 100"]),
    (("click_bel", "open_laptop", "open_laptop"), 0, [
        "demo_clean has no task 'click_bel'", "repeated task 'open_laptop'", "must be positive",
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
    with pytest.raises(ValueError, match="per task: short has 25$"):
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


# ---------------------------------------------------------------------------------------------------------
# Shards and autotune


def _shards(runtime, root, *, selected, **options) -> list[Path]:
    """Two finished shards of a RoboCasa GR-1 run, as the runtime leaves them."""

    from roboscope_kit.runtime.benchmark.orchestrator import aggregate_standard_results
    from roboscope_kit.runtime.benchmark.queue import WorkQueue, item_filename
    from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkResult
    from roboscope_kit.runtime.benchmark.sharding import plan_shard, shard_build

    factory, manifest = benchmark_factory(BenchmarkName.ROBOCASA), runtime.load("robocasa")
    request = runtime.request("robocasa", "tabletop", **options)
    adapter = factory.create(request, manifest)
    directories = []
    for index in range(2):
        items, meta = plan_shard(adapter.work_items(), index, 2, 500, build=shard_build(manifest))
        directory = root / f"shard-{index}"
        completed = WorkQueue(directory / "queue").completed_dir
        completed.mkdir(parents=True)
        results = []
        for item in items:
            records = tuple(
                EvaluationRecord(record_id=f"{item.item_id}-{number}", success=True, steps=1, elapsed_s=1.0)
                for number in range(item.expected_results))
            results.append(WorkResult(item.item_id, item.group_id, 0, records, {"task_name": item.group_id}))
            (completed / item_filename(item)).write_text(json.dumps(results[-1].to_dict()))
        total = sum(item.expected_results for item in items)
        (directory / "manifest.json").write_text(json.dumps({
            "benchmark": adapter.metadata(), "items": [item.to_dict() for item in items],
            "total_records": total, "shard": meta}))
        (directory / "result.json").write_text(json.dumps({
            "benchmark": adapter.metadata(), "shard": meta, "official_result": adapter.aggregate(results),
            "result": aggregate_standard_results(results, total),
            **({"selection": factory.selection(request, manifest).describe()} if selected else {})}))
        directories.append(directory)
    return directories


def test_merging_shards_needs_the_shards_selection(runtime, tmp_path):
    from roboscope_kit.runtime.benchmark.shard_merge import merge_shards
    from roboscope_kit.runtime.benchmark.shard_reduce import merge_shard_results

    a, b = "PosttrainTrayToPot", "PosttrainPlateToBowl"
    c, d = "PosttrainTrayToPlate", "PosttrainPlateToPan"

    def merge(directories, tasks=None, episodes=None):
        return merge_shards(
            benchmark=BenchmarkName.ROBOCASA, suite="tabletop", episodes=episodes, shard_dirs=directories,
            manifest_path=REPOSITORY / "benchmarks/robocasa/benchmark-manifest.json", tasks=tasks)

    def reduce(*directories):
        return merge_shard_results([json.loads((item / "result.json").read_text()) for item in directories])

    chosen = _shards(runtime, tmp_path / "chosen", selected=True, tasks=(a, b), episodes=5)
    for merged in (merge(chosen, (b, a), 5), reduce(*chosen)):
        assert merged["selection"] == {"partial": True, "episodes": 10, "full_episodes": 1200,
                                       "tasks": [b, a], "full_tasks": 24, "episodes_per_task": 5}
        assert [row["task"] for row in merged["official_result"]["tasks"]] == [b, a]
    for tasks, episodes in ((None, 5), ((a, b), None), ((a, b), 6), ((a, c), 5)):
        with pytest.raises(ValueError):
            merge(chosen, tasks, episodes)
    # RoboCasa's metadata counts the tasks without naming them, so only the selection tells these apart.
    other = _shards(runtime, tmp_path / "other", selected=True, tasks=(c, d), episodes=5)
    with pytest.raises(ValueError, match="different tasks or episode counts"):
        reduce(chosen[0], other[1])
    fewer = _shards(runtime, tmp_path / "fewer", selected=True, tasks=(a, b), episodes=4)
    with pytest.raises(ValueError):
        reduce(chosen[0], fewer[1])
    unmarked = _shards(runtime, tmp_path / "unmarked", selected=False, tasks=(a, b), episodes=5)
    with pytest.raises(ValueError, match="other --tasks or --episodes"):
        merge(unmarked, (a, b), 5)
    full = _shards(runtime, tmp_path / "full", selected=True)
    complete = {"partial": False, "episodes": 1200, "full_episodes": 1200}
    assert merge(full)["selection"] == reduce(*full)["selection"] == complete


def test_autotune_says_when_it_uses_the_full_evaluations_k_and_g(runtime, monkeypatch, capsys):
    from roboscope_kit.runtime.benchmark import cli, processes

    adapter = SimpleNamespace(execution_contract=lambda: SimpleNamespace(to_dict=dict))
    monkeypatch.setattr(cli, "_build_inference", lambda *a, **k: adapter)
    monkeypatch.setattr(processes, "InferencePool",
                        lambda **k: SimpleNamespace(contexts=[], stop=lambda: None, scale=lambda count: None))
    monkeypatch.setattr(cli, "_run_with_pool", lambda **k: {"k": k["concurrency"], "g": k["replicas"]})
    monkeypatch.setattr(cli, "detect_gpu_memory_bytes", lambda devices: None)

    def run(cached):
        cache = SimpleNamespace(reusable_selection=lambda: cached, has_sized_entries=False, task_seconds={})
        return cli._autotuned_run(
            None, runtime.request("robotwin", "demo_clean"), runtime.load("robotwin"), None, None, ("0",),
            runtime.tmp / "run", lambda *a, **k: None, run_cache=cache)

    own = {"k": 4, "g": 2, "mode": "dynamic-probe"}
    assert run(own) == ({"k": 4, "g": 2}, {**own, "mode": "cached", "searched_mode": "dynamic-probe"})
    assert capsys.readouterr().err == ""
    output, selected = run({**own, "full_evaluation": "/cache/full.json"})
    assert output == {"k": 4, "g": 2}
    assert selected == {**own, "mode": "cached-full-evaluation", "searched_mode": "dynamic-probe",
                        "full_evaluation": "/cache/full.json"}
    notice = "autotune: using K=4, g=2 of this host's full evaluation (/cache/full.json)\n"
    assert capsys.readouterr().err == notice


def test_the_request_check_lets_defects_through(runtime, monkeypatch):
    from roboscope_kit.runtime.benchmark import cli

    argv = ["--benchmark", "robotwin", "--suite", "demo_clean", "--output-dir", "o", "--benchmark-manifest",
            str(REPOSITORY / "benchmarks/robotwin/benchmark-manifest.json")]
    assert cli.check_request(argv) == "--checkpoint-source is required for benchmark evaluation"
    monkeypatch.setattr(cli, "_check_evaluation", lambda *a: {}["defect"])
    with pytest.raises(KeyError):
        cli.check_request(argv)
