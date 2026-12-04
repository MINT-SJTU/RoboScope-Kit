"""ManiSkill profile, scoring, shard and Worker-recycling rules, without the simulator."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from roboscope_kit.policy_config import PolicyRuntimeConfig
from roboscope_kit.runtime.benchmark import autotune
from roboscope_kit.runtime.benchmark.orchestrator import (
    ParallelBenchmarkRuntime,
    RuntimeConfig,
    aggregate_standard_results,
)
from roboscope_kit.runtime.benchmark.queue import WorkQueue
from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.shard_reduce import merge_shard_results
from roboscope_kit.runtime.benchmark.shard_validation import validate_shard_accounting
from roboscope_kit.runtime.benchmark.sharding import select_shard_items, shard_info
from roboscope_kit.runtime.benchmark.worker import WorkerLoop
from roboscope_kit.runtime.benchmarks.maniskill.adapter import (
    ManiSkillBenchmarkAdapter,
    ManiSkillRuntimeConfig,
)
from roboscope_kit.runtime.benchmarks.maniskill.metrics import (
    merge_task_results,
    overall_task_results,
    validate_task_row,
)
from roboscope_kit.runtime.benchmarks.maniskill.profile import PROTOCOL_ID, validate_profiles
from roboscope_kit.runtime.benchmarks.maniskill.shard_identity import shard_input_identity


def _protocol() -> dict[str, Any]:
    return {
        "protocol_id": PROTOCOL_ID,
        "vector_envs": 2,
        "physx_gpu_library_sha256": "a" * 64,
        "episodes_per_task": 4,
        "profiles": {
            "push": {
                "task_id": "PushCube-v1", "obs_mode": "state", "robot_uid": "panda",
                "control_mode": "pd_joint_delta_pos", "max_episode_steps": 50,
            },
            "lift": {
                "task_id": "LiftPegUpright-v1", "obs_mode": "state", "robot_uid": "panda",
                "control_mode": "pd_ee_delta_pose", "max_episode_steps": 40,
                "success_metric": "success_at_end",
            },
            "stand": {
                "task_id": "UnitreeG1Stand-v1", "obs_mode": "state", "robot_uid": "unitree_g1",
                "control_mode": "pd_joint_pos", "max_episode_steps": 30, "success_metric": "return",
            },
        },
        "suites": {"mixed": ["push", "lift", "stand"]},
    }


# ---- profile and configuration validation ---------------------------------------------------


def test_profiles_resolve_protocol_defaults() -> None:
    push, lift, stand = validate_profiles(_protocol(), "mixed")

    assert push["profile_id"] == "push" and push["success_metric"] == "success_once"
    assert push["seeds"] == [0, 1, 2, 3] and push["episodes_per_task"] == 4
    assert push["instruction"] == "PushCube-v1" and push["sim_backend"] == "physx_cuda"
    assert lift["success_metric"] == "success_at_end"
    assert stand["success_metric"] == "return"


def _set(path: tuple[str, ...], value: Any):
    def mutate(protocol: dict[str, Any]) -> None:
        target = protocol
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_set(("protocol_id",), "maniskill-v0"), "protocol_id"),
        (_set(("vector_envs",), 0), "vector_envs"),
        (_set(("physx_gpu_library_sha256",), "A" * 64), "physx_gpu_library_sha256"),
        (_set(("episodes_per_task",), 3), "complete frozen vector groups"),
        (_set(("profiles", "push", "seeds"), [0, 1, 1, 2]), "unique non-negative"),
        (_set(("profiles", "push", "seeds"), [0, 1]), "cover every episode"),
        (_set(("profiles", "push", "success_metric"), "reward"), "success_metric"),
        (_set(("profiles", "push", "ignore_terminations"), False), "full-horizon"),
        (_set(("profiles", "push", "sim_backend"), "physx_cpu"), "physx_cuda"),
        (_set(("profiles", "push", "obs_mode"), "pointcloud"), "observation mode"),
        (_set(("profiles", "push", "control_mode"), ["a", "b"]), "pair each robot"),
        (_set(("profiles", "push", "depth_cameras"), {"state.depth_hand": "hand"}), "native depth"),
        (_set(("profiles", "push", "cameras"), {"images.top": "base"}), "cameras"),
        (_set(("profiles", "push", "diagnostic_step_limit"), 51), "diagnostic_step_limit"),
        (_set(("suites", "mixed"), ["push", "push"]), "duplicate profiles"),
        (_set(("suites", "mixed"), ["push", "missing"]), "missing"),
    ],
)
def test_invalid_profiles_are_rejected(mutate, message: str) -> None:
    protocol = _protocol()
    mutate(protocol)

    with pytest.raises(ValueError, match=message):
        validate_profiles(protocol, "mixed")


# ---- return-only versus binary-success scoring ----------------------------------------------


def _scored(record_id: str, success: bool, metric: str) -> EvaluationRecord:
    return EvaluationRecord(record_id, success, steps=10, elapsed_s=0.5, metadata={"success_metric": metric})


def test_standard_results_keep_return_records_out_of_success_counts() -> None:
    records = (
        _scored("a", True, "success_once"),
        _scored("b", False, "success_at_end"),
        _scored("c", False, "return"),
    )
    result = aggregate_standard_results([WorkResult("item", "group", 0, records)], 3)

    assert result["episodes"] == 3
    assert (result["successes"], result["failures"]) == (1, 1)
    assert result["success_rate"] == 0.5
    assert result["success_evaluated_episodes"] == 2
    assert result["return_evaluated_episodes"] == 1


def test_return_only_results_have_no_success_rate() -> None:
    records = (_scored("a", False, "return"), _scored("b", False, "return"))
    result = aggregate_standard_results([WorkResult("item", "group", 0, records)], 2)

    assert result["success_rate"] is None
    assert (result["successes"], result["failures"]) == (0, 0)


def test_binary_results_keep_their_original_fields() -> None:
    records = (_scored("a", True, "success_once"), _scored("b", False, "success_once"))
    result = aggregate_standard_results([WorkResult("item", "group", 0, records)], 2)

    assert result["success_rate"] == 0.5
    assert "return_evaluated_episodes" not in result


def _row(
    profile_id: str, metric: str, successes: int | None, episodes: int, returns: float,
) -> dict[str, Any]:
    binary = metric != "return"
    return {
        "profile_id": profile_id, "task_id": profile_id, "episodes": episodes,
        "success_metric": metric,
        "successes": successes if binary else None,
        "failures": episodes - successes if binary else None,
        "success_rate": successes / episodes if binary else None,
        "success_once_successes": successes if binary else None,
        "success_once_rate": successes / episodes if binary else None,
        "success_at_end_successes": successes if binary else None,
        "success_at_end_rate": successes / episodes if binary else None,
        "mean_return": returns / episodes, "return_sum": returns, "return_count": episodes,
        "actual_steps": 10 * episodes,
    }


def test_overall_result_excludes_return_rows_from_success() -> None:
    overall = overall_task_results([
        _row("push", "success_once", 3, 4, 2.0), _row("stand", "return", None, 4, -8.0),
    ])

    assert overall["successes"] == 3 and overall["success_rate"] == 0.75
    assert overall["success_evaluated_episodes"] == 4
    assert overall["return_evaluated_episodes"] == 4
    assert overall_task_results([_row("stand", "return", None, 4, -8.0)])["success_rate"] is None


def test_a_return_row_may_not_report_successes() -> None:
    row = _row("stand", "return", None, 4, -8.0)
    row["successes"] = 0

    with pytest.raises(ValueError, match="return-only rows"):
        validate_task_row(row)


def test_merging_sums_samples_instead_of_averaging_rates() -> None:
    def partial(successes: int, episodes: int, returns: float) -> dict[str, Any]:
        rows = [_row("push", "success_once", successes, episodes, returns)]
        return {
            "evaluation_kind": "full_horizon", "tasks": rows, "overall": overall_task_results(rows),
            "runtime_metrics": {
                "actual_policy_steps": 10 * episodes, "inference_wait_s": 1.0, "vector_groups": 1,
            },
        }

    merged = merge_task_results([partial(1, 2, 1.0), partial(0, 6, 3.0)])
    row = merged["tasks"][0]

    assert row["episodes"] == 8 and row["successes"] == 1
    assert row["success_rate"] == 1 / 8  # The mean of the shard rates would be 1/4.
    assert row["mean_return"] == 0.5
    assert merged["formal"] is False


def test_autotune_health_accepts_a_return_only_probe() -> None:
    output = {
        "recovery": {
            "initial_workers_per_gpu": {"0": 2}, "final_workers_per_gpu": {"0": 2},
            "worker_failures": [], "oom_events": 0,
        },
        "result": {
            "episodes": 4, "total_episodes": 4, "successes": 0, "success_rate": None,
            "success_evaluated_episodes": 0, "return_evaluated_episodes": 4,
        },
    }

    health = autotune._concurrency_health(2, output)

    assert health["success_rate"] is None
    assert health["return_evaluated_episodes"] == 4


def _controller(baseline_health: dict[str, Any]) -> autotune.BenchmarkAutotuneController:
    controller = autotune.BenchmarkAutotuneController.__new__(autotune.BenchmarkAutotuneController)
    controller.baseline_key = (1, 1)
    controller.cache = {(1, 1): (None, None, baseline_health)}
    controller.record_success = {}
    controller.limits = SimpleNamespace(maximum_success_rate_drop=0.1)
    return controller


def test_autotune_skips_the_success_check_for_return_only_probes() -> None:
    health: dict[str, Any] = {"success_rate": None}

    _controller({"success_rate": None})._check_correctness(2, 1, health, {})

    assert health["success_check"] == "not_applicable_return_only"


def test_autotune_baseline_counts_only_scored_episodes() -> None:
    baseline = {"success_rate": 0.5, "successes": 2, "completed_episodes": 8, "success_evaluated_episodes": 4}
    health: dict[str, Any] = {"success_rate": 0.5}

    _controller(baseline)._check_correctness(2, 1, health, {})

    assert health["baseline_episodes"] == 4


# ---- shard merge and validation -------------------------------------------------------------


def _adapter() -> ManiSkillBenchmarkAdapter:
    return ManiSkillBenchmarkAdapter(ManiSkillRuntimeConfig(
        python=Path("python"), manifest_path=Path("manifest.json"), runtime_home=Path("home"),
        asset_dir=Path("assets"), suite="mixed", profiles=validate_profiles(_protocol(), "mixed"),
        envs_per_worker=2,
    ))


def _vector_result(adapter: ManiSkillBenchmarkAdapter, item: WorkItem) -> WorkResult:
    profile = next(p for p in adapter.config.profiles if p["profile_id"] == item.group_id)
    metric = profile["success_metric"]
    records = []
    for lane, seed in enumerate(item.payload["seeds"]):
        index = item.payload["episode_start"] + lane
        once, at_end = index % 2 == 0, index % 3 == 0
        metadata = {
            "task_id": profile["task_id"], "profile_id": item.group_id, "suite": "mixed",
            "protocol": PROTOCOL_ID, "episode_index": index, "seed": seed, "vector_lane": lane,
            "success_metric": metric, "terminated": False, "truncated": True,
            # Binary-exact returns, so shard sums equal the whole-run sum bit for bit.
            "episode_return": 0.25 * index - 1.0, "success_once": once, "success_at_end": at_end,
        }
        success = False if metric == "return" else metadata[metric]
        records.append(EvaluationRecord(
            f"{item.group_id}-episode-{index:06d}-seed-{seed}", success,
            steps=profile["max_episode_steps"], elapsed_s=0.5, metadata=metadata,
        ))
    return WorkResult(item.item_id, item.group_id, 0, tuple(records), {"inference_wait_s": 0.25})


BUILD = {
    "kit_version": "0.8.0b67", "manifest_sha256": "a" * 64,
    "checkpoint_sha256": "b" * 64, "policy_sha256": "c" * 64,
}


def _shard_documents(count: int) -> list[dict[str, Any]]:
    adapter = _adapter()
    items = list(adapter.work_items())
    documents = []
    for index in range(count):
        selected = select_shard_items(items, index, count)
        results = [_vector_result(adapter, item) for item in selected]
        standard = aggregate_standard_results(results, sum(item.expected_results for item in selected))
        documents.append({
            "sdk_version": 1,
            "shard": shard_info(
                index, count, sum(item.expected_results for item in items), 500, True, dict(BUILD),
            ),
            "benchmark": adapter.metadata(),
            "result": standard,
            "official_result": adapter.aggregate_partial(results),
        })
    return documents


@pytest.mark.parametrize("count", [1, 2, 3])
def test_merged_shards_equal_the_unsharded_run(count: int) -> None:
    adapter = _adapter()
    everything = [_vector_result(adapter, item) for item in adapter.work_items()]

    merged = merge_shard_results(_shard_documents(count))

    assert merged["official_result"] == adapter.aggregate(everything)
    whole = aggregate_standard_results(everything, 12)
    for key in ("episodes", "successes", "failures", "success_rate",
                "success_evaluated_episodes", "return_evaluated_episodes"):
        assert merged["result"][key] == whole[key], key


def _return_shard(documents: list[dict[str, Any]]) -> dict[str, Any]:
    return next(document for document in documents if "return_evaluated_episodes" in document["result"])


def test_a_shard_without_model_identity_is_rejected() -> None:
    documents = _shard_documents(2)
    for document in documents:
        del document["shard"]["build"]["policy_sha256"]

    with pytest.raises(ValueError, match="policy_sha256"):
        merge_shard_results(documents)


def test_a_shard_with_return_records_must_report_scoring_counts() -> None:
    documents = _shard_documents(3)
    result = _return_shard(documents)["result"]
    del result["success_evaluated_episodes"], result["return_evaluated_episodes"]

    with pytest.raises(ValueError, match="require explicit scoring counts"):
        merge_shard_results(documents)


def test_a_shard_whose_rate_disagrees_with_its_scored_episodes_is_rejected() -> None:
    documents = _shard_documents(1)
    documents[0]["result"]["success_rate"] = documents[0]["result"]["successes"] / 12

    with pytest.raises(ValueError, match="success rate differs"):
        merge_shard_results(documents)


def test_shard_rates_use_the_metric_tolerance() -> None:
    document = _shard_documents(1)[0]
    document["result"]["success_rate"] += 1e-16

    validate_shard_accounting(document)


def test_an_incomplete_profile_is_rejected_on_merge() -> None:
    documents = _shard_documents(1)
    official = documents[0]["official_result"]
    official["tasks"][0]["profile_id"] = "other"

    with pytest.raises(ValueError):
        merge_shard_results(documents)


def test_shard_inputs_are_not_mutated() -> None:
    documents = _shard_documents(2)
    before = copy.deepcopy(documents)

    merge_shard_results(documents)

    assert documents == before


def test_policy_identity_ignores_virtual_environments(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    code = tmp_path / "policy"
    (code / ".venv" / "lib").mkdir(parents=True)
    (code / "env").mkdir()
    (code / "env" / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    (code / "policy.py").write_text("ACTION = 0\n", encoding="utf-8")
    policy = PolicyRuntimeConfig(tmp_path / "policy.json", ("python", "policy.py"), code, {})
    before = shard_input_identity(checkpoint, policy)

    (code / ".venv" / "lib" / "torch.py").write_text("x = 1\n", encoding="utf-8")
    (code / "env" / "site.py").write_text("x = 1\n", encoding="utf-8")
    assert shard_input_identity(checkpoint, policy) == before

    (code / "policy.py").write_text("ACTION = 1\n", encoding="utf-8")
    assert shard_input_identity(checkpoint, policy)["policy_sha256"] != before["policy_sha256"]


# ---- Worker recycling on a context change ---------------------------------------------------


def _run_worker(
    tmp_path: Path, items: list[tuple[str, int]], recycle: bool,
) -> tuple[list[str], dict[str, Any]]:
    queue = WorkQueue(tmp_path / "queue")
    queue.initialize([
        WorkItem(ordinal=index, item_id=f"item-{index}", group_id=group, payload={}, expected_results=width)
        for index, (group, width) in enumerate(items)
    ])
    (queue.root / "start").touch()
    (queue.root / "stop").touch()
    worker = WorkerLoop(
        worker_id=0, queue_dir=queue.root, state_dir=tmp_path / "state",
        poll_interval_s=0.001, recycle_on_context_change=recycle,
    )
    evaluated: list[str] = []

    def evaluate(item: WorkItem) -> WorkResult:
        evaluated.append(item.item_id)
        records = tuple(
            EvaluationRecord(f"{item.item_id}-{n}", True, steps=1, elapsed_s=0.0)
            for n in range(item.expected_results)
        )
        return WorkResult(item.item_id, item.group_id, 0, records)

    worker.run(evaluate)
    return evaluated, json.loads(worker.state_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "items",
    [
        [("push", 2), ("push", 2), ("lift", 2)],  # Next task.
        [("push", 2), ("push", 2), ("push", 1)],  # Same task, smaller vector width.
    ],
)
def test_worker_recycles_before_evaluating_a_new_context(
    tmp_path: Path, items: list[tuple[str, int]],
) -> None:
    evaluated, state = _run_worker(tmp_path, items, recycle=True)

    assert evaluated == ["item-0", "item-1"]
    assert state["state"] == "recycling" and state["completed_records"] == 4


def test_worker_without_context_recycling_runs_every_item(tmp_path: Path) -> None:
    evaluated, state = _run_worker(tmp_path, [("push", 2), ("lift", 2), ("lift", 1)], recycle=False)

    assert evaluated == ["item-0", "item-1", "item-2"]
    assert state["state"] == "idle"


class _Process:
    def __init__(self, returncode: int | None) -> None:
        self.returncode = returncode

    def poll(self) -> int | None:
        return self.returncode


def test_probe_health_counts_a_recycling_worker_as_live(tmp_path: Path) -> None:
    runtime = ParallelBenchmarkRuntime.__new__(ParallelBenchmarkRuntime)
    runtime.config = RuntimeConfig(output_dir=tmp_path, gpu_devices=("0",), replicas=1, concurrency=3)
    runtime.initial_workers_per_gpu = {0: 3}
    runtime.workers = {
        0: SimpleNamespace(process=_Process(None)),  # Running.
        1: SimpleNamespace(process=_Process(0)),  # Exited for a planned recycle.
        2: SimpleNamespace(process=_Process(1)),  # Crashed.
    }
    runtime.state_dir = tmp_path / "state"
    runtime.state_dir.mkdir()
    for worker_id, state in ((1, "recycling"), (2, "running")):
        (runtime.state_dir / f"worker-{worker_id:03d}.json").write_text(
            json.dumps({"state": state}), encoding="utf-8",
        )
    runtime.queue = SimpleNamespace(observable_results=lambda: [])
    runtime.failure_events = []

    health = runtime._probe_health(12)

    assert health["initial_workers"] == 3
    assert health["final_workers"] == 2
    assert health["expected_episodes"] == 12


# ---- negotiated camera image sizes -----------------------------------------------------------


def _camera_profile(**changes: Any) -> dict[str, Any]:
    profile = {
        "profile_id": "pick_rgb", "task_id": "PickCube-v1",
        "cameras": {"images.primary": "base_camera", "images.wrist": "hand_camera"},
        "sensor_configs": {},
    }
    profile.update(changes)
    return profile


def test_maniskill_cameras_negotiate_any_native_size() -> None:
    import roboscope_kit
    from roboscope_kit.benchmark_specs import (
        benchmark_camera_support,
        benchmark_rendered_image_features,
        get_benchmark_spec,
    )
    from roboscope_kit.policy import PolicyCapabilities

    manifest_path = Path(__file__).parents[3] / "benchmarks/maniskill/benchmark-manifest.json"
    protocol = json.loads(manifest_path.read_text())["benchmark_protocols"]["maniskill"]
    spec = get_benchmark_spec("maniskill", "tabletop_rgb_v1")
    support = benchmark_camera_support(spec, {}, protocol)

    def negotiate(image_sizes):
        return roboscope_kit.negotiate_policy_action_contract(spec, PolicyCapabilities(
            supported_benchmarks=("maniskill",), required_features=(), image_sizes=image_sizes,
        ), camera_support=support).image_sizes

    assert negotiate(None) == {} and negotiate([roboscope_kit.ANY_SIZE]) == {}
    assert negotiate({"images.primary": [(96, 160)]}) == {"images.primary": (96, 160)}
    assert negotiate([(1024, 1024), (224, 224)])["images.auxiliary"] == (224, 224)
    assert negotiate({"images.wrist": [(96, 160)]}) == {"images.wrist": (96, 160)}
    # The Kit records sizes only for the cameras the suite renders: images.primary here, none in a
    # state suite.
    assert benchmark_rendered_image_features(spec, protocol) == {"images.primary"}
    state_spec = get_benchmark_spec("maniskill", "tabletop_state_v1")
    assert benchmark_rendered_image_features(state_spec, protocol) == frozenset()
    assert benchmark_rendered_image_features(spec) is None
    with pytest.raises(ValueError, match="heights 16-512"):
        negotiate([(8, 8)])
    with pytest.raises(ValueError, match="widths 16-512"):
        negotiate([(512, 640)])

    from roboscope_kit.image_sizes import (
        BASELINE_IMAGE_SIZE_FEATURES,
        IMAGE_SIZE_FEATURES,
        CameraSupport,
        camera_support_for_server,
    )

    # A Policy server on an SDK without open-shape ranges keeps every camera at the task's own size.
    old_server = camera_support_for_server(spec, support, BASELINE_IMAGE_SIZE_FEATURES)
    assert set(old_server.values()) == {CameraSupport(canonical=None)}
    assert camera_support_for_server(spec, support, frozenset(IMAGE_SIZE_FEATURES)) == support


def test_maniskill_worker_command_carries_only_negotiated_sizes(tmp_path: Path) -> None:
    from roboscope_kit.policy import PolicyExecutionContract
    from roboscope_kit.runtime.benchmark.adapters import WorkerContext

    def command(image_sizes):
        return _adapter().worker_process(WorkerContext(
            worker_id=0, gpu_slot=0, replica_id=0, gpu_device="0", replica_port=0,
            replica_socket=tmp_path / "replica.sock", queue_dir=tmp_path / "queue",
            state_dir=tmp_path / "state", output_dir=tmp_path,
            execution_contract=PolicyExecutionContract(
                benchmark="maniskill", action_representation="maniskill.native-controller-v1",
                image_sizes=image_sizes,
            ),
        )).command

    assert "--image-size" not in command({})
    sized = command({"images.wrist": (96, 160), "images.primary": (224, 224)})
    assert sized[len(command({})):] == (
        "--image-size", "images.primary=224x224", "--image-size", "images.wrist=96x160",
    )


def test_maniskill_negotiated_sizes_set_only_their_cameras() -> None:
    from roboscope_kit.runtime.benchmarks.maniskill.worker import parse_image_size, with_image_sizes

    profile = _camera_profile(sensor_configs={"shader_pack": "default", "base_camera": {"fov": 1.0}})
    assert with_image_sizes(profile, {}) is profile
    state_profile = _camera_profile(cameras={})
    assert with_image_sizes(state_profile, {"images.primary": (96, 160)}) is state_profile
    sized = with_image_sizes(profile, dict([parse_image_size("images.primary=96x160")]))
    assert sized["sensor_configs"] == {
        "shader_pack": "default", "base_camera": {"fov": 1.0, "height": 96, "width": 160},
    }
    assert profile["sensor_configs"] == {"shader_pack": "default", "base_camera": {"fov": 1.0}}
    shared = _camera_profile(cameras={"images.primary": "base_camera", "images.wrist": "base_camera"})
    with pytest.raises(ValueError, match="several image features"):
        with_image_sizes(shared, {"images.primary": (96, 96), "images.wrist": (128, 128)})
    for value in ("images.primary", "images.primary=96", "=96x96", "images.primary=0x96"):
        with pytest.raises(Exception, match="FEATURE=HEIGHTxWIDTH"):
            parse_image_size(value)


def test_maniskill_bridge_cameras_keep_their_own_size(tmp_path: Path) -> None:
    import roboscope_kit
    from roboscope_kit.benchmark_specs import benchmark_camera_support, get_benchmark_spec
    from roboscope_kit.policy import PolicyCapabilities, PolicyExecutionContract
    from roboscope_kit.runtime.benchmark.adapters import WorkerContext
    from roboscope_kit.runtime.benchmarks.maniskill.profile import (
        FIXED_SIZE_CAMERA_TASKS,
        fixed_size_camera_features,
        rendered_camera_features,
    )

    # Every stock suite with a Bridge task keeps the cameras its Bridge profiles map at their own size.
    manifest_path = Path(__file__).parents[3] / "benchmarks/maniskill/benchmark-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    protocol = manifest["benchmark_protocols"]["maniskill"]
    with_bridge = {
        suite for suite, ids in protocol["suites"].items()
        if any(protocol["profiles"][i]["task_id"] in FIXED_SIZE_CAMERA_TASKS for i in ids)
    }
    assert with_bridge == {"bridge_rgb_v1", "upstream_tasks_v1"}
    assert all(fixed_size_camera_features(protocol, suite) == {"images.primary"} for suite in with_bridge)
    assert fixed_size_camera_features(protocol, "tabletop_rgb_v1") == frozenset()

    spec = get_benchmark_spec("maniskill", "bridge_rgb_v1")
    support = benchmark_camera_support(spec, {}, protocol)

    def negotiate(image_sizes):
        return roboscope_kit.negotiate_policy_action_contract(spec, PolicyCapabilities(
            supported_benchmarks=("maniskill",), required_features=(), image_sizes=image_sizes,
        ), camera_support=support).image_sizes

    # The Bridge camera keeps its own size; the suite renders no camera for the other two features,
    # so the Kit records nothing.
    assert set(negotiate([(224, 224), roboscope_kit.ANY_SIZE])) == {"images.wrist", "images.auxiliary"}
    assert rendered_camera_features(protocol, "bridge_rgb_v1") == {"images.primary"}
    with pytest.raises(ValueError, match="images.primary: the benchmark renders only its own"):
        negotiate([(224, 224)])

    # A custom suite that mixes Bridge with resizable tasks stops before any Worker starts.
    custom = _protocol()
    custom["profiles"]["carrot"] = {
        "task_id": "PutCarrotOnPlateInScene-v1", "obs_mode": "rgb+segmentation",
        "robot_uid": "widowx", "control_mode": "arm_pd_ee_delta_pose", "max_episode_steps": 60,
        "cameras": {"images.primary": "3rd_view_camera"},
    }
    custom["suites"]["mixed"].append("carrot")
    custom["suites"]["carrot_only"] = ["carrot"]
    assert fixed_size_camera_features(custom, "mixed") == {"images.primary"}
    assert fixed_size_camera_features(custom, "carrot_only") == {"images.primary"}
    adapter = ManiSkillBenchmarkAdapter(ManiSkillRuntimeConfig(
        python=Path("python"), manifest_path=Path("manifest.json"), runtime_home=Path("home"),
        asset_dir=Path("assets"), suite="mixed", profiles=validate_profiles(custom, "mixed"),
        envs_per_worker=2,
    ))

    def command(image_sizes):
        return adapter.worker_process(WorkerContext(
            worker_id=0, gpu_slot=0, replica_id=0, gpu_device="0", replica_port=0,
            replica_socket=tmp_path / "replica.sock", queue_dir=tmp_path / "queue",
            state_dir=tmp_path / "state", output_dir=tmp_path,
            execution_contract=PolicyExecutionContract(
                benchmark="maniskill", action_representation="maniskill.native-controller-v1",
                image_sizes=image_sizes,
            ),
        )).command

    assert "--image-size" not in command({})
    with pytest.raises(ValueError, match="carrot renders images.primary only at the task's own size"):
        command({"images.primary": (224, 224)})

    from roboscope_kit.runtime.benchmarks.maniskill.worker import with_image_sizes

    carrot = next(p for p in adapter.config.profiles if p["profile_id"] == "carrot")
    assert with_image_sizes(carrot, {}) is carrot
    with pytest.raises(ValueError, match="renders only the task's own size"):
        with_image_sizes(carrot, {"images.primary": (224, 224)})


def test_maniskill_worker_injects_kit_pythonpath_and_prepares_assets_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from roboscope_kit.policy import PolicyExecutionContract
    from roboscope_kit.runtime.benchmark.adapters import WorkerContext
    from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
    from roboscope_kit.runtime.benchmarks.maniskill import adapter as ms_adapter

    runtime = tmp_path / "rt"
    runtime.mkdir()
    python = runtime / "python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    manifest = runtime / "benchmark-manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    prepare = runtime / "prepare-assets.py"
    prepare.write_text("# stub\n", encoding="utf-8")

    calls: list[list[str]] = []

    def fake_run(command, env, capture_output, text, check):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(ms_adapter.subprocess, "run", fake_run)
    monkeypatch.setenv("MANISKILL_ASSET_ARCHIVE_DIR", str(tmp_path / "archives"))

    adapter = ManiSkillBenchmarkAdapter(ManiSkillRuntimeConfig(
        python=python, manifest_path=manifest, runtime_home=runtime / "home",
        asset_dir=runtime / "assets", suite="mixed",
        profiles=validate_profiles(_protocol(), "mixed"), envs_per_worker=2,
    ))
    context = WorkerContext(
        worker_id=0, gpu_slot=0, replica_id=0, gpu_device="0", replica_port=0,
        replica_socket=tmp_path / "replica.sock", queue_dir=tmp_path / "queue",
        state_dir=tmp_path / "state", output_dir=tmp_path,
        execution_contract=PolicyExecutionContract(
            benchmark="maniskill", action_representation="maniskill.native-controller-v1",
        ),
    )
    spec = adapter.worker_process(context)
    assert spec.command[1] == "-P"
    assert str(kit_import_root()) in spec.env["PYTHONPATH"].split(":")
    assert len(calls) == 1
    assert "--download" in calls[0]
    assert "--archive-dir" in calls[0] and str(tmp_path / "archives") in calls[0]
    assert calls[0].count("--task-id") == 3

    # Second worker reuses the prepared assets without re-invoking prepare-assets.py.
    adapter.worker_process(context)
    assert len(calls) == 1


def test_maniskill_ensure_assets_raises_on_failure_and_does_not_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from roboscope_kit.policy import PolicyExecutionContract
    from roboscope_kit.runtime.benchmark.adapters import WorkerContext
    from roboscope_kit.runtime.benchmarks.maniskill import adapter as ms_adapter

    runtime = tmp_path / "rt"
    runtime.mkdir()
    python = runtime / "python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    manifest = runtime / "benchmark-manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    (runtime / "prepare-assets.py").write_text("# stub\n", encoding="utf-8")

    attempts = 0

    def failing_run(command, env, capture_output, text, check):
        nonlocal attempts
        attempts += 1
        return SimpleNamespace(returncode=1, stdout="", stderr="network down")

    monkeypatch.setattr(ms_adapter.subprocess, "run", failing_run)
    adapter = ManiSkillBenchmarkAdapter(ManiSkillRuntimeConfig(
        python=python, manifest_path=manifest, runtime_home=runtime / "home",
        asset_dir=runtime / "assets", suite="mixed",
        profiles=validate_profiles(_protocol(), "mixed"), envs_per_worker=2,
    ))
    context = WorkerContext(
        worker_id=0, gpu_slot=0, replica_id=0, gpu_device="0", replica_port=0,
        replica_socket=tmp_path / "replica.sock", queue_dir=tmp_path / "queue",
        state_dir=tmp_path / "state", output_dir=tmp_path,
        execution_contract=PolicyExecutionContract(
            benchmark="maniskill", action_representation="maniskill.native-controller-v1",
        ),
    )
    with pytest.raises(RuntimeError, match="network down"):
        adapter.worker_process(context)
    # Failed attempt must not mark assets as prepared.
    with pytest.raises(RuntimeError, match="network down"):
        adapter.worker_process(context)
    assert attempts == 2


def test_maniskill_factory_prepare_runtime_and_self_test_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from roboscope_kit.benchmark_specs import BenchmarkName
    from roboscope_kit.policy import PolicyExecutionContract
    from roboscope_kit.runtime.benchmark.adapters import WorkerContext
    from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
    from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
    from roboscope_kit.runtime.benchmarks.maniskill import adapter as ms_adapter
    from roboscope_kit.runtime.benchmarks.maniskill import factory as ms_factory

    runtime = tmp_path / "rt"
    runtime.mkdir()
    python = runtime / "python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    manifest_path = runtime / "benchmark-manifest.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    (runtime / "prepare-assets.py").write_text("# stub\n", encoding="utf-8")
    manifest = BenchmarkManifest(
        path=manifest_path,
        supported_benchmarks=(BenchmarkName.MANISKILL,),
        protocol_versions={BenchmarkName.MANISKILL: "maniskill-v1"},
        supported_suites={BenchmarkName.MANISKILL: ("mixed",)},
        runtime={"python": "python", "home": "home", "asset_dir": "assets"},
        defaults={},
        benchmark_protocols={BenchmarkName.MANISKILL: _protocol()},
    )
    prepare_calls: list[list[str]] = []

    def fake_prepare_run(command, env):
        prepare_calls.append(command)
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(ms_adapter, "_run_prepare_with_progress", fake_prepare_run)
    factory = ms_factory.ManiSkillBenchmarkFactory()
    request = BenchmarkRunRequest(
        benchmark=BenchmarkName.MANISKILL, suite="mixed", checkpoint_path=tmp_path,
        output_dir=tmp_path / "out", episodes=None, quick_test=False,
    )
    factory.prepare_runtime(request, manifest, all_suite_profiles=True)
    assert len(prepare_calls) == 1

    # Adapters created after prepare_runtime skip prepare-assets.py in worker_process.
    adapter = factory.create(request, manifest)
    context = WorkerContext(
        worker_id=0, gpu_slot=0, replica_id=0, gpu_device="0", replica_port=0,
        replica_socket=tmp_path / "replica.sock", queue_dir=tmp_path / "queue",
        state_dir=tmp_path / "state", output_dir=tmp_path,
        execution_contract=PolicyExecutionContract(
            benchmark="maniskill", action_representation="maniskill.native-controller-v1",
        ),
    )
    adapter.worker_process(context)
    assert len(prepare_calls) == 1

    # self_test passes -P and injects VK_ICD_FILENAMES.
    seen: dict[str, object] = {}

    def fake_self_test_run(command, capture_output, text, env, timeout, check):
        seen["command"] = command
        seen["env"] = env
        out_path = Path(command[command.index("--self-test-output") + 1])
        out_path.write_text('{"ok": true}\n', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ms_factory, "nvidia_vulkan_icd_env", lambda env: {"VK_ICD_FILENAMES": "/nv.json"})
    monkeypatch.setattr(ms_factory.subprocess, "run", fake_self_test_run)
    result = factory.self_test(manifest, tmp_path / "self-test")
    assert result == {"ok": True}
    assert seen["command"][1] == "-P"
    assert seen["env"]["VK_ICD_FILENAMES"] == "/nv.json"


def test_prepare_assets_atomic_staging_and_robot_uid(tmp_path: Path) -> None:
    import importlib.util
    from types import SimpleNamespace

    script_path = Path(__file__).resolve().parents[3] / "benchmarks" / "maniskill" / "prepare-assets.py"
    spec = importlib.util.spec_from_file_location("prepare_assets_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Atomic staging handles both relative target_path and absolute target_path (like partnet).
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    rel_target = asset_dir / "robots" / "anymal_c"
    abs_target = asset_dir / "data" / "partnet" / "model_1"

    class FakeDownloader:
        def download(self, source, non_interactive=True):
            assert non_interactive is True
            dest = Path(source.output_dir) / source.target_path
            # Must write inside a staging directory, never directly to the final target.
            assert ".prepare-stage-" in str(dest)
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "mesh.glb").write_bytes(b"ok")

    src_rel = SimpleNamespace(output_dir=str(asset_dir), target_path="robots/anymal_c")
    mod.download_atomically(FakeDownloader(), src_rel, asset_dir, rel_target)
    assert (rel_target / "mesh.glb").read_bytes() == b"ok"

    src_abs = SimpleNamespace(output_dir=str(asset_dir), target_path=str(abs_target))
    mod.download_atomically(FakeDownloader(), src_abs, asset_dir, abs_target)
    assert (abs_target / "mesh.glb").read_bytes() == b"ok"
    assert not list(asset_dir.glob(".prepare-stage-*"))

    # Failed download leaves target untouched and cleans up staging directory.
    class CrashingDownloader:
        def download(self, source, non_interactive=True):
            dest = Path(source.output_dir) / source.target_path
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "partial.bin").write_bytes(b"half")
            raise OSError("interrupted")

    partial_target = asset_dir / "data" / "ycb"
    with pytest.raises(OSError, match="interrupted"):
        mod.download_atomically(
            CrashingDownloader(),
            SimpleNamespace(output_dir=str(asset_dir), target_path="data/ycb"),
            asset_dir,
            partial_target,
        )
    assert not partial_target.exists()
    assert not list(asset_dir.glob(".prepare-stage-*"))


def test_prepare_assets_lock_cleans_stale_stages_and_accepts_read_only_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[3] / "benchmarks/maniskill/prepare-assets.py"
    spec = importlib.util.spec_from_file_location("prepare_assets_lock_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    lock = asset_dir / ".prepare-assets.lock"
    lock.write_text("", encoding="utf-8")
    stale = asset_dir / ".prepare-stage-abandoned"
    stale.mkdir()
    (stale / "partial").write_bytes(b"partial")
    original_open = Path.open
    opened: list[str] = []

    def read_only_open(path, mode="r", *args, **kwargs):
        if path == lock:
            opened.append(mode)
            if mode == "a+":
                raise PermissionError("foreign-owned lock")
        return original_open(path, mode, *args, **kwargs)

    operations: list[int] = []
    original_flock = mod.fcntl.flock

    def tracked_flock(fd, operation):
        operations.append(operation)
        return original_flock(fd, operation)

    monkeypatch.setattr(Path, "open", read_only_open)
    monkeypatch.setattr(mod.fcntl, "flock", tracked_flock)
    with mod.asset_dir_lock(asset_dir):
        assert not stale.exists()
    assert opened == ["a+", "r"]
    assert operations == [mod.fcntl.LOCK_EX, mod.fcntl.LOCK_UN]


@pytest.mark.skipif(os.geteuid() == 0, reason="root can remove a stage without permissions")
def test_prepare_assets_lock_leaves_stale_stages_it_cannot_remove(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[3] / "benchmarks/maniskill/prepare-assets.py"
    spec = importlib.util.spec_from_file_location("prepare_assets_foreign_stage_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    # A stage left by another user's killed run: mkdtemp makes it 0700, so nobody else can list it.
    foreign = asset_dir / ".prepare-stage-foreign"
    (foreign / "partial").mkdir(parents=True)
    abandoned = asset_dir / ".prepare-stage-abandoned"
    abandoned.mkdir()
    (abandoned / "partial").write_bytes(b"partial")
    foreign.chmod(0)
    try:
        with mod.asset_dir_lock(asset_dir):
            assert not abandoned.exists()
            assert foreign.is_dir()
    finally:
        foreign.chmod(0o700)
    assert str(foreign) in capsys.readouterr().err


def _prepare_assets_with_fake_robot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, Path, list[str]]:
    import importlib.util
    import sys
    import types

    script_path = Path(__file__).resolve().parents[3] / "benchmarks" / "maniskill" / "prepare-assets.py"
    spec = importlib.util.spec_from_file_location("prepare_assets_main_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    manifest = tmp_path / "benchmark-manifest.json"
    manifest.write_text(json.dumps({
        "benchmark_protocols": {
            "maniskill": {
                "maniskill_source_commit": "abc",
                "suites": {"s": ["anymal_reach"]},
                "profiles": {
                    "anymal_reach": {
                        "task_id": "AnymalC-Reach-v1",
                        "robot_uid": "anymal_c",
                        "asset_download_ids": [],
                    }
                },
            }
        }
    }), encoding="utf-8")

    downloaded: list[str] = []

    def fake_download(source, non_interactive=True):
        downloaded.append(source.target_path)
        dest = Path(source.output_dir) / source.target_path
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "robot.urdf").write_text("<robot/>", encoding="utf-8")

    fake_source = SimpleNamespace(
        url="https://example.invalid/anymal_c.zip",
        checksum="0" * 64,
        output_dir=str(asset_dir),
        target_path="robots/anymal_c",
        filename="anymal_c.zip",
    )
    ms_pkg = types.ModuleType("mani_skill")
    ms_envs = types.ModuleType("mani_skill.envs")
    ms_utils = types.ModuleType("mani_skill.utils")
    ms_assets = types.ModuleType("mani_skill.utils.assets")
    ms_assets.DATA_GROUPS = {"anymal_c": ["anymal_c_src"]}
    ms_assets.DATA_SOURCES = {"anymal_c_src": fake_source}
    ms_assets.expand_data_group_into_individual_data_source_ids = lambda uid: ["anymal_c_src"]
    ms_dl = types.ModuleType("mani_skill.utils.download_asset")
    ms_dl.download = fake_download
    ms_reg = types.ModuleType("mani_skill.utils.registration")
    ms_reg.REGISTERED_ENVS = {"AnymalC-Reach-v1": SimpleNamespace(asset_download_ids=[])}
    ms_utils.assets = ms_assets
    ms_utils.download_asset = ms_dl

    for name, module in (
        ("mani_skill", ms_pkg),
        ("mani_skill.envs", ms_envs),
        ("mani_skill.utils", ms_utils),
        ("mani_skill.utils.assets", ms_assets),
        ("mani_skill.utils.download_asset", ms_dl),
        ("mani_skill.utils.registration", ms_reg),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(sys, "argv", [
        "prepare-assets.py",
        "--benchmark-manifest", str(manifest),
        "--asset-dir", str(asset_dir),
        "--task-id", "AnymalC-Reach-v1",
        "--download",
    ])
    return mod, asset_dir, downloaded


def test_prepare_assets_resolves_robot_uid_and_skips_lock_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    mod, asset_dir, downloaded = _prepare_assets_with_fake_robot(tmp_path, monkeypatch)
    mod.main()
    first = json.loads(capsys.readouterr().out)
    assert downloaded == ["robots/anymal_c"]
    assert first["assets"][0]["uid"] == "anymal_c_src"
    assert first["assets"][0]["present"] is True
    provenance = list((asset_dir / ".asset-provenance").glob("*.json"))
    assert len(provenance) == 1
    assert json.loads(provenance[0].read_text(encoding="utf-8"))["assets"][0]["downloaded"] is True

    # Lock-free fast path: when all assets are already present, asset_dir_lock is never entered.
    def fail_lock(_path):
        raise AssertionError("lock must not be acquired when all assets are present")

    monkeypatch.setattr(mod, "asset_dir_lock", fail_lock)
    mod.main()
    second = json.loads(capsys.readouterr().out)
    assert second["assets"][0]["present"] is True
    assert len(list((asset_dir / ".asset-provenance").glob("*.json"))) == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write into a read-only directory")
def test_prepare_assets_installs_when_provenance_dir_is_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    mod, asset_dir, downloaded = _prepare_assets_with_fake_robot(tmp_path, monkeypatch)
    # Another user created the shared provenance directory under umask 0022.
    provenance_dir = asset_dir / ".asset-provenance"
    provenance_dir.mkdir()
    provenance_dir.chmod(0o555)
    try:
        mod.main()
    finally:
        provenance_dir.chmod(0o755)
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert downloaded == ["robots/anymal_c"]
    assert result["assets"][0]["present"] is True
    assert "provenance_path" not in result
    assert f"Asset provenance not recorded at {provenance_dir}" in captured.err
    assert not list(provenance_dir.iterdir())


def test_prepare_assets_provenance_record_follows_umask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import stat

    mod, _asset_dir, _downloaded = _prepare_assets_with_fake_robot(tmp_path, monkeypatch)
    previous_umask = os.umask(0o002)
    try:
        mod.main()
    finally:
        os.umask(previous_umask)
    record = Path(json.loads(capsys.readouterr().out)["provenance_path"])
    assert stat.S_IMODE(record.stat().st_mode) == 0o666 & ~0o002
    assert json.loads(record.read_text(encoding="utf-8"))["provenance_path"] == str(record)


def test_maniskill_asset_errors_stream_and_remain_in_failure_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    import sys

    from roboscope_kit.runtime.benchmarks.maniskill.adapter import ensure_maniskill_assets

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    manifest = runtime / "benchmark-manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    (runtime / "prepare-assets.py").write_text(
        "import sys\nprint('download started', file=sys.stderr, flush=True)\n"
        "print('use --archive-dir or MANISKILL_ASSET_ARCHIVE_DIR', file=sys.stderr)\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="MANISKILL_ASSET_ARCHIVE_DIR"):
        ensure_maniskill_assets(
            python=Path(sys.executable), manifest_path=manifest, runtime_home=runtime / "home",
            asset_dir=runtime / "assets", profiles=[{"task_id": "PickCube-v1"}],
            stream_progress=True,
        )
    captured = capsys.readouterr()
    assert "download started" in captured.err
    assert "MANISKILL_ASSET_ARCHIVE_DIR" in captured.err


def _fake_prepare_runtime(tmp_path: Path, script: str) -> dict[str, Any]:
    import sys

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    manifest = runtime / "benchmark-manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    (runtime / "prepare-assets.py").write_text(script, encoding="utf-8")
    return {
        "python": Path(sys.executable), "manifest_path": manifest, "runtime_home": runtime / "home",
        "asset_dir": runtime / "assets", "profiles": [{"task_id": "PickCube-v1"}], "stream_progress": True,
    }


@pytest.mark.parametrize("binary_stderr", [True, False], ids=["buffer", "text-only"])
def test_maniskill_asset_progress_keeps_carriage_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binary_stderr: bool,
) -> None:
    import io
    import sys

    from roboscope_kit.runtime.benchmarks.maniskill.adapter import ensure_maniskill_assets

    kwargs = _fake_prepare_runtime(tmp_path, (
        "import sys\n"
        "for percent in (10, 50, 100):\n"
        "    sys.stderr.write(f'YCB {percent}%\\r')\n"
        "    sys.stderr.flush()\n"
        "sys.stderr.write('\\nchecksum mismatch\\n')\n"
        "raise SystemExit(1)\n"
    ))
    sink = (
        io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="", write_through=True)
        if binary_stderr else io.StringIO()
    )
    monkeypatch.setattr(sys, "stderr", sink)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ensure_maniskill_assets(**kwargs)
    forwarded = sink.buffer.getvalue().decode() if binary_stderr else sink.getvalue()
    assert forwarded == "YCB 10%\rYCB 50%\rYCB 100%\r\nchecksum mismatch\n"


def test_maniskill_asset_progress_keeps_draining_after_stderr_breaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import signal
    import sys
    import threading

    from roboscope_kit.runtime.benchmarks.maniskill.adapter import ensure_maniskill_assets

    pid_file = tmp_path / "prepare.pid"
    kwargs = _fake_prepare_runtime(tmp_path, (
        "import os, sys\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "for _ in range(8192):\n"
        "    sys.stderr.write('x' * 63 + '\\n')\n"
        "sys.stderr.write('\\ndownload failed\\n')\n"
        "raise SystemExit(1)\n"
    ))

    class BrokenStderr:
        def write(self, _text: str) -> int:
            raise BrokenPipeError("reader went away")

        def flush(self) -> None:
            raise BrokenPipeError("reader went away")

    errors: list[BaseException] = []

    def prepare() -> None:
        try:
            ensure_maniskill_assets(**kwargs)
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(sys, "stderr", BrokenStderr())
    worker = threading.Thread(target=prepare, daemon=True)
    worker.start()
    worker.join(timeout=10)
    hung = worker.is_alive()
    if hung:
        os.kill(int(pid_file.read_text()), signal.SIGKILL)
        worker.join(timeout=10)
    assert not hung, "asset preparation stopped draining stderr after the terminal went away"
    assert len(errors) == 1 and "download failed" in str(errors[0])


def test_maniskill_vulkan_icd_auto_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from roboscope_kit.policy import PolicyExecutionContract
    from roboscope_kit.runtime.benchmark import vulkan
    from roboscope_kit.runtime.benchmark.adapters import WorkerContext
    from roboscope_kit.runtime.benchmarks.maniskill import adapter as ms_adapter

    icd_dir = tmp_path / "icd.d"
    icd_dir.mkdir()
    nvidia = icd_dir / "nvidia_icd.json"
    nvidia.write_text("{}\n", encoding="utf-8")
    (icd_dir / "nvidia_icd_vksc.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(vulkan, "VULKAN_ICD_DIRS", (str(icd_dir),))
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)

    assert vulkan.nvidia_vulkan_icd_env() == {"VK_ICD_FILENAMES": str(nvidia)}
    assert vulkan.nvidia_vulkan_icd_env({"VK_ICD_FILENAMES": "/custom/icd.json"}) == {}
    assert vulkan.nvidia_vulkan_icd_env({"VK_DRIVER_FILES": "/custom/icd.json"}) == {}

    # When no nvidia_icd.json is present and require_nvidia=False, return empty without failing.
    nvidia.unlink()
    assert vulkan.nvidia_vulkan_icd_env() == {}
    nvidia.write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(ms_adapter, "nvidia_vulkan_icd_env", lambda: {"VK_ICD_FILENAMES": str(nvidia)})
    runtime = tmp_path / "rt"
    runtime.mkdir()
    adapter = ManiSkillBenchmarkAdapter(ManiSkillRuntimeConfig(
        python=runtime / "python", manifest_path=runtime / "benchmark-manifest.json",
        runtime_home=runtime / "home", asset_dir=runtime / "assets", suite="mixed",
        profiles=validate_profiles(_protocol(), "mixed"), envs_per_worker=2,
    ))
    context = WorkerContext(
        worker_id=0, gpu_slot=0, replica_id=0, gpu_device="0", replica_port=0,
        replica_socket=tmp_path / "replica.sock", queue_dir=tmp_path / "queue",
        state_dir=tmp_path / "state", output_dir=tmp_path,
        execution_contract=PolicyExecutionContract(
            benchmark="maniskill", action_representation="maniskill.native-controller-v1",
        ),
    )
    spec = adapter.worker_process(context)
    assert spec.env["VK_ICD_FILENAMES"] == str(nvidia)
