import json
from pathlib import Path

import pytest
from benchmarks.roboinf.compare_clear import compare

from roboscope_kit import PolicyCapabilities, get_benchmark_spec, negotiate_policy_action_contract
from roboscope_kit.runtime.benchmark.adapters import WorkerContext
from roboscope_kit.runtime.benchmarks.roboinf.factory import Adapter, Factory


def test_worker_reuses_simulator_but_starts_distinct_policy_episodes(tmp_path):
    import sys
    from types import SimpleNamespace

    from roboscope_kit.runtime.benchmarks.roboinf.rollout import run_case, simulator

    fake = tmp_path / "sim.py"
    fake.write_text(
        "import sys, msgpack\nfrom multiprocessing.connection import Connection\n"
        "with Connection(int(sys.argv[-1])) as ch:\n"
        "    for i in range(2):\n"
        "        assert msgpack.unpackb(ch.recv_bytes()) == ['--case', str(i)]\n"
        "        ch.send_bytes(msgpack.packb(['reset', 'a task', 0]))\n"
        "        assert ch.recv_bytes() == b'ok'\n"
        "        ch.send_bytes(msgpack.packb(['done', i + 1]))\n"
    )
    opened, closed = [], []
    client = SimpleNamespace(
        reset=lambda episode: opened.append(episode.episode_id), end_episode=closed.append
    )
    with simulator((sys.executable, str(fake))) as channel:
        for i in range(2):
            assert run_case(client, channel, ["--case", str(i)], "task") == i + 1
    assert len(set(opened)) == 2 and opened == closed


def test_simulator_exit_status_does_not_mask_policy_errors():
    import sys

    from roboscope_kit.runtime.benchmarks.roboinf.rollout import simulator

    command = (sys.executable, "-c", "raise SystemExit(1)")
    with pytest.raises(ValueError, match="Policy failed"), simulator(command):
        raise ValueError("Policy failed")
    with pytest.raises(RuntimeError, match="Simulator exited with status 1"), simulator(command):
        pass


@pytest.mark.parametrize(("policy_name", "method"), [("gr00t", "gr00t"), (None, "policy")])
def test_worker_uses_policy_name_and_caps_cpu_threads(tmp_path, policy_name, method):
    from types import SimpleNamespace

    caps = PolicyCapabilities(("roboinf",), (), policy_name=policy_name)
    assert PolicyCapabilities.from_dict(caps.to_dict()).policy_name == policy_name
    contract = negotiate_policy_action_contract(get_benchmark_spec("roboinf", "test"), caps)
    worker = WorkerContext(
        worker_id=0, gpu_slot=0, gpu_device="2", replica_id=0, replica_port=0,
        replica_socket=tmp_path / "policy.sock", queue_dir=tmp_path, state_dir=tmp_path,
        output_dir=tmp_path, execution_contract=contract,
    )
    adapter = Adapter(SimpleNamespace(runtime_path=lambda name: tmp_path / name), [], "test")
    spec = adapter.worker_process(worker)
    assert spec.command[spec.command.index("--method") + 1] == method
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert spec.env[variable] == "1"


@pytest.mark.parametrize("domain", ["test", "test_random"])
def test_only_scorable_actions_can_be_negotiated(domain):
    manifest = Path(__file__).resolve().parents[3] / "benchmarks/roboinf/benchmark-manifest.json"
    protocol = json.loads(manifest.read_text())["benchmark_protocols"]["roboinf"]
    assert protocol["action_specs"] == ["joint14_absolute"]
    spec = get_benchmark_spec("roboinf", domain)
    assert spec.action.dimension == 14
    assert spec.supported_action_representations == ("roboinf.joint14_absolute",)
    assert "state.eef" not in {f.name for f in spec.features}
    policy = PolicyCapabilities(
        ("roboinf",), (), action_representations={"roboinf": "roboinf.eef16_absolute_wxyz"}
    )
    with pytest.raises(ValueError, match="unsupported by roboinf"):
        negotiate_policy_action_contract(spec, policy)


def test_random_receipts_cannot_be_replaced_by_paired_clear_results():
    from types import SimpleNamespace

    Factory.validate_suite("test_random")
    with pytest.raises(ValueError):
        Factory.validate_suite("val")
    adapter = Adapter(None, [{"case_id": "paired", "task": "task"}], "test_random")
    metadata = {
        "case_id": "paired",
        "task": "task",
        "task_success": True,
        "instruction_success": False,
        "domain": "test",
    }
    results = [
        SimpleNamespace(records=[SimpleNamespace(record_id="paired", success=True, metadata=metadata)])
    ]
    with pytest.raises(ValueError, match="Invalid"):
        adapter.aggregate(results)
    metadata["domain"] = "test_random"
    assert adapter.metadata()["suite"] == "test_random"
    assert adapter.aggregate(results)["tasks"]["task"] == {"cases": 1, "TR": 1, "JR": 0}


def judgments(n):
    return [
        {"case_id": str(i), "domain": "test", "task_success": False, "instruction_success": True}
        for i in range(n)
    ]


def test_macro_boundary_and_joint_semantics():
    cases = {str(i): "a" for i in range(100)}
    old = judgments(100)
    new = judgments(100)
    for row in new[:2]:
        row.update(task_success=True, instruction_success=False)
    result = compare(cases, old, new)
    assert not result["passed"]
    assert result["macro"] == {"TR": {"delta_pp": 2}, "JR": {"delta_pp": 0}}
    new[2]["task_success"] = True
    assert not compare(cases, old, new)["passed"]


def test_per_task_gate_even_when_macro_matches():
    old, new = judgments(40), judgments(40)
    cases = {str(i): str(i // 20) for i in range(40)}
    for i in (0, 1):
        old[i]["task_success"] = new[20 + i]["task_success"] = True
    assert not compare(cases, old, new)["passed"]


def test_equal_counts_with_opposite_paired_outcomes():
    rows = judgments(2)
    rows[0]["task_success"] = True
    cases = {"0": "task", "1": "task"}
    assert compare(cases, rows, rows)["passed"]
    swapped = [{**r, "case_id": str(1 - i)} for i, r in enumerate(rows)]
    assert not compare(cases, rows, swapped)["passed"]


@pytest.mark.parametrize("bad", ["missing", "duplicate", "unknown", "wrong_domain", "non_boolean"])
def test_invalid_records(bad):
    old, new = judgments(2), judgments(2)
    if bad == "missing":
        new.pop()
    elif bad == "duplicate":
        new.append(new[0])
    elif bad == "unknown":
        new[0]["case_id"] = "other"
    elif bad == "wrong_domain":
        new[0]["domain"] = "val"
    else:
        new[0]["instruction_success"] = 0
    with pytest.raises(ValueError):
        compare({"0": "a", "1": "b"}, old, new)


@pytest.mark.parametrize(
    "field,value",
    [
        ("case_id", "other"),
        ("domain", "test"),
        ("task_success", 0),
        ("instruction_success", True),
        ("action_count", 399),
        ("passive_steps", 249),
        ("physics_steps", 250),
        ("samples", 123),
        ("prediction_sha256", "other"),
        ("protocol", "other"),
        ("task", "place_fan"),
    ],
)
def test_live_receipt_binds_physics_to_one_prediction(field, value):
    from roboscope_kit.runtime.benchmarks.roboinf.worker import check_receipt

    decision = dict(
        case_id="a",
        domain="test_random",
        task_success=False,
        instruction_success=False,
        prediction_sha256="test-hash",
    )
    shadow = dict(
        decision,
        task="place_bottle",
        protocol="roboinf.paper_table.origin_archive.v2",
        action_count=400,
        passive_steps=250,
        samples=1001,
        physics_steps=1000,
    )
    args = ("a", "test_random", "test-hash", "place_bottle", 400)
    check_receipt(shadow, *args)
    with pytest.raises(ValueError, match="Invalid rollout"):
        check_receipt({**shadow, field: value}, *args)


def test_schedule_selected_cases_by_descending_budget_with_stable_ties():
    from types import SimpleNamespace

    manifest = SimpleNamespace(benchmark_protocols={"roboinf": {
        "task_budgets": {"place_bottle": 400, "stack_blocks": 1200, "open_laptop": 700},
    }})
    rows = [{"case_id": str(i), "task": t} for i, t in enumerate(
        ("place_bottle", "open_laptop", "stack_blocks", "open_laptop")
    )]
    items = Adapter(manifest, rows, "test").work_items()
    assert [item.ordinal for item in items] == list(range(4))
    assert [item.item_id for item in items] == ["2", "1", "3", "0"]


def test_manifest_autotune_defaults_and_probe_sizing(monkeypatch):
    from types import SimpleNamespace

    import roboscope_kit.runtime.benchmarks.roboinf.factory as roboinf_factory
    from roboscope_kit.runtime.benchmark.autotune import resolve_limits
    from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest

    manifest_path = Path(__file__).resolve().parents[3] / "benchmarks/roboinf/benchmark-manifest.json"
    manifest = load_benchmark_manifest(manifest_path)
    limits = resolve_limits(manifest.defaults)
    assert limits.candidate_timeout_s == 1800.0
    assert limits.total_budget_s == 1800.0
    assert limits.replica_memory_backoff is True

    fake_rows = [{"case_id": str(i), "task": "place_bottle"} for i in range(10)]
    monkeypatch.setattr(roboinf_factory, "cases", lambda _manifest: fake_rows)
    request = SimpleNamespace(suite="test")
    factory = Factory()

    assert len(factory.create_probe(request, manifest, concurrency=1).rows) == 3
    assert len(factory.create_probe(request, manifest, concurrency=2).rows) == 6
    assert len(factory.create_probe(request, manifest, concurrency=4).rows) == 10

    elapsed_manifest = SimpleNamespace(
        defaults={**manifest.defaults, "autotune_throughput_estimator": "elapsed"}
    )
    assert len(factory.create_probe(request, elapsed_manifest, concurrency=4).rows) == 4


def test_simulator_oom_stderr_is_classified_as_worker_oom(tmp_path):
    import sys

    from roboscope_kit.runtime.benchmark import ProcessSpec
    from roboscope_kit.runtime.benchmark.processes import ProcessFailureKind, start_process

    fake_sim = tmp_path / "oom_sim.py"
    fake_sim.write_text(
        "import sys\n"
        "sys.stderr.write('RuntimeError: cannot create buffer\\n')\n"
        "sys.stderr.flush()\n"
        "raise SystemExit(1)\n",
        encoding="utf-8",
    )
    worker_script = (
        "import sys\n"
        "from roboscope_kit.runtime.benchmarks.roboinf.rollout import simulator\n"
        f"with simulator((sys.executable, {str(fake_sim)!r})) as ch:\n"
        "    ch.recv_bytes()\n"
    )
    spec = ProcessSpec(
        command=(sys.executable, "-c", worker_script),
        env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    managed = start_process(spec, tmp_path / "worker.log", ready_timeout_s=5.0, wait_until_ready=False)
    try:
        assert managed.process.wait(timeout=15) != 0
        assert managed.failure_kind() == ProcessFailureKind.OOM
    finally:
        managed.stop()


@pytest.mark.parametrize("full_formal", [False, True])
def test_roboinf_partial_shard_aggregate_and_merge_match_whole(tmp_path, monkeypatch, full_formal):
    from types import SimpleNamespace

    import roboscope_kit.runtime.benchmarks.roboinf.factory as roboinf_factory
    from roboscope_kit.benchmark_specs import BenchmarkName
    from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
    from roboscope_kit.runtime.benchmark.orchestrator import aggregate_standard_results
    from roboscope_kit.runtime.benchmark.queue import WorkQueue, item_filename
    from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkResult
    from roboscope_kit.runtime.benchmark.shard_merge import merge_shards
    from roboscope_kit.runtime.benchmark.sharding import plan_shard, shard_build

    counts = (
        {"turn_switch": 101, "open_laptop": 160, "place_bottle": 600}
        if full_formal
        else {"turn_switch": 3, "open_laptop": 4}
    )
    rows = [{"case_id": f"{t}-{i}", "task": t} for t, n in counts.items() for i in range(n)]
    monkeypatch.setattr(roboinf_factory, "cases", lambda _manifest: rows)
    manifest_path = Path(__file__).resolve().parents[3] / "benchmarks/roboinf/benchmark-manifest.json"
    manifest = load_benchmark_manifest(manifest_path)
    request = SimpleNamespace(
        benchmark=BenchmarkName.ROBOINF,
        suite="test",
        checkpoint_path=tmp_path / "ckpt",
        output_dir=tmp_path / "unused",
        episodes=None,
        quick_test=False,
        evaluation_config_path=None,
        tasks=None,
    )
    adapter = Factory().create(request, manifest)
    full_items = list(adapter.work_items())

    def result_for(index, item):
        tr = index % 3 == 0
        jr = tr and index % 2 == 0
        record = EvaluationRecord(
            record_id=item.item_id,
            success=tr,
            steps=50,
            elapsed_s=0.25,
            metadata={
                "case_id": item.item_id,
                "task": item.group_id,
                "domain": "test",
                "task_success": tr,
                "instruction_success": jr,
            },
        )
        return WorkResult(item.item_id, item.group_id, 0, (record,))

    results_by_id = {item.item_id: result_for(i, item) for i, item in enumerate(full_items)}
    whole_official = adapter.aggregate([results_by_id[item.item_id] for item in full_items])
    assert whole_official["formal"] is full_formal

    build = shard_build(manifest)
    shard_dirs = []
    for shard_index in range(2):
        selected, meta = plan_shard(full_items, shard_index, 2, 500, build=build)
        shard_results = [results_by_id[item.item_id] for item in selected]
        with pytest.raises(ValueError, match="Incomplete RoboInF workload"):
            adapter.aggregate(shard_results)
        partial = adapter.aggregate_partial(shard_results)
        assert partial["partial"] is True
        assert partial["formal"] is False
        shard_dir = tmp_path / f"shard-{shard_index}"
        completed = WorkQueue(shard_dir / "queue").completed_dir
        completed.mkdir(parents=True)
        for item, res in zip(selected, shard_results, strict=True):
            (completed / item_filename(item)).write_text(json.dumps(res.to_dict()), encoding="utf-8")
        total = sum(item.expected_results for item in selected)
        (shard_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "sdk_version": 1,
                    "benchmark": adapter.metadata(),
                    "items": [item.to_dict() for item in selected],
                    "total_records": total,
                    "shard": meta,
                }
            ),
            encoding="utf-8",
        )
        (shard_dir / "result.json").write_text(
            json.dumps(
                {
                    "sdk_version": 1,
                    "benchmark": adapter.metadata(),
                    "shard": meta,
                    "result": aggregate_standard_results(shard_results, total),
                    "official_result": partial,
                }
            ),
            encoding="utf-8",
        )
        shard_dirs.append(shard_dir)

    merged = merge_shards(
        benchmark=BenchmarkName.ROBOINF,
        suite="test",
        episodes=None,
        manifest_path=manifest_path,
        shard_dirs=shard_dirs,
    )
    assert merged["official_result"] == whole_official
