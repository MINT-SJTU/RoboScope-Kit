# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Simulator-free checks for RoboTwin's seed cache tooling, archive integrity, and retired-seed guard."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import pickle
import sys
import tarfile
from pathlib import Path

import pytest

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
from roboscope_kit.runtime.benchmarks.robotwin.adapter import ROBOTWIN_ALL_TASKS
from roboscope_kit.runtime.benchmarks.robotwin.factory import (
    RETIRED_DEMO_RANDOMIZED_GENERATION,
    RoboTwinBenchmarkFactory,
)
from roboscope_kit.runtime.benchmarks.robotwin.seed_cache import validate_seed_cache

REPO_ROOT = Path(__file__).resolve().parents[3]
ROBOTWIN_DIR = REPO_ROOT / "benchmarks/robotwin"
SCRIPT = ROBOTWIN_DIR / "prepare_seed_cache.py"

# SHA-256 over the sorted {member_name: file_sha256} map of all 50 demo_clean .pkl files.
FROZEN_DEMO_CLEAN_BUNDLE_SHA256 = (
    "97cab15f340598ae2254c75e694f66743fcccb91558c10ec8a847a9d45fb1197"
)


@pytest.fixture
def prepare():
    spec = importlib.util.spec_from_file_location("prepare_seed_cache", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse(prepare, monkeypatch, tmp_path, *extra):
    argv = ["--robotwin-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache")]
    argv += [
        "--task-config",
        "demo_randomized",
        "--gpu-count",
        "1",
        "--target-valid",
        "3",
        "--seed-batch-size",
        "10",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *argv])
    return prepare.parse_args()


def entry(seed):
    return {"seed": seed, "episode_info": {"info": {}}}


def scan(prepare, monkeypatch, args, *, existing=(), valid_offsets_per_call=((0, 1, 2),)):
    """Run ``prepare_task`` against a fake scanner and return ``(seed_start, seed_count)`` per batch."""
    path = args.cache_dir / args.task_config / "click_bell.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if existing:
        path.write_bytes(pickle.dumps([entry(seed) for seed in existing]))
    batches = []
    call_index = 0

    def run(command, **_kwargs):
        nonlocal call_index
        start = int(command[command.index("--seed-start") + 1])
        count = int(command[command.index("--seed-count") + 1])
        batches.append((start, count))
        offsets = valid_offsets_per_call[min(call_index, len(valid_offsets_per_call) - 1)]
        call_index += 1
        entries = prepare.load_existing(path)
        for offset in offsets:
            if offset < count:
                entries.append(entry(start + offset))
        entries.sort(key=lambda item: int(item["seed"]))
        path.write_bytes(pickle.dumps(entries[: args.target_valid]))

    monkeypatch.setattr(prepare.subprocess, "run", run)
    prepare.prepare_task(args, "click_bell", 0)
    return batches


def test_seed_start_defaults_to_the_upstream_evaluation_seed(prepare, monkeypatch, tmp_path):
    args = parse(prepare, monkeypatch, tmp_path)
    assert args.seed_start == 100000
    prepare.validate_args(args)


@pytest.mark.parametrize(
    "extra, start",
    [((), 100000), (("--seed-start", "1000000"), 1000000), (("--seed-start", "0"), 0)],
)
def test_empty_cache_scans_from_seed_start(prepare, monkeypatch, tmp_path, extra, start):
    args = parse(prepare, monkeypatch, tmp_path, *extra)
    assert scan(prepare, monkeypatch, args) == [(start, 10)]


def test_multi_batch_cursor_advances_monotonically_without_rescanning_failed_tail(
    prepare, monkeypatch, tmp_path
):
    args = parse(prepare, monkeypatch, tmp_path)
    # Batch 1 finds only offset 2 (tail 3..9 failed); batch 2 must start at 100010, not 100003.
    batches = scan(prepare, monkeypatch, args, valid_offsets_per_call=((2,), (0, 5)))
    assert batches == [(100000, 10), (100010, 10)]


def test_zero_valid_batch_advances_to_next_batch(prepare, monkeypatch, tmp_path):
    args = parse(prepare, monkeypatch, tmp_path)
    batches = scan(prepare, monkeypatch, args, valid_offsets_per_call=((), (1,), (0, 4)))
    assert batches == [(100000, 10), (100010, 10), (100020, 10)]


def test_exhausting_max_candidates_raises(prepare, monkeypatch, tmp_path):
    args = parse(prepare, monkeypatch, tmp_path, "--max-candidates", "15")
    with pytest.raises(RuntimeError, match="tested 15 candidates without finding 3 valid seeds"):
        scan(prepare, monkeypatch, args, valid_offsets_per_call=((), ()))


def test_partial_cache_resumes_after_its_last_seed(prepare, monkeypatch, tmp_path):
    args = parse(prepare, monkeypatch, tmp_path)
    batches = scan(prepare, monkeypatch, args, existing=[100004], valid_offsets_per_call=((0,), (0,)))
    assert batches == [(100005, 10), (100015, 10)]


def test_existing_cache_before_seed_start_is_rejected(prepare, monkeypatch, tmp_path):
    args = parse(prepare, monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="contains seed 7 < --seed-start 100000"):
        scan(prepare, monkeypatch, args, existing=[7])


def test_next_seed_rejects_seeds_before_seed_start(prepare):
    assert prepare.next_seed([], 100000) == 100000
    assert prepare.next_seed([entry(100004), entry(100009)], 100000) == 100010
    with pytest.raises(ValueError, match="precedes --seed-start"):
        prepare.next_seed([entry(99999)], 100000)


def test_negative_seed_start_and_max_candidates_are_rejected(prepare, monkeypatch, tmp_path):
    args = parse(prepare, monkeypatch, tmp_path, "--seed-start", "-1")
    with pytest.raises(ValueError, match="seed-start must not be negative"):
        prepare.validate_args(args)
    args = parse(prepare, monkeypatch, tmp_path, "--max-candidates", "-5")
    with pytest.raises(ValueError, match="max-candidates must not be negative"):
        prepare.validate_args(args)


def test_non_integer_seed_start_is_rejected(prepare, monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        parse(prepare, monkeypatch, tmp_path, "--seed-start", "first")


def _retired_manifest(tmp_path: Path):
    manifest_data = json.loads((ROBOTWIN_DIR / "benchmark-manifest.json").read_text(encoding="utf-8"))
    manifest_data["runtime"]["seed_generations"]["demo_randomized"] = RETIRED_DEMO_RANDOMIZED_GENERATION
    manifest_path = tmp_path / "benchmark-manifest.json"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    for rel in (
        "env/bin/python",
        "RoboTwin/script/eval_policy.py",
        "RoboTwin/policy/Your_Policy/deploy_policy.yml",
        "roboscope_robotwin_launcher.py",
        "roboscope_robotwin_render.py",
        "roboscope_robotwin_seed_scan.py",
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")
    (tmp_path / "seed-cache").mkdir(exist_ok=True)
    return load_benchmark_manifest(manifest_path)


@pytest.mark.parametrize("quick_test", [False, True])
def test_factory_refuses_retired_demo_randomized_generation(tmp_path, quick_test):
    manifest = _retired_manifest(tmp_path)
    factory = RoboTwinBenchmarkFactory()
    request = BenchmarkRunRequest(
        benchmark=BenchmarkName.ROBOTWIN,
        suite="demo_randomized",
        checkpoint_path=Path("/ckpt"),
        output_dir=tmp_path / "out",
        episodes=None,
        quick_test=quick_test,
    )
    with pytest.raises(
        RuntimeError, match="retired demo_randomized seed generation.*roboscope build robotwin"
    ):
        factory.create(request, manifest)


def test_self_test_refuses_retired_demo_randomized_generation(tmp_path):
    manifest = _retired_manifest(tmp_path)
    factory = RoboTwinBenchmarkFactory()
    with pytest.raises(
        RuntimeError, match="retired demo_randomized seed generation.*roboscope build robotwin"
    ):
        factory.self_test(manifest, tmp_path / "self-test")


def test_committed_seed_archive_matches_manifest_and_preserves_demo_clean(tmp_path):
    manifest = load_benchmark_manifest(ROBOTWIN_DIR / "benchmark-manifest.json")
    protocol = manifest.benchmark_protocols[BenchmarkName.ROBOTWIN]
    archive_name = str(manifest.runtime["seed_cache_archive_path"])
    archive_path = ROBOTWIN_DIR / archive_name
    assert archive_path.is_file(), f"missing committed archive {archive_path}"

    raw = archive_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest.runtime["seed_cache_archive_sha256"]
    # Deterministic gzip header: mtime bytes [4:8] must be zero.
    assert raw[4:8] == b"\x00\x00\x00\x00"

    assert (
        manifest.runtime["seed_generations"]["demo_randomized"]
        != RETIRED_DEMO_RANDOMIZED_GENERATION
    )
    randomized_start = int(
        protocol["suites"]["demo_randomized"]["seed_selection"]["candidate_start"]
    )
    assert randomized_start >= 100000

    clean_hashes: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        assert names == sorted(names)
        for member in members:
            assert member.uid == 0 and member.gid == 0 and member.mtime == 0

        for suite in ("demo_clean", "demo_randomized"):
            suite_protocol = protocol["suites"][suite]
            episodes = int(suite_protocol["episodes_per_task"])
            candidate_start = int(suite_protocol["seed_selection"]["candidate_start"])
            for task in ROBOTWIN_ALL_TASKS:
                member_name = f"seed-cache/{suite}/{task}.pkl"
                payload = archive.extractfile(member_name).read()
                if suite == "demo_clean":
                    clean_hashes[member_name] = hashlib.sha256(payload).hexdigest()
                extracted = tmp_path / f"{suite}-{task}.pkl"
                extracted.write_bytes(payload)
                entries = validate_seed_cache(extracted, episodes)
                assert len(entries) == episodes
                seeds = [int(item["seed"]) for item in entries]
                assert seeds == sorted(set(seeds))
                assert seeds[0] >= candidate_start

    bundle_digest = hashlib.sha256(
        json.dumps(clean_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert bundle_digest == FROZEN_DEMO_CLEAN_BUNDLE_SHA256


def test_scanner_command_caps_stagger_to_initial_wave(prepare, monkeypatch, tmp_path):
    args = parse(prepare, monkeypatch, tmp_path, "--max-workers", "4")
    cmd_first = prepare.scanner_command(args, "click_bell", 100000, 3)
    cmd_later = prepare.scanner_command(args, "click_bell", 100000, 10)
    assert cmd_first[cmd_first.index("--init-stagger-s") + 1] == "15"
    assert cmd_later[cmd_later.index("--init-stagger-s") + 1] == "0"


def test_release_task_scene_clears_sapien_render_cache_after_dropping_namespace(monkeypatch):
    import types

    monkeypatch.setitem(sys.modules, "yaml", types.ModuleType("yaml"))
    spec = importlib.util.spec_from_file_location(
        "roboscope_robotwin_launcher_test", ROBOTWIN_DIR / "roboscope_robotwin_launcher.py"
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    events: list[str] = []

    class TrackedScene:
        def __del__(self):
            events.append("scene_freed")

    fake_sapien = types.ModuleType("sapien")
    fake_sapien.render = types.SimpleNamespace(clear_cache=lambda: events.append("clear_cache"))
    monkeypatch.setitem(sys.modules, "sapien", fake_sapien)

    namespace = {"TASK_ENV": TrackedScene()}
    launcher._release_task_scene(namespace)

    assert namespace == {}
    assert events == ["scene_freed", "clear_cache"]


@pytest.mark.parametrize(
    "script_name",
    ["roboscope_robotwin_seed_scan.py", "roboscope_robotwin_launcher.py"],
)
def test_cluttered_table_reset_patch_prevents_mutable_default_drift(monkeypatch, script_name):
    import types

    monkeypatch.setitem(sys.modules, "yaml", types.ModuleType("yaml"))
    spec = importlib.util.spec_from_file_location(
        f"test_{script_name.replace('.', '_')}", ROBOTWIN_DIR / script_name
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    seen_xlims: list[list[float]] = []

    class FakeBaseTask:
        table_xy_bias = [0.3, 0.0]

        def get_cluttered_table(
            self,
            cluttered_numbers=10,
            xlim=[-0.59, 0.59],  # noqa: B006
            ylim=[-0.34, 0.34],  # noqa: B006
            zlim=[0.741],  # noqa: B006
        ):
            xlim[0] += self.table_xy_bias[0]
            xlim[1] += self.table_xy_bias[0]
            seen_xlims.append(list(xlim))
            return xlim

    fake_envs = types.ModuleType("envs")
    fake_base = types.ModuleType("envs._base_task")
    fake_base.Base_Task = FakeBaseTask
    monkeypatch.setitem(sys.modules, "envs", fake_envs)
    monkeypatch.setitem(sys.modules, "envs._base_task", fake_base)

    module.install_cluttered_table_reset_patch()
    task = FakeBaseTask()
    task.get_cluttered_table()
    task.get_cluttered_table()
    task.get_cluttered_table()

    assert seen_xlims == [
        pytest.approx([-0.29, 0.89]),
        pytest.approx([-0.29, 0.89]),
        pytest.approx([-0.29, 0.89]),
    ]


def test_release_task_scene_does_not_clear_an_uninitialized_cpu_render_cache(monkeypatch):
    import sys
    from types import SimpleNamespace

    from benchmarks.robotwin import roboscope_robotwin_launcher as launcher

    calls = []
    monkeypatch.setenv("ROBOTWIN_RENDER_SERVICE", "/render.sock")
    monkeypatch.setitem(sys.modules, "sapien", SimpleNamespace(
        render=SimpleNamespace(clear_cache=lambda: calls.append("clear-cache")),
    ))
    namespace = {"task": object()}
    launcher._release_task_scene(namespace)
    assert namespace == {}
    assert calls == []
