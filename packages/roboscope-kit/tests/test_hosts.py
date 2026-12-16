# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""``roboscope hosts`` and ``roboscope eval --hosts`` against a local stand-in for SSH.

The stand-in runs each script with ``sh`` in a home directory of its own per destination, so the launch,
status, stop, copy and merge scripts run for real; a stand-in ``roboscope`` answers ``eval --dry-run`` and
``hosts probe`` with the real command and either delegates ``eval``/``merge`` to real ``cli.main`` (when
``FAKE_REAL_CLI=1``) or writes small shard and merge results for fast workflow tests.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import roboscope_kit
from roboscope_kit import cli, hosts

FAKE_SSH = """
import os, subprocess, sys
destination, command = sys.argv[1], " ".join(sys.argv[2:])
down_file = os.environ.get("FAKE_DOWN_HOSTS_FILE")
down_hosts = set(open(down_file).read().split()) if down_file and os.path.exists(down_file) else set()
if destination.startswith("down") or destination in down_hosts:
    print(f"ssh: connect to host {destination} port 22: Connection refused", file=sys.stderr)
    sys.exit(255)
home = os.path.join(os.environ["FAKE_SSH_ROOT"], destination)
os.makedirs(home, exist_ok=True)
os.chdir(home)
sys.exit(subprocess.run(["sh", "-c", command], env={**os.environ, "HOME": home}).returncode)
"""

FAKE_ROBOSCOPE = """
import json, os, sys, time
sys.path.insert(0, {kit_root!r})
from roboscope_kit import cli

gpus = [] if os.environ.get("FAKE_GPUS") == "0" else ["Fake GPU"]
cli.gpu_names = lambda: list(gpus)
argv = sys.argv[1:]
if "--dry-run" in argv or argv[:2] == ["hosts", "probe"]:
    sys.exit(cli.main(argv))
if os.environ.get("FAKE_REAL_CLI") == "1" and argv[0] in ("eval", "merge"):
    sys.exit(cli.main(argv))

def value(flag):
    return argv[argv.index(flag) + 1]

if argv[0] == "eval":
    suite = argv[2] if len(argv) > 2 and not argv[2].startswith("-") else "suite"
    index, output = int(value("--shard-index")), value("--output-dir")
    os.makedirs(os.path.join(output, "queue", "completed"), exist_ok=True)
    with open(os.path.join(output, "manifest.json"), "w") as handle:
        json.dump({{"items": [{{"item_id": f"{{suite}}-{{index}}-{{n}}"}} for n in range(3)]}}, handle)
    time.sleep(float(os.environ.get("FAKE_EVAL_SECONDS", "0.2")))
    fail_file = os.environ.get("FAKE_FAIL_FILE")
    failing = open(fail_file).read().split() if fail_file and os.path.exists(fail_file) else []
    token = f"{{suite}}:{{index}}"
    matched = token if token in failing else (str(index) if str(index) in failing else None)
    if matched is not None:
        with open(fail_file, "w") as handle:
            handle.write(" ".join(item for item in failing if item != matched))
        print(json.dumps({{"command": "eval", "exit_code": 1,
                           "error": f"fake failure in {{suite}} shard {{index}}"}}))
        sys.exit(1)
    for n in range(3):
        with open(os.path.join(output, "queue", "completed", f"item-{{n}}.json"), "w") as handle:
            json.dump({{"item_id": f"{{suite}}-{{index}}-{{n}}"}}, handle)
    result = {{"result": {{"state": "complete", "episodes": 3, "successes": index + 1}}}}
    if "--episodes" in argv or "--tasks" in argv:
        result["selection"] = {{"partial": True, "episodes": 3, "full_episodes": 30}}
    with open(os.path.join(output, "result.json"), "w") as handle:
        json.dump(result, handle)
    print(json.dumps({{"command": "eval", "exit_code": 0}}))
    sys.exit(0)
if argv[0] == "merge":
    shard_dirs = [argv[i + 1] for i, item in enumerate(argv) if item == "--shard-dir"]
    output = value("--output-dir")
    loaded = [json.load(open(os.path.join(d, "result.json"))) for d in shard_dirs]
    results = [item["result"] for item in loaded]
    completed = [len(os.listdir(os.path.join(d, "queue", "completed"))) for d in shard_dirs]
    episodes, successes = sum(r["episodes"] for r in results), sum(r["successes"] for r in results)
    os.makedirs(output, exist_ok=True)
    payload = {{
        "merged": True, "shard_dirs": shard_dirs, "completed": completed, "argv": argv,
        "shard": {{"count": len(shard_dirs), "shards": shard_dirs}},
        "result": {{"state": "complete", "episodes": episodes, "successes": successes,
                    "success_rate": successes / episodes}},
    }}
    if any("selection" in item for item in loaded):
        payload["selection"] = {{
            "partial": True, "episodes": episodes, "full_episodes": 60,
        }}
    with open(os.path.join(output, "result.json"), "w") as handle:
        json.dump(payload, handle)
    sys.exit(0)
sys.exit(f"unexpected arguments {{argv}}")
"""


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Two reachable stand-in hosts ``a`` and ``b`` registered with the stand-in roboscope."""

    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("FAKE_SSH_ROOT", str(tmp_path / "hosts"))
    monkeypatch.delenv("ROBOSCOPE_HOME", raising=False)
    monkeypatch.delenv("ROBOSCOPE_RUN_CACHE_DIR", raising=False)
    ssh = tmp_path / "fake_ssh.py"
    ssh.write_text(textwrap.dedent(FAKE_SSH))
    roboscope = tmp_path / "fake_roboscope.py"
    kit_root = str(Path(roboscope_kit.__file__).resolve().parents[1])
    roboscope.write_text(textwrap.dedent(FAKE_ROBOSCOPE.format(kit_root=kit_root)))
    monkeypatch.setattr(hosts, "SSH_COMMAND", (sys.executable, str(ssh)))
    monkeypatch.setattr(hosts, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(hosts, "STOP_GRACE_SECONDS", 10.0)
    monkeypatch.setattr(hosts, "UNREACHABLE_GRACE_SECONDS", 10.0)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "benchmark-manifest.json").write_text(json.dumps({
        "schema_version": 3, "supported_benchmarks": ["libero", "robotwin"],
        "supported_suites": {
            "libero": ["libero_spatial", "libero_object", "libero_goal", "libero_10"],
            "robotwin": ["demo_clean", "demo_randomized"],
        },
        "protocol_versions": {"libero": "libero-v1", "robotwin": "robotwin-v1"},
        "defaults": {}, "benchmark_protocols": {},
        "runtime": {"python": sys.executable, "benchmark_root": str(runtime), "config_path": str(runtime)},
    }))
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "model.bin").write_bytes(b"weights")
    policy = tmp_path / "roboscope_policy.py"
    policy.write_text("")
    entry = {"roboscope": [sys.executable, str(roboscope)], "dir": "runs"}
    hosts.write_registry({"a": {"destination": "a", **entry}, "b": {"destination": "b", **entry}})
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return tmp_path


def _eval(
    lab: Path, *extra: str, suites: tuple[str, ...] = ("libero_10",), hosts_value: str = "a,b",
    output: str | None = "out",
) -> list[str]:
    argv = [
        "eval", "libero", *suites, "--policy", str(lab / "roboscope_policy.py"),
        "--checkpoint", str(lab / "ckpt"), "--runtime", str(lab / "runtime"),
        "--hosts", hosts_value,
    ]
    if output is not None:
        argv += ["--output-dir", str(lab / output)]
    return [*argv, *extra]


def _state(lab: Path, output: str = "out") -> dict:
    return json.loads((lab / output / hosts.STATE_NAME).read_text())


def test_every_eval_option_is_forwarded_or_set_per_host():
    parser = cli.build_parser()
    evaluate = parser._subparsers._group_actions[0].choices["eval"]
    dests = {action.dest for action in evaluate._actions} - {"help"}
    forwarded = {attribute for _, attribute in hosts.FORWARDED_VALUES + hosts.FORWARDED_FLAGS}
    assert dests == forwarded | hosts.CONTROLLER_OPTIONS
    assert not forwarded & hosts.CONTROLLER_OPTIONS


def test_hosts_resolve_registered_names_then_ssh_destinations(lab):
    resolved = hosts.resolve_hosts("a,root@gpu9")
    assert resolved[0]["destination"] == "a" and resolved[0]["dir"] == "runs"
    assert resolved[1] == {
        "name": "root@gpu9", "destination": "root@gpu9", "roboscope": ["roboscope"], "dir": "roboscope-runs",
    }
    for value in ("a,,b", "-oProxyCommand=x"):
        with pytest.raises(cli.UsageError):
            hosts.resolve_hosts(value)


def test_hosts_registry_lives_under_roboscope_home(lab, monkeypatch):
    assert hosts.hosts_registry_path() == lab / "user" / ".roboscope" / "hosts.json"
    monkeypatch.setenv("ROBOSCOPE_HOME", str(lab / "rh"))
    assert hosts.hosts_registry_path() == lab / "rh" / "hosts.json"


def test_copy_id_takes_the_port_out_of_an_ssh_uri():
    assert hosts.copy_id_argv("ssh://root@connect.example.com:15078") == [
        "ssh-copy-id", "-p", "15078", "root@connect.example.com",
    ]
    assert hosts.copy_id_argv("gpu1") == ["ssh-copy-id", "gpu1"]


@pytest.mark.parametrize("extra", [("--shard-index", "0"), ("--shard-count", "2"), ("--quick-test",)])
def test_hosts_assign_the_shards_themselves(lab, capsys, extra):
    assert cli.main(_eval(lab, *extra)) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert ("quick test cannot be sharded" if extra == ("--quick-test",) else "drop --shard") in err


def test_single_host_dry_run_reports_what_hosts_compare(lab, capsys, monkeypatch):
    monkeypatch.setattr(cli, "gpu_names", lambda: ["Fake GPU"])
    argv = _eval(lab, "--dry-run", "--json")
    idx = argv.index("--hosts")
    argv = argv[:idx] + argv[idx + 2:]
    assert cli.main(argv) == cli.EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] and report["kit_version"] == cli.kit_version()
    assert report["checkpoint"]["exists"] and report["checkpoint"]["files"] == 1
    assert len(report["manifest_sha256"]) == 64 and report["output_dir_in_use"] is False
    assert report["requires_gpu"] is True
    assert not (lab / "out").exists()
    assert not (lab / "work" / cli.RUNS_DIR_NAME).exists()


def test_eval_on_two_hosts_runs_each_shard_and_merges_on_the_first(lab, capsys):
    assert cli.main(_eval(lab, "--tasks", "0,1", "--episodes", "5")) == cli.EXIT_OK
    captured = capsys.readouterr()
    assert "libero/libero_10 on 2 hosts: 3/6 episodes succeeded (50.0%) [partial: 6 of 60 episodes]" in (
        captured.out
    )
    merged = json.loads((lab / "out" / "result.json").read_text())
    first = lab / "hosts" / "a" / "runs" / "out"
    assert merged["shard_dirs"] == [str(first / "shard-0"), str(first / "merge-inputs" / "shard-1")]
    assert merged["completed"] == [3, 3]
    assert "--runtime" in merged["argv"]
    assert merged["argv"][merged["argv"].index("--tasks") + 1] == "0,1"
    assert merged["argv"][merged["argv"].index("--episodes") + 1] == "5"
    state = _state(lab)
    assert [shard["state"] for shard in state["shards"]] == ["succeeded", "succeeded"]
    assert state["shards"][1]["remote_dir"] == str(lab / "hosts" / "b" / "runs" / "out")
    launched = (lab / "hosts" / "b" / "runs" / "out" / "shard-1.out").read_text()
    assert json.loads(launched)["exit_code"] == 0
    assert "shard 1 b: succeeded" in captured.err


def test_maniskill_host_summary_excludes_return_only_episodes(lab, monkeypatch, capsys):
    suite = "official_ppo_state_v1"
    manifest_path = lab / "runtime" / "benchmark-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["supported_benchmarks"] = ["maniskill"]
    manifest["supported_suites"] = {"maniskill": [suite]}
    manifest["protocol_versions"] = {"maniskill": "maniskill-v1"}
    manifest_path.write_text(json.dumps(manifest))

    # Substitute the simulator's merged artifact while exercising the two-host CLI.
    merged = {"result": {
        "state": "complete", "episodes": 9, "successes": 2, "success_rate": 2 / 3,
        "success_evaluated_episodes": 3, "return_evaluated_episodes": 6,
    }}
    monkeypatch.setattr(hosts, "merge_on_first_host", lambda *_: json.dumps(merged))
    argv = _eval(lab, suites=(suite,))
    argv[1] = "maniskill"
    assert cli.main(argv) == cli.EXIT_OK
    output = capsys.readouterr().out
    assert "on 2 hosts: 2/3 success-scored episodes succeeded (66.7%); 6 return-only episodes" in output


def test_dry_run_and_remote_eval_share_host_login_cwd(lab):
    for name in ("a", "b"):
        home = lab / "hosts" / name
        home.mkdir(parents=True, exist_ok=True)
        (home / "remote_policy.py").write_text("")
        ckpt = home / "ckpt"
        ckpt.mkdir()
        (ckpt / "w.bin").write_bytes(b"weights")
    argv = [
        "eval", "libero", "libero_10", "--policy", "remote_policy.py",
        "--checkpoint", "ckpt", "--runtime", str(lab / "runtime"),
        "--hosts", "a,b", "--output-dir", str(lab / "rel-out"),
    ]
    assert cli.main([*argv, "--dry-run", "--json"]) == cli.EXIT_OK
    assert cli.main(argv) == cli.EXIT_OK
    for index, name in enumerate(("a", "b")):
        home = lab / "hosts" / name
        cfg_files = list((home / ".roboscope" / "cache" / "policy-configs").glob("*.json"))
        assert cfg_files
        assert all(json.loads(cfg.read_text())["cwd"] == str(home) for cfg in cfg_files)
        out_line = json.loads((home / "runs" / "rel-out" / f"shard-{index}.out").read_text())
        assert out_line["exit_code"] == 0


def test_real_toy_eval_on_two_hosts_without_gpu_or_checkpoint(lab, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_GPUS", "0")
    monkeypatch.setenv("FAKE_REAL_CLI", "1")
    policy = str(Path(__file__).resolve().parents[3] / "benchmarks" / "toy" / "reach_policy.py")
    argv = [
        "eval", "toy", "reach", "--policy", policy, "--episodes", "2",
        "--hosts", "a,b", "--output-dir", str(lab / "toy-out"),
    ]
    assert cli.main(argv) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "toy/reach on 2 hosts: 6/6 episodes succeeded (100.0%) [partial: 6 of 30 episodes]" in out
    merged = json.loads((lab / "toy-out" / "result.json").read_text())
    assert merged["merged"] is True
    assert merged["official_result"]["formal"] is False
    assert merged["result"]["episodes"] == 6 and merged["result"]["successes"] == 6


def test_multi_suite_eval_runs_all_preflights_retries_only_failed_suite_and_summarizes(
    lab, monkeypatch, capsys,
):
    fail = lab / "fail"
    fail.write_text("libero_spatial:1")
    monkeypatch.setenv("FAKE_FAIL_FILE", str(fail))
    argv = _eval(lab, suites=("libero_spatial", "libero_goal"), output="multi-out")
    assert cli.main(argv) == cli.EXIT_FAILED
    assert not (lab / "multi-out" / "libero_spatial" / "result.json").exists()
    assert (lab / "multi-out" / "libero_goal" / "result.json").is_file()
    state = _state(lab, "multi-out")
    assert [s["state"] for s in state["suites"]["libero_spatial"]["shards"]] == ["succeeded", "failed"]
    assert [s["state"] for s in state["suites"]["libero_goal"]["shards"]] == ["succeeded", "succeeded"]

    # Rerunning follows the partial state: retries only libero_spatial shard 1, keeps libero_goal.
    capsys.readouterr()
    assert cli.main([*argv, "--json"]) == cli.EXIT_OK
    total = json.loads(capsys.readouterr().out)
    assert (total["episodes"], total["successes"], total["exit_code"]) == (12, 6, 0)
    assert [item["suite"] for item in total["suites"]] == ["libero_spatial", "libero_goal"]
    state = _state(lab, "multi-out")
    assert state["suites"]["libero_spatial"]["shards"][1]["attempts"] == ["shard-1", "shard-1-retry1"]
    assert state["suites"]["libero_goal"]["shards"][1]["attempts"] == ["shard-1"]


def test_omitted_suites_and_default_runs_gitignore(lab, capsys):
    # Omitted suites query default suites; calvin refuses before contacting hosts.
    assert cli.main(["eval", "calvin", "--policy", "p.py", "--checkpoint", "c", "--hosts", "a,b"]) == (
        cli.EXIT_USAGE
    )
    assert "calvin has no default suite" in capsys.readouterr().err

    # Unreachable host on omitted --output-dir leaves no ./roboscope-runs directory behind.
    assert cli.main(_eval(lab, "--hosts", "a,down1", suites=(), output=None)) == cli.EXIT_USAGE
    assert not (lab / "work" / cli.RUNS_DIR_NAME).exists()

    # Running robotwin with omitted suites queries host 0, creates ./roboscope-runs/.gitignore, and runs all.
    argv = [
        "eval", "robotwin", "--policy", str(lab / "roboscope_policy.py"),
        "--checkpoint", str(lab / "ckpt"), "--runtime", str(lab / "runtime"), "--hosts", "a,b",
    ]
    assert cli.main(argv) == cli.EXIT_OK
    runs_dir = lab / "work" / cli.RUNS_DIR_NAME
    assert (runs_dir / ".gitignore").read_text(encoding="utf-8") == cli.RUNS_GITIGNORE_TEXT
    out_dirs = [p for p in runs_dir.iterdir() if p.is_dir()]
    assert len(out_dirs) == 1
    assert (out_dirs[0] / "demo_clean" / "result.json").is_file()
    assert (out_dirs[0] / "demo_randomized" / "result.json").is_file()


def test_unreachable_host_stops_the_run_before_any_shard_starts(lab, capsys):
    assert cli.main(_eval(lab, hosts_value="a,down1")) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "down1" in err and "roboscope hosts add" in err
    assert not list((lab / "hosts").rglob("*.pid"))


def test_hosts_with_different_checkpoints_are_refused(lab, capsys):
    for name, content in (("a", b"one"), ("b", b"other")):
        checkpoint = lab / "hosts" / name / "ckpt"
        checkpoint.mkdir(parents=True)
        (checkpoint / "model.bin").write_bytes(content * (1 if name == "a" else 2))
    argv = _eval(lab)
    argv[argv.index("--checkpoint") + 1] = "ckpt"  # relative: each host's own home
    assert cli.main(argv) == cli.EXIT_USAGE
    assert "different checkpoint files" in capsys.readouterr().err


def test_a_failed_shard_gets_a_new_attempt_when_the_command_runs_again(lab, capsys, monkeypatch):
    fail = lab / "fail"
    fail.write_text("1")
    monkeypatch.setenv("FAKE_FAIL_FILE", str(fail))
    assert cli.main(_eval(lab)) == cli.EXIT_FAILED
    err = capsys.readouterr().err
    assert "fake failure in libero_10 shard 1" in err and "--output-dir" in err
    assert [shard["state"] for shard in _state(lab)["shards"]] == ["succeeded", "failed"]
    assert not (lab / "out" / "result.json").exists()
    assert cli.main(_eval(lab)) == cli.EXIT_OK
    state = _state(lab)
    assert state["shards"][1]["attempts"] == ["shard-1", "shard-1-retry1"]
    assert state["shards"][0]["attempts"] == ["shard-0"]
    merged = json.loads((lab / "out" / "result.json").read_text())
    assert merged["shard_dirs"][1].endswith("merge-inputs/shard-1-retry1")


def _simulate_host_b_dropout(lab: Path, monkeypatch) -> tuple[Path, object]:
    down_file = lab / "down_hosts"
    down_file.write_text("")
    monkeypatch.setenv("FAKE_DOWN_HOSTS_FILE", str(down_file))
    monkeypatch.setattr(hosts, "UNREACHABLE_GRACE_SECONDS", 0.25)
    polls = {"count": 0}
    real_poll = hosts.poll

    def dropping_poll(shards, *, states=frozenset({"running"})):
        polls["count"] += 1
        if polls["count"] == 2:
            down_file.write_text("b")
        return real_poll(shards, states=states)

    monkeypatch.setattr(hosts, "poll", dropping_poll)
    return down_file, real_poll


def test_unreachable_host_times_out_gracefully_and_recovers_finished_shard_on_rerun(
    lab, monkeypatch, capsys,
):
    down_file, real_poll = _simulate_host_b_dropout(lab, monkeypatch)
    assert cli.main(_eval(lab)) == cli.EXIT_FAILED
    err = capsys.readouterr().err
    assert "unreachable" in err
    state = _state(lab)
    assert state["shards"][0]["state"] == "succeeded"
    assert state["shards"][1]["state"] == "unreachable"

    # Wait until remote shard-1 finishes on b in the background, then bring b back and rerun.
    b_exit = lab / "hosts" / "b" / "runs" / "out" / "shard-1.exit"
    for _ in range(100):
        if b_exit.is_file():
            break
        time.sleep(0.05)
    assert b_exit.read_text().strip() == "0"
    monkeypatch.setattr(hosts, "poll", real_poll)

    # While b is still unreachable on rerun, hosts.json attempts are NOT mutated.
    assert cli.main(_eval(lab)) == cli.EXIT_USAGE
    assert _state(lab)["shards"][1]["attempts"] == ["shard-1"]

    # Once b is reachable again, _refresh_unreachable promotes shard-1 directly to succeeded without retry.
    down_file.write_text("")
    assert cli.main(_eval(lab)) == cli.EXIT_OK
    state = _state(lab)
    assert state["shards"][1]["attempts"] == ["shard-1"]
    assert state["shards"][1]["state"] == "succeeded"
    assert (lab / "out" / "result.json").is_file()


def test_multi_suite_stops_before_next_suite_when_host_times_out_unreachable(
    lab, monkeypatch, capsys,
):
    down_file, real_poll = _simulate_host_b_dropout(lab, monkeypatch)
    argv = _eval(lab, "--json", suites=("libero_spatial", "libero_goal"), output="multi-unreach")
    assert cli.main(argv) == cli.EXIT_FAILED
    total = json.loads(capsys.readouterr().out)
    assert total["failed"] == ["libero_spatial"]
    assert total["not_run"] == ["libero_goal"]
    state = _state(lab, "multi-unreach")
    assert [s["state"] for s in state["suites"]["libero_spatial"]["shards"]] == ["succeeded", "unreachable"]
    assert all(s["state"] == "new" for s in state["suites"]["libero_goal"]["shards"])
    for host in ("a", "b"):
        assert not (lab / "hosts" / host / "runs" / "multi-unreach" / "libero_goal").exists()

    # Wait until remote libero_spatial shard-1 finishes on b, bring b back, and resume cleanly.
    b_exit = lab / "hosts" / "b" / "runs" / "multi-unreach" / "libero_spatial" / "shard-1.exit"
    for _ in range(100):
        if b_exit.is_file():
            break
        time.sleep(0.05)
    assert b_exit.read_text().strip() == "0"
    monkeypatch.setattr(hosts, "poll", real_poll)
    down_file.write_text("")
    capsys.readouterr()
    assert cli.main(argv) == cli.EXIT_OK
    resumed_total = json.loads(capsys.readouterr().out)
    assert (resumed_total["episodes"], resumed_total["successes"], resumed_total["exit_code"]) == (12, 6, 0)
    assert resumed_total["not_run"] == []
    resumed_state = _state(lab, "multi-unreach")
    assert resumed_state["suites"]["libero_spatial"]["shards"][1]["attempts"] == ["shard-1"]


def test_detach_returns_and_the_same_command_follows_and_merges(lab, capsys):
    assert cli.main(_eval(lab, "--detach")) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "follow and merge them with" in out and "--detach" not in out.splitlines()[-1]
    assert all(shard["state"] == "running" for shard in _state(lab)["shards"])
    assert cli.main(_eval(lab)) == cli.EXIT_OK
    assert json.loads((lab / "out" / "result.json").read_text())["result"]["episodes"] == 6


def test_a_different_command_cannot_follow_an_existing_run(lab, capsys):
    assert cli.main(_eval(lab, "--detach")) == cli.EXIT_OK
    assert cli.main(_eval(lab, "--episodes", "2")) == cli.EXIT_USAGE
    assert "different multi-host run" in capsys.readouterr().err


def test_stop_sends_sigterm_and_the_shard_ends_failed(lab, monkeypatch):
    monkeypatch.setenv("FAKE_EVAL_SECONDS", "60")
    assert cli.main(_eval(lab, "--detach")) == cli.EXIT_OK
    state = _state(lab)
    hosts.stop_shards(state["shards"])
    for _ in range(200):
        statuses = hosts.poll(state["shards"])
        for shard in state["shards"]:
            hosts.apply_status(shard, statuses.get(shard["index"]))
        if all(shard["state"] != "running" for shard in state["shards"]):
            break
        time.sleep(0.05)
    assert [shard.get("exit") for shard in state["shards"]] == [143, 143]


def test_a_reused_pid_is_not_taken_for_the_shard(lab, monkeypatch):
    monkeypatch.setenv("FAKE_EVAL_SECONDS", "60")
    assert cli.main(_eval(lab, "--detach", hosts_value="a")) == cli.EXIT_OK
    shards = _state(lab)["shards"]
    pid_file = next((lab / "hosts" / "a").rglob("shard-0.pid"))
    original = pid_file.read_text()
    other = subprocess.Popen(["sleep", "60"])
    try:
        running = hosts.poll(shards)[0]["alive"]
        pid_file.write_text(f"{other.pid}\n")
        reused = hosts.poll(shards)[0]["alive"]
        hosts.stop_shards(shards)
        untouched = other.poll() is None
    finally:
        pid_file.write_text(original)
        hosts.stop_shards(shards)
        other.kill()
        other.wait()
    assert running and not reused and untouched


def test_an_attempt_name_is_never_reused(lab):
    script = hosts.launch_script("runs/x", "shard-0", ["true"])
    host = hosts.Host("a")
    assert host.run(script).returncode == 0
    second = host.run(script)
    assert second.returncode == 3 and "already started" in second.stderr


def test_hosts_add_probes_and_registers_and_list_shows_each_host(lab, capsys):
    roboscope = hosts.registered_hosts()["a"]["roboscope"]
    command = hosts._command_text(roboscope)
    assert cli.main(["hosts", "add", "c", "c", "--roboscope", command, "--dir", "~/r"]) == 0
    out = capsys.readouterr().out
    assert "c  c  kit " in out and "1 GPU (Fake GPU)" in out and "registered c" in out
    assert hosts.registered_hosts()["c"] == {"destination": "c", "roboscope": roboscope, "dir": "r"}
    hosts.write_registry({**hosts.registered_hosts(), "gone": {"destination": "down2", **{
        key: hosts.registered_hosts()["a"][key] for key in ("roboscope", "dir")}}})
    assert cli.main(["hosts"]) == 0
    listing = capsys.readouterr().out
    assert "gone  down2  unreachable" in listing and listing.count("Fake GPU") == 3
    assert cli.main(["hosts", "remove", "gone"]) == 0
    assert "gone" not in hosts.registered_hosts()


def test_hosts_add_needs_a_terminal_for_a_password(lab, monkeypatch, capsys):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert cli.main(["hosts", "add", "x", "down3"]) == cli.EXIT_USAGE
    assert "no terminal" in capsys.readouterr().err
    assert "x" not in hosts.registered_hosts()


def test_probe_reports_this_machine(lab, capsys, monkeypatch):
    monkeypatch.setattr(cli, "gpu_names", lambda: [])
    assert cli.main(["hosts", "probe", "--dir", "nowhere/yet", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["kit_version"] == cli.kit_version() and report["gpus"] == []
    assert report["dir"] == os.path.join(os.getcwd(), "nowhere", "yet") and report["disk_free_bytes"] > 0


def test_wait_for_shards_uses_short_initial_poll_delay(tmp_path, monkeypatch):
    monkeypatch.setattr(hosts, "POLL_SECONDS", 30.0)
    polls = iter([
        {0: {"alive": True, "exit": None, "done": 0, "total": 10, "ok": True}},
        {0: {"alive": True, "exit": None, "done": 2, "total": 10, "ok": True}},
        {0: {"alive": True, "exit": None, "done": 5, "total": 10, "ok": True}},
        {0: {"alive": True, "exit": None, "done": 8, "total": 10, "ok": True}},
        {0: {"alive": False, "exit": 0, "done": 10, "total": 10, "ok": True}},
    ])
    monkeypatch.setattr(hosts, "poll", lambda shards: next(polls))
    delays: list[float] = []
    suite_state = {
        "suite": "reach",
        "shards": [{"index": 0, "host": "a", "destination": "a", "dir": "runs/x", "attempt": "shard-0",
                    "state": "running"}],
    }
    hosts.wait_for_shards(
        suite_state, tmp_path,
        sleep=delays.append, monotonic=lambda: 100.0, full_state={"suites": [suite_state]},
    )
    assert delays == [5.0, 10.0, 20.0, 30.0]
    assert suite_state["shards"][0]["state"] == "succeeded"
