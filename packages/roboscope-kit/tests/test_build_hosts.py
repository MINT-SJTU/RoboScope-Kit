# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""``roboscope build --hosts`` and the installation ``roboscope hosts add`` makes, against stand-in hosts.

The stand-in for SSH runs each script with ``sh`` in a home directory of its own per destination. A stand-in
``roboscope`` answers ``build --dry-run`` and ``hosts probe`` with the real command and builds for a moment.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import roboscope_kit
from roboscope_kit import build_hosts, cli, hosts
from roboscope_kit.benchmark_specs import BenchmarkName

FAKE_SSH = """
import os, subprocess, sys
destination, command = sys.argv[1], " ".join(sys.argv[2:])
if destination.startswith("down"):
    print(f"ssh: connect to host {destination} port 22: Connection refused", file=sys.stderr)
    sys.exit(255)
home = os.path.join(os.environ["FAKE_SSH_ROOT"], destination)
os.makedirs(home, exist_ok=True)
os.chdir(home)
sys.exit(subprocess.run(["sh", "-c", command], env={**os.environ, "HOME": home}).returncode)
"""

# On a host, $HOME/free_gb sets the free space, $HOME/version the kit version, $HOME/glibc the reported
# CS_GNU_LIBC_VERSION, $HOME/seconds the build's duration, and $HOME/fail makes the build fail.
FAKE_ROBOSCOPE = """
import json, os, subprocess, sys, time
from types import SimpleNamespace
sys.path.insert(0, {kit_root!r})
from roboscope_kit import cli

home = os.environ["HOME"]
def setting(name, default):
    try:
        return open(os.path.join(home, name)).read().strip()
    except FileNotFoundError:
        return default

cli.gpu_names = lambda: ["Fake GPU"]
version = setting("version", cli.kit_version())
cli.kit_version = lambda: version
free = float(setting("free_gb", "1000"))
usage = SimpleNamespace(free=free * 1e9)
cli.shutil = SimpleNamespace(which=lambda name: None, disk_usage=lambda path: usage)
if os.path.exists(os.path.join(home, "glibc")):
    glibc_value = setting("glibc", "glibc 2.39")
    real_confstr = os.confstr
    cli.os.confstr = lambda name: glibc_value if name == "CS_GNU_LIBC_VERSION" else real_confstr(name)
argv = sys.argv[1:]
if "--dry-run" in argv or argv[:2] == ["hosts", "probe"]:
    sys.exit(cli.main(argv))
assert argv[0] == "build", argv
benchmark = argv[1]
positional = [item for item in argv[2:] if not item.startswith("-")]
install_dir = positional[0]
with open(os.path.join(home, "build_argv.json"), "w") as handle:
    json.dump(argv, handle)
print("build " + benchmark + " proxy=" + os.environ.get("FAKE_PROXY", ""), flush=True)
worker = subprocess.Popen(["sleep", setting("seconds", "0.3")])
with open(os.path.join(home, "worker.pid"), "w") as handle:
    handle.write(str(worker.pid))
worker.wait()
if os.path.exists(os.path.join(home, "fail")):
    print(setting("fail", "") or "download failed: 503", file=sys.stderr)
    sys.exit(1)
os.makedirs(install_dir, exist_ok=True)
open(os.path.join(install_dir, "benchmark-manifest.json"), "w").write("{{}}")
print("built", flush=True)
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
    roboscope.write_text(FAKE_ROBOSCOPE.format(kit_root=kit_root))
    monkeypatch.setattr(hosts, "SSH_COMMAND", (sys.executable, str(ssh)))
    monkeypatch.setattr(hosts, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(hosts, "STOP_GRACE_SECONDS", 20.0)
    monkeypatch.setattr(build_hosts, "REPORT_SECONDS", 0.0)
    entry = {"roboscope": [sys.executable, str(roboscope)], "dir": "runs"}
    hosts.write_registry({name: {"destination": name, **entry} for name in ("a", "b")})
    for name in ("a", "b"):
        (tmp_path / "hosts" / name).mkdir(parents=True)
    return tmp_path


def _build(
    *extra: str, benchmark: str = "libero", hosts_value: str = "a,b", install_dir: str = "sim",
) -> list[str]:
    return ["build", benchmark, install_dir, "--hosts", hosts_value, *extra]


def _attempts(lab: Path, host: str) -> list[str]:
    return sorted(path.name for path in (lab / "hosts" / host / "runs").rglob("attempt-*.pid"))


def _states(capsys) -> dict[str, str]:
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    return {item["host"]: item["state"] for item in report["hosts"]}


def _running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rpartition(")")[2].split()[0] != "Z"


def test_build_runs_on_every_host_and_a_second_run_leaves_built_hosts_alone(lab, capsys):
    assert cli.main(_build("--env", "FAKE_PROXY=http://p:1")) == cli.EXIT_OK
    captured = capsys.readouterr()
    assert "on a: built" in captured.out and "on b: built" in captured.out
    assert "a: building" in captured.err
    for name in ("a", "b"):
        assert (lab / "hosts" / name / "sim" / "benchmark-manifest.json").is_file()
        output = next((lab / "hosts" / name / "runs").rglob("attempt-1.out")).read_text()
        assert "proxy=http://p:1" in output
    assert cli.main(_build("--json")) == cli.EXIT_OK
    assert _states(capsys) == {"a": "already built", "b": "already built"}
    assert _attempts(lab, "a") == ["attempt-1.pid"]


def test_builtin_toy_builds_on_hosts(lab, capsys):
    assert cli.main(_build("--json", benchmark="toy", install_dir="toy-sim")) == cli.EXIT_OK
    assert _states(capsys) == {"a": "built", "b": "built"}


def test_build_accept_licenses_is_prompted_once_or_forwarded_to_hosts(lab, monkeypatch, capsys):
    # Without a terminal or --accept-licenses, refuses with a host-aware command rather than local paths.
    stdin = io.StringIO("")
    stdin.isatty = lambda: False
    monkeypatch.setattr(cli.sys, "stdin", stdin)
    assert cli.main(_build(benchmark="rlbench", install_dir="rl")) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "roboscope build rlbench rl --hosts a,b --accept-licenses" in err
    assert "runs/rl" not in err and "accepted-licenses.json" not in err
    assert _attempts(lab, "a") == []

    # For env-acceptable licenses (robodojo), guides toward --hosts --accept-licenses or --env <VAR>=YES.
    for name in ("a", "b"):
        (lab / "hosts" / name / "glibc").write_text("glibc 2.39")
    assert cli.main(["build", "robodojo", "--hosts", "a,b"]) == cli.EXIT_USAGE
    rd_err = capsys.readouterr().err
    assert "roboscope build robodojo --hosts a,b --accept-licenses" in rd_err
    assert "--env OMNI_KIT_ACCEPT_EULA=YES" in rd_err
    assert "set OMNI_KIT_ACCEPT_EULA=YES" not in rd_err
    assert "runtimes/robodojo" not in rd_err and "accepted-licenses.json" not in rd_err

    # Passing --env OMNI_KIT_ACCEPT_EULA=YES satisfies host preflight non-interactively.
    env_argv = ["build", "robodojo", "--hosts", "a,b", "--env", "OMNI_KIT_ACCEPT_EULA=YES", "--json"]
    assert cli.main(env_argv) == cli.EXIT_OK
    assert _states(capsys) == {"a": "built", "b": "built"}

    # Interactive acceptance prompts once and forwards --accept-licenses to detached remote builds.
    prompt = io.StringIO("y\n")
    prompt.isatty = lambda: True
    monkeypatch.setattr(cli.sys, "stdin", prompt)
    assert cli.main(_build("--json", benchmark="rlbench", install_dir="rl")) == cli.EXIT_OK
    assert "CoppeliaSim" in capsys.readouterr().err
    for name in ("a", "b"):
        assert cli.ACCEPT_OPTION in json.loads((lab / "hosts" / name / "build_argv.json").read_text())

    # Passing --accept-licenses works non-interactively too.
    monkeypatch.setattr(cli.sys, "stdin", stdin)
    assert cli.main(
        _build(cli.ACCEPT_OPTION, "--json", benchmark="rlbench", install_dir="rl2")
    ) == cli.EXIT_OK
    assert _states(capsys) == {"a": "built", "b": "built"}


def test_robodojo_old_glibc_host_is_skipped_and_compatible_host_builds(lab, capsys):
    (lab / "hosts" / "a" / "glibc").write_text("glibc 2.39")
    (lab / "hosts" / "b" / "glibc").write_text("glibc 2.31")
    assert cli.main(_build(cli.ACCEPT_OPTION, "--dry-run", benchmark="robodojo", install_dir="rd")) == (
        cli.EXIT_FAILED
    )
    out = capsys.readouterr().out
    assert "on a: can build in" in out
    assert "on b: skipped" in out and "glibc 2.35" in out
    assert cli.main(_build(cli.ACCEPT_OPTION, benchmark="robodojo", install_dir="rd")) == cli.EXIT_FAILED
    out = capsys.readouterr().out
    assert "on a: built" in out and "on b: skipped" in out
    assert _attempts(lab, "b") == []


def test_a_failed_host_is_built_again_by_the_same_command(lab, capsys):
    fail = lab / "hosts" / "b" / "fail"
    fail.touch()
    assert cli.main(_build()) == cli.EXIT_FAILED
    captured = capsys.readouterr()
    assert "on a: built" in captured.out and "on b: failed (exit 1)" in captured.out
    assert "  | download failed: 503" in captured.out
    assert "run the same command again to build only on b" in captured.err
    fail.unlink()
    assert cli.main(_build("--json")) == cli.EXIT_OK
    assert _states(capsys) == {"a": "already built", "b": "built"}
    assert _attempts(lab, "a") == ["attempt-1.pid"]
    assert _attempts(lab, "b") == ["attempt-1.pid", "attempt-2.pid"]


def test_a_built_runtime_that_was_deleted_is_built_again(lab):
    assert cli.main(_build(hosts_value="a")) == cli.EXIT_OK
    (lab / "hosts" / "a" / "sim" / "benchmark-manifest.json").unlink()
    assert cli.main(_build(hosts_value="a")) == cli.EXIT_OK
    assert _attempts(lab, "a") == ["attempt-1.pid", "attempt-2.pid"]


@pytest.mark.parametrize(("setting", "value", "message"), [
    ("free_gb", "2", "needs about 10 GB"), ("version", "0.0.1", "roboscope-kit 0.0.1, this machine has"),
])
def test_a_host_that_cannot_build_is_skipped_and_the_others_build(lab, capsys, setting, value, message):
    (lab / "hosts" / "b" / setting).write_text(value)
    assert cli.main(_build(hosts_value="a,b,down1")) == cli.EXIT_FAILED
    out = capsys.readouterr().out
    assert "on a: built" in out and "on b: skipped" in out and message in out
    assert "on down1: skipped" in out
    assert _attempts(lab, "b") == []


def test_nothing_starts_when_no_host_can_build(lab, capsys):
    assert cli.main(_build(hosts_value="down1,down2")) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "no host can build" in err and "down1" in err and "down2" in err


def test_dry_run_checks_every_host_and_starts_nothing(lab, capsys):
    (lab / "hosts" / "b" / "free_gb").write_text("2")
    assert cli.main(_build("--dry-run")) == cli.EXIT_FAILED
    out = capsys.readouterr().out
    assert f"on a: can build in {lab / 'hosts' / 'a' / 'sim'}" in out and "on b: skipped" in out
    assert _attempts(lab, "a") == []


def test_a_detached_build_is_followed_even_if_the_disk_is_now_too_full(lab, capsys):
    (lab / "hosts" / "a" / "seconds").write_text("1.5")
    assert cli.main(_build("--detach", hosts_value="a")) == cli.EXIT_OK
    assert "follow them with" in capsys.readouterr().err
    (lab / "hosts" / "a" / "free_gb").write_text("1")
    assert cli.main(_build(hosts_value="a")) == cli.EXIT_OK
    captured = capsys.readouterr()
    assert "already building; following it" in captured.err and "on a: built" in captured.out
    assert _attempts(lab, "a") == ["attempt-1.pid"]


def test_stop_ends_the_build_and_its_child_processes(lab):
    (lab / "hosts" / "a" / "seconds").write_text("120")
    args = cli.build_parser().parse_args(_build(hosts_value="a"))
    builds = build_hosts.make_builds(args)
    build_hosts.start(build_hosts.prepare(builds[0]))
    pid_file = lab / "hosts" / "a" / "worker.pid"
    deadline = time.monotonic() + 20
    while not (pid_file.is_file() and pid_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    worker = int(pid_file.read_text())
    assert _running(worker)
    build_hosts.stop(builds)
    assert builds[0]["state"] == "failed" and builds[0]["exit"] == 143
    assert not _running(worker)


def test_a_reused_pid_is_not_taken_for_the_build(lab):
    (lab / "hosts" / "a" / "seconds").write_text("60")
    builds = build_hosts.make_builds(cli.build_parser().parse_args(_build(hosts_value="a")))
    build_hosts.start(build_hosts.prepare(builds[0]))
    pid_file = next((lab / "hosts" / "a" / "runs").rglob("attempt-1.pid"))
    original = pid_file.read_text()
    other = subprocess.Popen(["sleep", "60"])
    try:
        assert build_hosts.read_status(builds[0])["alive"]
        pid_file.write_text(f"{other.pid}\n")
        build_hosts.poll(builds[0])
        state = builds[0]["state"]
    finally:
        pid_file.write_text(original)
        builds[0]["state"] = "building"
        build_hosts.stop(builds)
        other.kill()
        other.wait()
    assert state == "lost"


@pytest.mark.parametrize(("argv", "message"), [
    (["build", "libero", "x", "--hosts", "a,a"], "names a more than once"),
    (["build", "libero", "x", "--hosts", "a", "--env", "1=2"], "NAME=VALUE"),
    (["build", "libero", "x", "--hosts", "a", "--env", "a:1=2"], "NAME=VALUE"),
    (["build", "libero", "x", "--hosts", "a", "--env", "ghost:A=1"], "is not in --hosts"),
    (["build", "libero", "x", "--env", "A=1"], "--env needs --hosts"),
    (["build", "libero", "x", "--detach"], "--detach needs --hosts"),
])
def test_usage_errors(lab, capsys, argv, message):
    assert cli.main(argv) == cli.EXIT_USAGE
    assert message in capsys.readouterr().err


def test_build_env_scopes_variables_per_host_and_parses_ssh_urls(lab):
    # Host-scoped --env overrides global --env regardless of argument order.
    assert cli.main(_build(
        "--env", "b:FAKE_PROXY=",
        "--env", "FAKE_PROXY=http://global:1",
    )) == cli.EXIT_OK
    out_a = next((lab / "hosts" / "a" / "runs").rglob("attempt-1.out")).read_text()
    out_b = next((lab / "hosts" / "b" / "runs").rglob("attempt-1.out")).read_text()
    assert "proxy=http://global:1" in out_a
    assert "proxy=\n" in out_b

    # Destination matching, ssh:// URLs, and host name taking precedence over another host's destination.
    resolved = build_hosts.resolve_build_env(
        ["a:GLOBAL=", "GLOBAL=1", "ssh://u@h:22:HTTP_PROXY=http://p:8080"],
        [
            {"name": "alias_a", "destination": "a"},
            {"name": "ssh://u@h:22", "destination": "ssh://u@h:22"},
        ],
    )
    assert resolved == {
        "alias_a": ["GLOBAL=1", "GLOBAL="],
        "ssh://u@h:22": ["GLOBAL=1", "HTTP_PROXY=http://p:8080"],
    }

    swapped = [{"name": "a", "destination": "b"}, {"name": "b", "destination": "a"}]
    assert build_hosts.resolve_build_env(["a:FOO=1"], swapped) == {"a": ["FOO=1"], "b": []}
    assert build_hosts.resolve_build_env(["a:FOO=1"], list(reversed(swapped))) == {"b": [], "a": ["FOO=1"]}


def test_failed_build_tail_trims_relocation_hint_and_shows_real_errors(lab, capsys):
    install_dir = lab / "hosts" / "b" / "sim"
    error_lines = [f"real build error line {i}" for i in range(1, 9)]
    exit_line = (
        f"{cli.PROG} build libero: the build script exited with 1. Run the same command again to continue: "
        f"{install_dir} keeps the finished steps and downloads."
    )
    footer = f"{exit_line}\n{cli.relocate_hint(BenchmarkName.LIBERO, install_dir)}"
    (lab / "hosts" / "b" / "fail").write_text("\n".join([*error_lines, footer]))
    assert cli.main(_build("--json", hosts_value="b")) == cli.EXIT_FAILED
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    tail = report["hosts"][0]["tail"]
    assert any(line.startswith("build libero proxy=") for line in tail)
    for line in error_lines:
        assert line in tail
    assert all(
        "To continue on a larger disk" not in line and "the build script exited" not in line
        for line in tail
    )

    # Exit-line-only footer (when install_dir was not created yet) is trimmed too.
    assert build_hosts._trim_build_footer(["fatal: boom", exit_line]) == ["fatal: boom"]
    assert build_hosts._trim_build_footer(footer.splitlines()) == []

    # Footer-only stderr: suppressed when stdout has content, preserved as fallback when stdout is empty.
    build = {
        "host": "b", "destination": "b", "dir": "runs/tail-check", "attempt": 1,
    }
    log_dir = lab / "hosts" / "b" / "runs" / "tail-check"
    log_dir.mkdir(parents=True)
    (log_dir / "attempt-1.log").write_text(footer + "\n")
    (log_dir / "attempt-1.out").write_text("stdout error detail\n")
    assert build_hosts.read_tail(build) == ["stdout error detail"]
    (log_dir / "attempt-1.out").write_text("")
    assert build_hosts.read_tail(build) == [line[:200] for line in footer.splitlines()]


def test_unsupported_build_benchmark_is_refused(lab, monkeypatch, capsys):
    reduced = {k: v for k, v in cli.BUILDABLE_BENCHMARKS.items() if k is not BenchmarkName.METAWORLD}
    monkeypatch.setattr(cli, "BUILDABLE_BENCHMARKS", reduced)
    assert cli.main(["build", "metaworld", "x", "--hosts", "a"]) == cli.EXIT_USAGE
    assert "does not build metaworld yet" in capsys.readouterr().err


def _scripted_install(monkeypatch, outcome):
    calls = []

    def install(destination, wheel, index_url, env=()):
        calls.append((destination, wheel, index_url, tuple(env)))
        return outcome

    monkeypatch.setattr(hosts, "install_kit", install)
    return calls


def test_hosts_add_installs_the_kit_when_the_host_has_none(lab, capsys, monkeypatch):
    fake = hosts.registered_hosts()["a"]["roboscope"]
    calls = _scripted_install(monkeypatch, fake)
    monkeypatch.setattr(hosts, "DEFAULT_ROBOSCOPE", "no-such-roboscope")
    assert cli.main(["hosts", "add", "c", "c", "--index-url", "https://mirror/simple"]) == cli.EXIT_OK
    assert calls == [("c", None, "https://mirror/simple", ())]
    assert hosts.registered_hosts()["c"]["roboscope"] == fake
    assert f"kit {cli.kit_version()}" in capsys.readouterr().out


def test_hosts_add_keeps_a_host_installation_of_the_same_version(lab, monkeypatch):
    calls = _scripted_install(monkeypatch, ["unused"])
    fake = hosts.registered_hosts()["a"]["roboscope"]
    monkeypatch.setattr(hosts, "DEFAULT_ROBOSCOPE", hosts._command_text(fake))
    assert cli.main(["hosts", "add", "a2", "a"]) == cli.EXIT_OK
    assert calls == []


def test_hosts_add_installs_next_to_another_version(lab, monkeypatch):
    (lab / "hosts" / "a" / "version").write_text("0.0.1")
    fake = hosts.registered_hosts()["a"]["roboscope"]
    calls = _scripted_install(monkeypatch, fake)
    monkeypatch.setattr(hosts, "DEFAULT_ROBOSCOPE", hosts._command_text(fake))
    assert cli.main(["hosts", "add", "a2", "a"]) == cli.EXIT_USAGE  # the scripted installation is 0.0.1 too
    assert len(calls) == 1 and "a2" not in hosts.registered_hosts()
    assert cli.main(["hosts", "add", "a2", "a", "--no-install"]) == cli.EXIT_OK
    assert len(calls) == 1


def test_hosts_add_never_installs_for_a_given_roboscope(lab, monkeypatch, capsys):
    calls = _scripted_install(monkeypatch, ["unused"])
    assert cli.main(["hosts", "add", "c", "c", "--roboscope", "no-such-roboscope"]) == cli.EXIT_USAGE
    assert "was not found" in capsys.readouterr().err and calls == []
    assert cli.main(["hosts", "add", "c", "c", "--roboscope", "x", "--wheel", "w.whl"]) == cli.EXIT_USAGE
    assert "do not go with" in capsys.readouterr().err
    assert cli.main(["hosts", "add", "c", "c", "--roboscope", "x", "--env", "A=1"]) == cli.EXIT_USAGE
    assert "do not go with" in capsys.readouterr().err
    assert cli.main(["hosts", "add", "c", "c", "--no-install", "--env", "A=1"]) == cli.EXIT_USAGE
    assert "do not go with" in capsys.readouterr().err
    assert cli.main(["hosts", "add", "c", "c", "--env", "1=2"]) == cli.EXIT_USAGE
    assert "NAME=VALUE" in capsys.readouterr().err


def test_hosts_add_forwards_env_to_install_kit(lab, monkeypatch):
    fake = hosts.registered_hosts()["a"]["roboscope"]
    recorded = []

    def install(destination, wheel, index_url, env=()):
        recorded.append((destination, wheel, index_url, tuple(env)))
        return fake

    monkeypatch.setattr(hosts, "install_kit", install)
    monkeypatch.setattr(hosts, "DEFAULT_ROBOSCOPE", "no-such-roboscope")
    assert cli.main([
        "hosts", "add", "c", "c", "--env", "https_proxy=", "--env", "PIP_TIMEOUT=30",
    ]) == cli.EXIT_OK
    assert recorded == [("c", None, None, ("https_proxy=", "PIP_TIMEOUT=30"))]


@pytest.fixture
def bin_dir(lab, monkeypatch):
    """A ``PATH`` with a stand-in Python whose ``-m venv`` and ``-m pip`` record what they are asked."""

    directory = lab / "bin"
    directory.mkdir()
    for tool in ("sh", "cat", "mkdir", "dirname", "rm", "env"):
        (directory / tool).symlink_to(subprocess.check_output(["which", tool], text=True).strip())
    (directory / "python3").write_text(textwrap.dedent("""\
        #!/bin/sh
        echo "$0 $*" >> "$HOME/calls"
        printf 'HTTP_PROXY=%s\n' "${HTTP_PROXY-<unset>}" >> "$HOME/env_calls"
        case "$1 $2" in
          "-m venv") mkdir -p "$3/bin"; cat "$0" > "$3/bin/python"; cat "$0" > "$3/bin/roboscope"
                     /bin/chmod +x "$3/bin/python" "$3/bin/roboscope";;
          "-m pip") [ "$3" = --version ] && exit 0
                    [ ! -e "$HOME/no-index" ] || { echo "No matching distribution found" >&2; exit 1; };;
        esac
        """))
    (directory / "python3").chmod(0o755)
    monkeypatch.setenv("PATH", str(directory))
    return directory


def test_install_script_makes_one_environment_per_version_and_reuses_it(lab, bin_dir):
    command = hosts.install_kit("a", None, "https://mirror/simple")
    home = lab / "hosts" / "a"
    root = home / ".local/share/roboscope-kit" / cli.kit_version()
    assert command == [str(root / "bin" / "roboscope")]
    calls = (home / "calls").read_text()
    assert f"-m venv {root}" in calls
    assert f"--index-url https://mirror/simple roboscope-kit=={cli.kit_version()}" in calls
    assert hosts.install_kit("a", None, None) == command
    assert (home / "calls").read_text().count("-m venv") == 1


def test_install_failure_shows_the_output_and_is_retried(lab, bin_dir):
    (lab / "hosts" / "a" / "no-index").touch()
    with pytest.raises(cli.UsageError, match="No matching distribution found"):
        hosts.install_kit("a", None, None)
    (lab / "hosts" / "a" / "no-index").unlink()
    assert hosts.install_kit("a", None, None)[0].endswith("/bin/roboscope")
    assert (lab / "hosts" / "a" / "calls").read_text().count("-m venv") == 1  # its environment is used again


def test_wheel_is_copied_and_replaces_the_installed_kit(lab, bin_dir, tmp_path):
    wheel = tmp_path / f"roboscope_kit-{cli.kit_version()}-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    hosts.install_kit("a", None, None)
    hosts.install_kit("a", wheel, None)
    home = lab / "hosts" / "a"
    remote = home / hosts.INSTALL_ROOT / wheel.name
    assert remote.read_bytes() == b"wheel"
    assert f"--force-reinstall --no-deps {remote}" in (home / "calls").read_text()
    other = tmp_path / "roboscope_kit-0.0.1-py3-none-any.whl"
    other.write_bytes(b"wheel")
    with pytest.raises(cli.UsageError, match="--wheel must name"):
        hosts.install_kit("a", other, None)


def test_a_host_without_python_uv_or_conda_is_refused(lab, bin_dir):
    (bin_dir / "python3").unlink()
    with pytest.raises(cli.UsageError, match="no Python 3.11 or newer with venv, uv, conda or micromamba"):
        hosts.install_kit("a", None, None)


def test_install_kit_applies_env_prints_wheel_progress_and_wraps_host_error(
    lab, bin_dir, tmp_path, monkeypatch, capsys,
):
    monkeypatch.setenv("HTTP_PROXY", "http://dead-proxy:17891")
    wheel = tmp_path / f"roboscope_kit-{cli.kit_version()}-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    real_send = hosts.send_file
    err_before_copy = []

    def spy_send(host, source, target):
        err_before_copy.append(capsys.readouterr().err)
        return real_send(host, source, target)

    monkeypatch.setattr(hosts, "send_file", spy_send)
    hosts.install_kit("a", wheel, None, env=("HTTP_PROXY=",))
    assert err_before_copy and f"copying {wheel.name} to a" in err_before_copy[0]
    assert f"setting up roboscope-kit {cli.kit_version()} on a" in capsys.readouterr().err
    env_lines = (lab / "hosts" / "a" / "env_calls").read_text().splitlines()
    assert env_lines and all(line == "HTTP_PROXY=" for line in env_lines)

    def timeout_run(self, script, timeout=60):
        raise hosts.HostError("a: no answer within 3600 s")

    monkeypatch.setattr(hosts.Host, "run", timeout_run)
    with pytest.raises(cli.UsageError) as exc_info:
        hosts.install_kit("a", None, None)
    assert str(exc_info.value) == (
        f"a: installing roboscope-kit {cli.kit_version()} failed: no answer within 3600 s"
    )
