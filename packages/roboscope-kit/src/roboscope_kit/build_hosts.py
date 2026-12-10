# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Building a runtime on several hosts (``roboscope build BENCHMARK [INSTALL_DIR] --hosts a,b``).

Every host runs its own ``roboscope build`` with the same arguments, detached from the SSH session, so each
host's build script, disk check, host check, self-test and runtime registration are those of a local build.
A host that cannot build (unreachable, another kit version, incompatible host OS, too little disk) is
reported and skipped; the others build.

All state stays on the hosts: ``<host dir>/builds/<benchmark>-<kit version>-<install dir digest>`` keeps each
attempt's PID, output and exit status. Running the same command again follows the builds still running, leaves
the hosts that are built alone, and starts a new attempt on the others.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import signal
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from roboscope_kit import build_ui, cli, hosts, licenses
from roboscope_kit.benchmark_specs import BenchmarkName

BUILDS_DIR = "builds"
REPORT_SECONDS = 60.0
FAILURE_LINES = 10
OUT_TAIL_LINES = 5
TAIL_BYTES = 16384
TAIL_READ_LINES = 40
DONE_STATES = frozenset({"built", "already built"})
_BUILD_EXIT_LINE = re.compile(
    rf"^{re.escape(cli.PROG)} build \S+: the build script exited with \d+\."
)

# Runs the build in a session of its own and stops all of it on SIGTERM. SSH commands get a shorter PATH than
# login shells, so the usual install locations of uv and conda are appended to it.
SUPERVISOR = """
PATH="$PATH:$HOME/.local/bin:$HOME/miniconda3/bin:$HOME/miniforge3/bin:$HOME/anaconda3/bin:/opt/conda/bin"
export PATH
alive() { kill -s 0 -- "-$child" 2> /dev/null; }
stop() {
  trap '' TERM
  kill -s TERM -- "-$child" 2> /dev/null || kill -s TERM "$child" 2> /dev/null
  i=0; while alive && [ $i -lt 600 ]; do sleep 0.1; i=$((i + 1)); done
  kill -s KILL -- "-$child" 2> /dev/null
  exit 143
}
child=
trap stop TERM
setsid "$@" & child=$!
wait "$child"
"""

# Prints the latest attempt of one build directory ($1) as key=value lines.
STATUS_SCRIPT = r"""
cd "$1" 2> /dev/null || exit 0
last=0
for f in attempt-*.pid; do
  [ -e "$f" ] || continue
  n=${f#attempt-}; n=${n%.pid}
  if [ "$n" -gt "$last" ]; then last=$n; fi
done
[ "$last" -gt 0 ] || exit 0
echo "attempt=$last"
name=attempt-$last
pid=$(cat "$name.pid")
running() {
  kill -0 "$pid" 2> /dev/null || return 1
  tr '\0' '\n' < "/proc/$pid/environ" | grep -Fqx "$2=$1/$name"
}
if [ ! -s "$name.exit" ]; then
  if running "$1" "$2"; then echo alive=1; else sleep 1; fi
fi
if [ -s "$name.exit" ]; then echo "exit=$(cat "$name.exit")"; fi
newest=$(ls -t "$name.out" "$name.log" 2> /dev/null | head -n 1)
[ -n "$newest" ] || exit 0
line=$(tail -c 4096 "$newest" | tr '\r' '\n' | tr -cd '\12\40-\176' | grep -v '^ *$' | tail -n 1)
echo "line=$(echo "$line" | cut -c1-120)"
"""


def _log(message: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')} {cli.PROG} build: {message}", file=sys.stderr, flush=True)


def resolve_build_env(
    pairs: Sequence[str], entries: Sequence[dict[str, Any]],
) -> dict[str, list[str]]:
    """Resolve global ``NAME=VALUE`` and host-scoped ``HOST:NAME=VALUE`` ``--env`` entries.

    Host-scoped variables are always placed after global ones so ``HOST:NAME=VALUE`` overrides
    ``NAME=VALUE`` regardless of command-line order. A registered host name takes precedence over
    another host's SSH destination.
    """

    global_env: list[str] = []
    host_env: dict[str, list[str]] = {entry["name"]: [] for entry in entries}
    by_name = {entry["name"]: entry["name"] for entry in entries}
    by_destination = {entry["destination"]: entry["name"] for entry in entries}
    for pair in pairs:
        if hosts.ENV_NAME.match(pair) is not None:
            global_env.append(pair)
            continue
        lhs, eq, rhs = pair.partition("=")
        if eq == "=" and ":" in lhs:
            target, _, var_name = lhs.rpartition(":")
            scoped = f"{var_name}={rhs}"
            if target and hosts.ENV_NAME.match(scoped) is not None:
                host_name = by_name.get(target) or by_destination.get(target)
                if host_name is None:
                    raise cli.UsageError(f"--env host {target!r} is not in --hosts")
                host_env[host_name].append(scoped)
                continue
        raise cli.UsageError(f"--env takes NAME=VALUE or HOST:NAME=VALUE, not {pair!r}")
    return {name: [*global_env, *values] for name, values in host_env.items()}


def make_builds(args: argparse.Namespace) -> list[dict[str, Any]]:
    """One build per host of ``--hosts``, not started yet."""

    benchmark = BenchmarkName(args.benchmark)
    if benchmark not in cli.BUILDABLE_BENCHMARKS and benchmark not in cli.BUILTIN_BENCHMARKS:
        given = str(args.install_dir or "<install-dir>")
        raise cli.UsageError(cli.unsupported_build_message(benchmark, given))
    entries = hosts.resolve_hosts(args.hosts)
    destinations = [entry["destination"] for entry in entries]
    for destination in destinations:
        if destinations.count(destination) > 1:
            raise cli.UsageError(f"--hosts names {destination} more than once")
    per_host_env = resolve_build_env(args.env, entries)
    install_dir = None if args.install_dir is None else str(args.install_dir)
    digest = hashlib.sha256((install_dir or "").encode()).hexdigest()[:8]
    return [
        {
            "host": entry["name"],
            "destination": entry["destination"],
            "roboscope": entry["roboscope"],
            "command": [*entry["roboscope"], "build", benchmark.value],
            "given_dir": install_dir,
            "env": per_host_env[entry["name"]],
            "accept_licenses": bool(getattr(args, "accept_licenses", False)),
            "no_mirror": bool(getattr(args, "no_mirror", False)),
            "jobs": getattr(args, "jobs", None),
            "dir": f"{entry['dir']}/{BUILDS_DIR}/{benchmark.value}-{cli.kit_version()}-{digest}",
            "attempt": 0,
            "state": "new",
        }
        for entry in entries
    ]


def read_status(build: dict[str, Any]) -> dict[str, Any]:
    """The latest attempt on the build's host: its number, exit status, liveness and last output line."""

    script = hosts._command_text(("sh", "-c", STATUS_SCRIPT, "status", build["dir"], hosts.ATTEMPT_VARIABLE))
    lines = hosts.Host(build["destination"]).check(script).splitlines()
    values = dict(line.split("=", 1) for line in lines if "=" in line)
    return {
        "attempt": int(values.get("attempt", 0)),
        "alive": values.get("alive") == "1",
        "exit": int(values["exit"]) if values.get("exit", "").isdigit() else None,
        "line": values.get("line", ""),
    }


def dry_run(build: dict[str, Any]) -> dict[str, Any]:
    """``roboscope build --dry-run`` on the host: its kit version, install directory and disk check."""

    host = hosts.Host(build["destination"])
    environment = ["env", *build["env"]] if build["env"] else []
    given = [build["given_dir"]] if build["given_dir"] else []
    accept = [cli.ACCEPT_OPTION] if build.get("accept_licenses") else []
    command = [*environment, *build["command"], *given, *accept, "--dry-run", "--json"]
    result = host.run("exec " + hosts._command_text(command), hosts.CHECK_TIMEOUT_S)
    report = hosts._last_json(result.stdout)
    if result.returncode == 127:
        raise hosts.HostError(
            f"{hosts._command_text(build['roboscope'])} was not found; "
            f"`{cli.PROG} hosts add {build['host']} {build['destination']}` installs roboscope-kit there"
        )
    if result.returncode != 0 or not isinstance(report, dict):
        if isinstance(report, dict) and report.get("error"):
            raise hosts.HostError(str(report["error"]))
        raise hosts.HostError(hosts.describe_failure(build["destination"], result))
    if report.get("kit_version") != cli.kit_version():
        raise hosts.HostError(
            f"roboscope-kit {report.get('kit_version')}, this machine has {cli.kit_version()}"
        )
    return report


def prepare(build: dict[str, Any]) -> dict[str, Any]:
    """Find out whether the host is building, is built, can build or cannot."""

    try:
        status = read_status(build)
        build["attempt"] = status["attempt"]
        if status["alive"]:
            build["state"] = "building"
            return build
        report = dry_run(build)
        build["install_dir"] = report["install_dir"]
        build["licenses_accepted"] = bool(report.get("licenses_accepted", True))
        if status["exit"] == 0 and report["built"]:
            build["state"] = "already built"
    except hosts.HostError as exc:
        build["state"], build["error"] = "skipped", str(exc)
    return build


def _host_license_error(
    args: argparse.Namespace, benchmark: BenchmarkName, terms: Sequence[licenses.License],
) -> str:
    """Explain non-interactive license acceptance with ``--hosts`` preserved."""

    base_argv = list(getattr(args, "argv", None) or [
        "build", benchmark.value,
        *([str(args.install_dir)] if args.install_dir is not None else []),
        "--hosts", args.hosts,
    ])
    if cli.ACCEPT_OPTION not in base_argv:
        base_argv.append(cli.ACCEPT_OPTION)
    command = hosts._command_text([cli.PROG, *base_argv])
    env_flags = " ".join(f"--env {item.accept_env}=YES" for item in terms if item.accept_env)
    alternatives = [
        *([f"pass {env_flags}"] if env_flags else []),
        "re-run in an interactive terminal to confirm",
    ]
    tail = "\nor " + ", or ".join(alternatives) + "."
    return (
        f"building {benchmark.value} requires accepting third-party license terms, and stdin is not an "
        f"interactive terminal so it cannot prompt for confirmation. Nothing was downloaded.\n"
        f"Read these license terms:\n{licenses.describe(terms)}\n"
        f"To accept them, run:\n  {command}{tail}"
        " Acceptance is saved on each built host for future builds and evaluations."
    )


def _confirm_host_licenses(args: argparse.Namespace, builds: Sequence[dict[str, Any]]) -> None:
    """Ask once on this terminal if any unbuilt host still needs license acceptance, then forward it."""

    benchmark = BenchmarkName(args.benchmark)
    if benchmark not in cli.BENCHMARK_LICENSES:
        return
    need = [
        build for build in builds
        if build["state"] == "new" and not build.get("licenses_accepted", False)
    ]
    if not need:
        return
    if args.accept_licenses:
        for build in builds:
            build["accept_licenses"] = True
        return
    pending = cli.BENCHMARK_LICENSES[benchmark]
    if sys.stdin is None or not sys.stdin.isatty():
        raise cli.UsageError(_host_license_error(args, benchmark, pending))
    cli.prompt_licenses(
        benchmark,
        pending,
        Path(need[0]["install_dir"]),
        explicit_dir=args.install_dir is not None,
    )
    for build in builds:
        build["accept_licenses"] = True


def start(build: dict[str, Any]) -> dict[str, Any]:
    name = f"attempt-{build['attempt'] + 1}"
    options = [cli.ACCEPT_OPTION] if build.get("accept_licenses") else []
    if build.get("no_mirror"):
        options.append("--no-mirror")
    if build.get("jobs") is not None:
        options.extend(["--jobs", str(build["jobs"])])
    command = [
        "env", *build["env"],
        # ``dry_run`` resolved the absolute install_dir, so the build does not depend on working directory.
        "sh", "-c", SUPERVISOR, "roboscope-build", *build["command"], build["install_dir"], *options,
    ]
    try:
        hosts.Host(build["destination"]).check(hosts.launch_script(build["dir"], name, command))
    except hosts.HostError as exc:
        build["state"], build["error"] = "skipped", str(exc)
        return build
    build["attempt"] += 1
    build["state"] = "building"
    build["started_at"] = time.time()
    _log(f"{build['host']}: building; output in {log_path(build, 'out')} and .log on the host")
    return build


def log_path(build: dict[str, Any], suffix: str) -> str:
    return f"{build['dir']}/attempt-{build['attempt']}.{suffix}"


def poll(build: dict[str, Any]) -> None:
    """Update a running build; an unreachable host keeps its state, since the build goes on without SSH."""

    try:
        status = read_status(build)
    except hosts.HostError:
        build["line"] = "unreachable"
        return
    build["line"] = status["line"]
    if status["alive"]:
        return
    if status["exit"] is None:
        build["state"] = "lost"
        build["error"] = "its process ended without an exit status"
    elif status["exit"] == 0:
        build["state"] = "built"
    else:
        build["state"] = "failed"
        build["exit"] = status["exit"]
        build["error"] = f"exit {status['exit']}"
    if build["state"] in {"failed", "lost"}:
        build["tail"] = read_tail(build)


def _trim_build_footer(lines: Sequence[str]) -> list[str]:
    """Strip the trailing ``cli.command_build`` exit line and relocation hint."""

    trimmed = list(lines)
    if (
        len(trimmed) >= 4
        and trimmed[-4].strip() == cli.RELOCATE_HINT_HEADER
        and trimmed[-3].startswith("  mv ")
        and trimmed[-2].startswith("  ln -s ")
        and trimmed[-1].startswith(f"  {cli.PROG} build ")
    ):
        trimmed = trimmed[:-4]
    if trimmed and _BUILD_EXIT_LINE.match(trimmed[-1]):
        trimmed = trimmed[:-1]
    return trimmed


def read_tail(build: dict[str, Any]) -> list[str]:
    """The last lines the attempt wrote to its output and to its error output."""

    parts = []
    for tag, suffix in (("O", "out"), ("L", "log")):
        path = hosts._q(log_path(build, suffix))
        parts.append(
            f"if [ -s {path} ]; then "
            f"tail -c {TAIL_BYTES} {path} | tr '\\r' '\\n' | tr -cd '\\12\\40-\\176' | "
            f"grep -v '^ *$' | tail -n {TAIL_READ_LINES} | sed 's/^/{tag}:/'; fi"
        )
    script = "; ".join(parts)
    try:
        raw = hosts.Host(build["destination"]).run(script).stdout.splitlines()
    except hosts.HostError:
        return []
    out_lines = [line[2:202] for line in raw if line.startswith("O:")]
    raw_log = [line[2:202] for line in raw if line.startswith("L:")]
    log_lines = _trim_build_footer(raw_log)
    if not log_lines and not out_lines:
        log_lines = raw_log
    return [*out_lines[-OUT_TAIL_LINES:], *log_lines[-FAILURE_LINES:]]


def in_parallel(function: Callable[[dict[str, Any]], Any], builds: Sequence[dict[str, Any]]) -> None:
    with ThreadPoolExecutor(max_workers=min(16, len(builds)) or 1) as pool:
        list(pool.map(function, builds))


def running(builds: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [build for build in builds if build["state"] == "building"]


def describe(build: dict[str, Any]) -> str:
    if build["state"] == "new":
        return f"{build['host']}: can build in {build['install_dir']}"
    if build["state"] != "building":
        return f"{build['host']}: {build['state']}" + (f" ({build['error']})" if build.get("error") else "")
    minutes = f" for {(time.time() - build['started_at']) / 60:.0f} min" if "started_at" in build else ""
    return f"{build['host']}: building{minutes}" + (f"; {build['line']}" if build.get("line") else "")


def wait(
    builds: Sequence[dict[str, Any]],
    sleep: Callable[[float], None] = time.sleep,
    *,
    benchmark: str | None = None,
    verbose: bool = False,
    as_json: bool = False,
) -> None:
    use_rich = (
        sleep is time.sleep
        and benchmark is not None
        and build_ui.is_rich_tty(verbose=verbose, plain=as_json)
    )
    if use_rich:
        dashboard = build_ui.MultiHostBuildDashboard(benchmark or "benchmark", builds, rich=True)
        delay = min(3.0, hosts.POLL_SECONDS)
        try:
            dashboard.draw()
            while running(builds):
                deadline = time.monotonic() + delay
                while time.monotonic() < deadline and running(builds):
                    dashboard.draw()
                    time.sleep(min(0.15, max(0.0, deadline - time.monotonic())))
                delay = min(10.0, hosts.POLL_SECONDS)
                polled = running(builds)
                if polled:
                    in_parallel(poll, polled)
                dashboard.draw()
        finally:
            dashboard.draw()
            dashboard.close()
        return

    last_report = time.monotonic()
    delay = min(5.0, hosts.POLL_SECONDS)  # a build script that refuses to start does so within seconds
    while running(builds):
        sleep(delay)
        delay = hosts.POLL_SECONDS
        polled = running(builds)
        in_parallel(poll, polled)
        for build in polled:
            if build["state"] != "building":
                _log(describe(build))
        if running(builds) and time.monotonic() - last_report >= REPORT_SECONDS:
            for build in running(builds):
                _log(describe(build))
            last_report = time.monotonic()


def stop(builds: Sequence[dict[str, Any]]) -> None:
    """Send SIGTERM to every running build and wait until its host reports that it ended."""

    def one(build: dict[str, Any]) -> None:
        with suppress(hosts.HostError):
            name = f"attempt-{build['attempt']}"
            hosts.Host(build["destination"]).run(hosts.stop_script(build["dir"], name))

    in_parallel(one, running(builds))
    deadline = time.monotonic() + hosts.STOP_GRACE_SECONDS
    while running(builds) and time.monotonic() < deadline:
        time.sleep(min(2.0, hosts.POLL_SECONDS))
        in_parallel(poll, running(builds))
    for build in builds:
        if build["state"] == "building":
            _log(f"{build['host']}: still running; it did not stop within {hosts.STOP_GRACE_SECONDS:.0f} s")


def finish(args: argparse.Namespace, builds: Sequence[dict[str, Any]], exit_code: int, started: float) -> int:
    failed = [build for build in builds if build["state"] not in DONE_STATES]
    if args.json:
        print(json.dumps({
            "command": "build", "benchmark": args.benchmark, "exit_code": exit_code,
            "wall_s": round(time.time() - started, 1),
            "hosts": [
                {
                    "host": build["host"], "state": build["state"],
                    **({"install_dir": build["install_dir"]} if build.get("install_dir") else {}),
                    **({"error": build["error"]} if build.get("error") else {}),
                    **({"tail": build["tail"]} if build.get("tail") else {}),
                    **({"log": log_path(build, "log")} if build["attempt"] else {}),
                }
                for build in builds
            ],
        }, sort_keys=True))
    else:
        for build in builds:
            print(f"{cli.PROG} build {args.benchmark} on {describe(build)}")
            if build["state"] in {"failed", "lost"}:
                for line in build["tail"]:
                    print(f"  | {line}")
                print(f"  output on {build['host']}: {log_path(build, 'out')}, {log_path(build, 'log')}")
    if failed and exit_code == cli.EXIT_FAILED and not args.dry_run:
        print(f"{cli.PROG} build: run the same command again to build only on "
              + ", ".join(build["host"] for build in failed), file=sys.stderr)
    return exit_code


def run(args: argparse.Namespace) -> int:
    """``roboscope build ... --hosts``."""

    started = time.time()
    builds = make_builds(args)
    in_parallel(prepare, builds)
    for build in builds:
        if build["state"] == "building":
            _log(f"{build['host']}: already building; following it")
        elif build["state"] != "new":
            _log(describe(build))
    skipped = [build for build in builds if build["state"] == "skipped"]
    if args.dry_run:
        return finish(args, builds, cli.EXIT_FAILED if skipped else cli.EXIT_OK, started)
    if len(skipped) == len(builds):
        raise cli.UsageError(
            "no host can build:\n  " + "\n  ".join(f"{build['host']}: {build['error']}" for build in builds)
        )
    _confirm_host_licenses(args, builds)
    with hosts._signals():
        try:
            in_parallel(start, [build for build in builds if build["state"] == "new"])
            if args.detach:
                command = hosts._command_text([cli.PROG, *(item for item in args.argv if item != "--detach")])
                _log(f"the builds run on; follow them with:\n  {command}")
                started_all = all(build["state"] != "skipped" for build in builds)
                return finish(args, builds, cli.EXIT_OK if started_all else cli.EXIT_FAILED, started)
            wait(
                builds,
                benchmark=args.benchmark,
                verbose=bool(getattr(args, "verbose", False)),
                as_json=bool(getattr(args, "json", False)),
            )
        except hosts._Detach:
            return 128 + getattr(signal, "SIGHUP", 1)
        except hosts._Stop as interrupt:
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            _log("stopping the builds")
            stop(builds)
            return 128 + interrupt.signum
    done = all(build["state"] in DONE_STATES for build in builds)
    return finish(args, builds, cli.EXIT_OK if done else cli.EXIT_FAILED, started)
