# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Registered SSH hosts (``roboscope hosts``), remote builds (``roboscope build --hosts``) and
multi-host evaluation (``roboscope eval ... --hosts``).

``roboscope hosts add NAME DESTINATION`` sets up key login to an SSH destination, installs this machine's kit
version there unless the host already has it, checks it and records the host in
``~/.roboscope/hosts.json`` (or ``$ROBOSCOPE_HOME/hosts.json``).

``roboscope eval ... --hosts a,b,c`` runs shard *i* of ``len(hosts)`` on host *i* with the same ``roboscope
eval`` arguments, detached from the SSH session. This process checks every host first with ``roboscope eval
--dry-run``, starts the shards, polls them, and once every shard has succeeded copies the records the merge
reads onto the first host, runs ``roboscope merge`` there and copies the merged ``result.json`` into the
local output directory. The benchmark runtime and the shard merge run unchanged on the hosts.

The local output directory keeps ``hosts.json``: the plan and each shard's host, remote directory and
attempts. Running the same command with the same ``--output-dir`` again follows the shards that are still
running, checks or retries shards that failed, were lost or became unreachable, and merges once all have
succeeded.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

try:
    import fcntl
except ImportError:  # Windows has no fcntl; SSH host execution runs on POSIX.
    fcntl = None  # type: ignore[assignment]

from roboscope_kit import cli, eval_ui

STATE_NAME = "hosts.json"
STATE_SCHEMA_VERSION = 1
REGISTRY_SCHEMA_VERSION = 1
DEFAULT_ROBOSCOPE = "roboscope"
DEFAULT_RUNS_DIR = "roboscope-runs"
SSH_COMMAND: tuple[str, ...] = (
    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6",
)
POLL_SECONDS = 30.0
REPORT_SECONDS = 300.0
STOP_GRACE_SECONDS = 120.0
UNREACHABLE_GRACE_SECONDS = 600.0
CHECK_TIMEOUT_S = 600.0
COMMAND_TIMEOUT_S = 120.0
TRANSFER_TIMEOUT_S = 4 * 3600.0
INSTALL_TIMEOUT_S = 3600.0
# Installations `hosts add` makes, under the host's home; one directory per kit version.
INSTALL_ROOT = ".local/share/roboscope-kit"
RETRYABLE_STATES = frozenset({"failed", "lost", "unreachable"})
HOST_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
# What `roboscope merge` reads from a shard directory; evaluation-config.json exists for MetaWorld only.
MERGE_INPUTS = ("manifest.json", "result.json", "evaluation-config.json", "queue/completed")

# eval options every host receives unchanged, as (flag, attribute).
FORWARDED_VALUES: tuple[tuple[str, str], ...] = (
    ("--policy", "policy"),
    ("--checkpoint", "checkpoint"),
    ("--runtime", "runtime"),
    ("--tasks", "tasks"),
    ("--episodes", "episodes"),
    ("--eval-mode", "eval_mode"),
    ("--concurrency", "concurrency"),
    ("--replicas", "replicas"),
    ("--autotune-strategy", "autotune_strategy"),
    ("--run-cache", "run_cache"),
    ("--videos", "videos"),
    ("--max-videos", "max_videos"),
    ("--repeats", "repeats"),
)
FORWARDED_FLAGS: tuple[tuple[str, str], ...] = (
    ("--cuda-mps", "cuda_mps"),
    ("--profile", "profile"),
    ("--trace", "trace"),
)
# eval options this command sets per host or keeps for itself (autotune resolves concurrency/replicas).
CONTROLLER_OPTIONS = frozenset({
    "benchmark", "suites", "output_dir", "json", "hosts", "detach", "dry_run",
    "shard_index", "shard_count", "shard_episodes", "quick_test", "resume", "autotune",
})

# Names the attempt in its processes' environment: a PID reused after the host restarted is not the attempt.
ATTEMPT_VARIABLE = "ROBOSCOPE_ATTEMPT"

# Runs on a host with the Python its `roboscope` uses; reports each attempt of that host as JSON.
STATUS_SCRIPT = r"""
import json, os, sys, time
root, names, variable = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]

def read_int(path):
    try:
        with open(path) as handle:
            return int(handle.read().strip())
    except (OSError, ValueError):
        return None

def alive(base):
    pid = read_int(base + ".pid")
    if pid is None:
        return False
    try:
        with open("/proc/%d/environ" % pid, "rb") as handle:
            return os.fsencode(variable + "=" + base) in handle.read().split(b"\0")
    except OSError:
        return False

report = {}
for name in names:
    state = {
        "exit": None,
        "alive": False,
        "done": None,
        "total": None,
        "episodes": None,
        "total_episodes": None,
        "successes": None,
        "failures": None,
        "total_steps": None,
        "success_rate": None,
    }
    base = os.path.join(root, name)
    state["exit"] = read_int(base + ".exit")
    if state["exit"] is None:
        state["alive"] = alive(base)
        if not state["alive"]:
            # The process has ended; its exit status is written right after.
            time.sleep(1)
            state["exit"] = read_int(base + ".exit")
    try:
        with open(os.path.join(base, "manifest.json")) as handle:
            manifest = json.load(handle)
            state["total"] = len(manifest["items"])
            if isinstance(manifest.get("total_records"), int):
                state["total_episodes"] = manifest["total_records"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        state["done"] = sum(
            1 for entry in os.listdir(os.path.join(base, "queue", "completed"))
            if entry.startswith("item-") and entry.endswith(".json")
        )
    except OSError:
        pass
    try:
        with open(os.path.join(base, "progress.json")) as handle:
            progress = json.load(handle)
        if isinstance(progress, dict):
            for key in ("episodes", "total_episodes", "successes", "failures", "total_steps", "success_rate"):
                if progress.get(key) is not None:
                    state[key] = progress[key]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    report[name] = state
print(json.dumps(report))
"""


# Runs on a host: installs $2 (a requirement, or wheel:<path under $HOME>) into $HOME/$1 from the index $3
# (empty: the host's own configuration) and prints the path of its `roboscope`. Uses the first of a Python
# 3.11+ with venv, uv, and conda or micromamba that the host has.
INSTALL_SCRIPT = r"""
set -u
env="$HOME/$1"; requirement=$2; index=$3
fail() { echo "$*" >&2; exit 4; }
PATH="$PATH:$HOME/.local/bin:$HOME/miniconda3/bin:$HOME/miniforge3/bin:$HOME/anaconda3/bin:/opt/conda/bin"
export PATH
wheel=
if [ "$requirement" != "${requirement#wheel:}" ]; then wheel=1; requirement="$HOME/${requirement#wheel:}"; fi
installed=
if [ -x "$env/bin/roboscope" ] && [ -e "$env/.installed" ]; then installed=1; fi
if [ -n "$installed" ] && [ -z "$wheel" ]; then echo "$env/bin/roboscope"; exit 0; fi
pip_install() {
  if [ -n "$index" ]; then set -- --index-url "$index" "$@"; fi
  "$env/bin/python" -m pip install --disable-pip-version-check --no-input "$@" >&2 ||
    fail "pip install failed"
}
if [ -n "$installed" ]; then
  # Replace the kit only, so runs that use this installation keep their other packages.
  pip_install --force-reinstall --no-deps "$requirement"
  pip_install "$requirement"
  echo "$env/bin/roboscope"; exit 0
fi
make_env() {
  rm -rf -- "$env"; mkdir -p -- "$(dirname -- "$env")" || fail "cannot write to $(dirname -- "$env")"
  for name in python3.15 python3.14 python3.13 python3.12 python3.11 python3 python; do
    if found=$(command -v "$name") &&
        "$found" -c 'import ensurepip, sys, venv; sys.exit(sys.version_info < (3, 11))' > /dev/null 2>&1; then
      "$found" -m venv "$env" >&2 || fail "$found -m venv failed"
      return
    fi
  done
  conda=$(command -v conda || command -v micromamba || true)
  if command -v uv > /dev/null 2>&1; then
    uv venv --no-project --seed --python 3.11 "$env" >&2 || fail "uv venv failed"
  elif [ -n "$conda" ]; then
    "$conda" create --yes --quiet -c conda-forge --prefix "$env" python=3.11 pip >&2 ||
      fail "conda create failed"
  else
    fail "no Python 3.11 or newer with venv, uv, conda or micromamba to install roboscope-kit with"
  fi
}
# An environment left by an installation that failed later, for example for its package index, is used again.
"$env/bin/python" -m pip --version > /dev/null 2>&1 || make_env
pip_install "$requirement"
: > "$env/.installed"
echo "$env/bin/roboscope"
"""


class HostError(Exception):
    """A host could not be reached or refused a command."""


@dataclass(frozen=True)
class Host:
    """Runs POSIX shell scripts on one SSH destination, without a password prompt."""

    destination: str

    def argv(self, script: str) -> list[str]:
        return [*SSH_COMMAND, self.destination, "sh -c " + shlex.quote(script)]

    def run(self, script: str, timeout: float = COMMAND_TIMEOUT_S) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                self.argv(script), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HostError(f"{self.destination}: no answer within {timeout:.0f} s") from exc

    def check(self, script: str, timeout: float = COMMAND_TIMEOUT_S) -> str:
        """Run ``script`` and return its output; raise ``HostError`` unless it exits 0."""

        result = self.run(script, timeout)
        if result.returncode != 0:
            raise HostError(describe_failure(self.destination, result))
        return result.stdout


def describe_failure(destination: str, result: subprocess.CompletedProcess[str]) -> str:
    detail = (result.stderr or result.stdout).strip().splitlines()
    last = detail[-1] if detail else "no output"
    if result.returncode == 255:
        return (
            f"{destination}: ssh failed ({last}). Hosts need SSH without a password prompt; "
            f"`{cli.PROG} hosts add` sets that up"
        )
    return f"{destination}: exited {result.returncode}: {last}"


def _q(value: object) -> str:
    return shlex.quote(str(value))


def _command_text(command: Sequence[str]) -> str:
    return " ".join(_q(part) for part in command)


def _last_json(text: str) -> Any:
    for line in reversed(text.strip().splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


# ---------------------------------------------------------------------------------------------------------
# Registry


def hosts_registry_path() -> Path:
    return cli.registry_path().with_name("hosts.json")


def registered_hosts() -> dict[str, dict[str, Any]]:
    path = hosts_registry_path()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        raise cli.UsageError(f"cannot read the host registry {path}: {exc}") from exc
    hosts = value.get("hosts") if isinstance(value, dict) else None
    if not isinstance(hosts, dict):
        raise cli.UsageError(f"the host registry {path} has no hosts object")
    return hosts


def write_registry(hosts: dict[str, dict[str, Any]]) -> Path:
    path = hosts_registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{os.getpid()}")
    staging.write_text(
        json.dumps(
            {"schema_version": REGISTRY_SCHEMA_VERSION, "hosts": dict(sorted(hosts.items()))}, indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    os.replace(staging, path)
    return path


def host_entry(name: str, destination: str, roboscope: str, runs_dir: str) -> dict[str, Any]:
    if not destination or destination.startswith("-") or any(char.isspace() for char in destination):
        raise cli.UsageError(f"{destination!r} is not an SSH destination")
    command = shlex.split(roboscope)
    if not command:
        raise cli.UsageError("--roboscope is empty")
    if runs_dir in {"", "~"}:
        raise cli.UsageError("--dir must name a directory, not the remote home itself")
    return {
        "name": name,
        "destination": destination,
        "roboscope": command,
        "dir": runs_dir[2:] if runs_dir.startswith("~/") else runs_dir,
    }


def registered_entry(name: str, value: dict[str, Any]) -> dict[str, Any]:
    return host_entry(name, value["destination"], _command_text(value["roboscope"]), value["dir"])


def resolve_hosts(value: str) -> list[dict[str, Any]]:
    """``--hosts``: registered names, else SSH destinations with the default settings."""

    items = [item.strip() for item in value.split(",")]
    if not items or any(not item for item in items):
        raise cli.UsageError(
            "--hosts takes host names or SSH destinations separated by commas, such as gpu1,gpu2"
        )
    registry = registered_hosts()
    resolved = []
    for item in items:
        if item in registry:
            entry = registry[item]
            resolved.append(registered_entry(item, entry))
        else:
            resolved.append(host_entry(item, item, DEFAULT_ROBOSCOPE, DEFAULT_RUNS_DIR))
    return resolved


def copy_id_argv(destination: str) -> list[str]:
    """``ssh-copy-id`` for ``destination``; it takes the port as ``-p``, not inside an ``ssh://`` URI."""

    match = re.fullmatch(r"ssh://(?P<target>[^/:]+(?:@[^/:]+)?)(?::(?P<port>\d+))?/?", destination)
    if match is None:
        return ["ssh-copy-id", destination]
    return ["ssh-copy-id", *(["-p", match["port"]] if match["port"] else []), match["target"]]


def ensure_key_login(destination: str, interactive: bool) -> bool:
    """Log in without a password, installing this machine's public key first if needed.

    Returns whether a key was installed.
    """

    result = Host(destination).run("true", timeout=60)
    if result.returncode == 0:
        return False
    if result.returncode != 255:
        raise cli.UsageError(describe_failure(destination, result))
    if not interactive:
        raise cli.UsageError(
            f"{destination}: SSH needs a password and there is no terminal to type it in; run "
            f"`{cli.PROG} hosts add` from a terminal or install a key with ssh-copy-id"
        )
    if shutil.which("ssh-copy-id") is None:
        raise cli.UsageError("ssh-copy-id was not found; install OpenSSH's client tools")
    keys = Path.home() / ".ssh"
    if not any((keys / f"{name}.pub").is_file() for name in ("id_ed25519", "id_ecdsa", "id_rsa")):
        keys.mkdir(mode=0o700, exist_ok=True)
        print(f"{cli.PROG} hosts: creating the SSH key {keys / 'id_ed25519'}", file=sys.stderr)
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(keys / "id_ed25519")], check=True,
        )
    print(f"{cli.PROG} hosts: installing this machine's SSH key on {destination}; type its password once",
          file=sys.stderr)
    if subprocess.run(copy_id_argv(destination), check=False).returncode != 0:
        raise cli.UsageError(f"{destination}: ssh-copy-id failed")
    again = Host(destination).run("true", timeout=60)
    if again.returncode != 0:
        raise cli.UsageError(describe_failure(destination, again))
    return True


def probe_report(runs_dir: str) -> dict[str, Any]:
    """This machine as a host: kit, Python, GPUs, CPU quota, built runtimes and free space for runs."""

    from roboscope_kit.runtime.benchmark.resources import cpu_quota

    target = cli._absolute(runs_dir)
    existing = target
    while not existing.exists():
        existing = existing.parent
    try:
        runtimes = cli.registered_runtimes()
    except cli.UsageError:
        runtimes = {}
    return {
        "hostname": socket.gethostname(),
        "kit_version": cli.kit_version(),
        "python": str(cli._absolute(sys.executable)),
        "gpus": cli.gpu_names(),
        "cpus": cpu_quota(),
        "runtimes": runtimes,
        "dir": str(target),
        "disk_free_bytes": shutil.disk_usage(existing).free,
    }


def probe(entry: dict[str, Any]) -> dict[str, Any]:
    """``roboscope hosts probe`` on the host ``entry`` names."""

    command = [*entry["roboscope"], "hosts", "probe", "--dir", entry["dir"], "--json"]
    result = Host(entry["destination"]).run("exec " + _command_text(command), timeout=COMMAND_TIMEOUT_S)
    report = _last_json(result.stdout)
    if result.returncode == 127:
        raise HostError(
            f"{entry['destination']}: {_command_text(entry['roboscope'])} was not found; install "
            "roboscope-kit there, or register the host with --roboscope <path to its roboscope>"
        )
    if result.returncode != 0 or not isinstance(report, dict):
        raise HostError(describe_failure(entry["destination"], result))
    return report


def validate_env(pairs: Sequence[str]) -> list[str]:
    for pair in pairs:
        if ENV_NAME.match(pair) is None:
            raise cli.UsageError(f"--env takes NAME=VALUE, not {pair!r}")
    return list(pairs)


def send_file(host: Host, source: Path, target: str) -> None:
    script = f"mkdir -p {_q(str(PurePosixPath(target).parent))} && cat > {_q(target)}"
    with open(source, "rb") as handle:
        try:
            result = subprocess.run(
                host.argv(script), stdin=handle, capture_output=True, timeout=INSTALL_TIMEOUT_S, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise cli.UsageError(f"{host.destination}: copying {source.name} did not finish") from exc
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        raise cli.UsageError(f"{host.destination}: copying {source.name} failed: {detail}")


def install_kit(
    destination: str, wheel: Path | None, index_url: str | None, env: Sequence[str] = (),
) -> list[str]:
    """Install this machine's kit version on the host, apart from its other Pythons; return its command."""

    env_pairs = validate_env(env)
    version = cli.kit_version()
    if version == "unknown":
        raise cli.UsageError(
            "this roboscope_kit is not an installed package, so the host cannot get the same version; "
            "install roboscope-kit here first"
        )
    host = Host(destination)
    requirement = f"roboscope-kit=={version}"
    if wheel is not None:
        if not wheel.is_file() or not wheel.name.startswith(f"roboscope_kit-{version}-"):
            raise cli.UsageError(
                f"--wheel must name a wheel file of this machine's roboscope-kit {version}: {wheel}"
            )
        remote = f"{INSTALL_ROOT}/{wheel.name}"
        print(f"{cli.PROG} hosts: copying {wheel.name} to {destination}", file=sys.stderr, flush=True)
        send_file(host, wheel, remote)
        requirement = f"wheel:{remote}"
    print(
        f"{cli.PROG} hosts: setting up roboscope-kit {version} on {destination}",
        file=sys.stderr, flush=True,
    )
    prefix = ("env", *env_pairs) if env_pairs else ()
    script = _command_text((
        *prefix, "sh", "-c", INSTALL_SCRIPT, "install",
        f"{INSTALL_ROOT}/{version}", requirement, index_url or "",
    ))
    try:
        result = host.run(script, INSTALL_TIMEOUT_S)
    except HostError as exc:
        detail = str(exc).removeprefix(f"{destination}: ")
        raise cli.UsageError(f"{destination}: installing roboscope-kit {version} failed: {detail}") from exc
    if result.returncode != 0:
        lines = [line for line in result.stderr.strip().splitlines() if line.strip()]
        detail = "\n  ".join(lines[-6:]) or "no output"
        raise cli.UsageError(
            f"{destination}: installing roboscope-kit {version} failed:\n  {detail}\n"
            "Pass a reachable --index-url, a --wheel file, or --env NAME=VALUE "
            "(for example --env https_proxy=), or install it there and give --roboscope"
        )
    return [result.stdout.strip().splitlines()[-1]]


def add_host(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """The entry ``hosts add`` registers and what its ``roboscope hosts probe`` reports."""

    entry = host_entry(args.name, args.destination, args.roboscope or DEFAULT_ROBOSCOPE, args.dir)
    env = validate_env(getattr(args, "env", ()))
    installs = args.roboscope is None and not args.no_install
    if not installs and (args.wheel is not None or args.index_url is not None or env):
        raise cli.UsageError("--wheel, --index-url and --env do not go with --roboscope or --no-install")
    ensure_key_login(entry["destination"], interactive=sys.stdin.isatty())
    if installs:
        report = None
        if args.wheel is None:
            with suppress(HostError):
                report = probe(entry)
        if report is not None and report.get("kit_version") == cli.kit_version():
            return entry, report
        entry["roboscope"] = install_kit(entry["destination"], args.wheel, args.index_url, env=env)
    try:
        report = probe(entry)
    except HostError as exc:
        raise cli.UsageError(str(exc)) from exc
    if installs and report.get("kit_version") != cli.kit_version():
        raise cli.UsageError(
            f"{entry['destination']}: installed roboscope-kit {report.get('kit_version')} instead of "
            f"{cli.kit_version()}"
        )
    return entry, report


def describe_probe(name: str, entry: dict[str, Any], report: dict[str, Any] | HostError) -> str:
    if isinstance(report, HostError):
        return f"{name}  {entry['destination']}  unreachable: {report}"
    local = cli.kit_version()
    kit = report.get("kit_version")
    kit_text = f"kit {kit}" + ("" if kit == local else f" (this machine has {local})")
    gpus = report.get("gpus") or []
    gpu_text = f"{len(gpus)} GPU" + ("" if len(gpus) == 1 else "s") + (f" ({gpus[0]})" if gpus else "")
    runtimes = ", ".join(sorted(report.get("runtimes") or {})) or "none"
    free = report.get("disk_free_bytes")
    free_text = f"{free / 10**9:.0f} GB free in {report.get('dir')}" if isinstance(free, int) else ""
    return (
        f"{name}  {entry['destination']}  {kit_text}, {gpu_text}, {report.get('cpus', 0):g} CPUs, "
        f"runtimes: {runtimes}; {free_text}"
    )


def command_hosts(args: argparse.Namespace) -> int:
    action = args.hosts_action or "list"
    if action == "probe":
        report = probe_report(args.dir or DEFAULT_RUNS_DIR)
        print(json.dumps(report, sort_keys=True, indent=None if args.json else 2))
        return cli.EXIT_OK
    if action == "remove":
        hosts = registered_hosts()
        if args.name not in hosts:
            raise cli.UsageError(f"no host named {args.name!r} is registered")
        del hosts[args.name]
        write_registry(hosts)
        print(f"{cli.PROG} hosts: removed {args.name}")
        return cli.EXIT_OK
    if action == "add":
        if HOST_NAME.fullmatch(args.name) is None:
            raise cli.UsageError(f"{args.name!r} is not a host name: use letters, digits, '.', '-' and '_'")
        entry, report = add_host(args)
        hosts = registered_hosts()
        hosts[args.name] = {key: entry[key] for key in ("destination", "roboscope", "dir")}
        registry = write_registry(hosts)
        if args.json:
            print(json.dumps({"name": args.name, **hosts[args.name], "probe": report}, sort_keys=True))
        else:
            print(describe_probe(args.name, entry, report))
            print(f"{cli.PROG} hosts: registered {args.name} in {registry}")
        return cli.EXIT_OK
    hosts = registered_hosts()
    entries = {name: registered_entry(name, value) for name, value in hosts.items()}

    def one(entry: dict[str, Any]) -> dict[str, Any] | HostError:
        try:
            return probe(entry)
        except HostError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=min(16, len(entries)) or 1) as pool:
        reports = dict(zip(entries, pool.map(one, entries.values()), strict=True))
    if args.json:
        print(json.dumps({
            name: {**hosts[name], "probe": None if isinstance(report, HostError) else report,
                   **({"error": str(report)} if isinstance(report, HostError) else {})}
            for name, report in reports.items()
        }, sort_keys=True))
    elif not entries:
        print(f"no hosts registered; add one with `{cli.PROG} hosts add NAME DESTINATION`")
    else:
        for name, report in reports.items():
            print(describe_probe(name, entries[name], report))
    return cli.EXIT_OK


# ---------------------------------------------------------------------------------------------------------
# Plan


def forwarded_options(args: argparse.Namespace) -> list[str]:
    """The eval options every host receives, as given here: paths name files on the hosts."""

    argv: list[str] = []
    for flag, attribute in FORWARDED_VALUES:
        value = getattr(args, attribute)
        if value is not None:
            argv += [flag, str(value)]
    for flag, attribute in FORWARDED_FLAGS:
        if getattr(args, attribute):
            argv.append(flag)
    return argv


def _dry_run_command(
    entry: dict[str, Any], command: Sequence[str], label: str | None = None,
) -> dict[str, Any]:
    host = Host(entry["destination"])
    result = host.run("exec " + _command_text(command), CHECK_TIMEOUT_S)
    report = _last_json(result.stdout)
    target = label or entry["name"]
    if result.returncode == 127:
        raise HostError(
            f"{target}: {_command_text(entry['roboscope'])} was not found; install roboscope-kit "
            "there, or register the host with --roboscope <path to its roboscope>"
        )
    if result.returncode != 0 or not isinstance(report, dict):
        if isinstance(report, dict) and report.get("error"):
            raise HostError(f"{target}: {report['error']}")
        raise HostError(describe_failure(target, result))
    return report


def resolve_suites(args: argparse.Namespace, entries: Sequence[dict[str, Any]]) -> list[str]:
    """Resolve explicit or default suites without requiring the benchmark runtime on this machine."""

    benchmark = cli.BenchmarkName(args.benchmark)
    if args.suites:
        cli.validate_suites(benchmark, args.suites)
        return list(args.suites)
    if benchmark in cli.SUITE_REQUIRED:
        listed = ", ".join(cli.shipped_suites(benchmark))
        raise cli.UsageError(f"{benchmark.value} has no default suite; give one or more of {listed}")
    if benchmark in cli.DEFAULT_SUITES:
        suites = list(cli.DEFAULT_SUITES[benchmark])
    else:
        first = entries[0]
        command = [
            *first["roboscope"], "eval", args.benchmark, *forwarded_options(args), "--dry-run", "--json",
        ]
        try:
            report = _dry_run_command(first, command)
        except HostError as exc:
            raise cli.UsageError("cannot start on every host:\n  " + str(exc)) from exc
        if "suites" in report and isinstance(report["suites"], list):
            suites = [str(item) for item in report["suites"]]
        elif "suite" in report:
            suites = [str(report["suite"])]
        else:
            suites = list(cli.shipped_suites(benchmark))
    print(f"{cli.PROG} eval {benchmark.value}: no suite given, running {' '.join(suites)}", file=sys.stderr)
    return suites


def validate_host_eval_args(args: argparse.Namespace) -> None:
    for flag, attribute in (
        ("--shard-index", "shard_index"),
        ("--shard-count", "shard_count"),
        ("--shard-episodes", "shard_episodes"),
    ):
        if getattr(args, attribute) is not None:
            raise cli.UsageError(f"--hosts assigns one shard to each host; drop {flag}")
    if args.quick_test:
        raise cli.UsageError("a quick test cannot be sharded; run it without --hosts")


def make_plan(
    args: argparse.Namespace, entries: Sequence[dict[str, Any]], suites: Sequence[str], output_dir: Path,
) -> dict[str, Any]:
    reduced = args.tasks is not None or args.episodes is not None
    plan: dict[str, Any] = {
        "benchmark": args.benchmark,
        "options": forwarded_options(args),
        "hosts": list(entries),
        "run_name": output_dir.name,
        **({"reduced": True} if reduced else {}),
    }
    if len(suites) == 1:
        plan["suite"] = suites[0]
    else:
        plan["suites"] = list(suites)
    return plan


def plan_suites(plan: dict[str, Any]) -> list[str]:
    if "suite" in plan:
        return [plan["suite"]]
    return list(plan["suites"])


def suite_plan(plan: dict[str, Any], suite: str) -> dict[str, Any]:
    if "suite" in plan:
        return plan
    return {
        "benchmark": plan["benchmark"],
        "suite": suite,
        "options": plan["options"],
        "hosts": plan["hosts"],
        "run_name": f"{plan['run_name']}/{suite}",
        **({"reduced": True} if plan.get("reduced") else {}),
    }


def attempt_name(index: int, attempt: int) -> str:
    return f"shard-{index}" if attempt == 0 else f"shard-{index}-retry{attempt}"


def eval_command(plan: dict[str, Any], index: int, output_dir: str, *extra: str) -> list[str]:
    return [
        *plan["hosts"][index]["roboscope"], "eval", plan["benchmark"], plan["suite"], *plan["options"],
        "--shard-index", str(index), "--shard-count", str(len(plan["hosts"])),
        "--output-dir", output_dir, *extra,
    ]


# ---------------------------------------------------------------------------------------------------------
# Preflight


def dry_run(plan: dict[str, Any], index: int, name: str, remote_dir: str) -> dict[str, Any]:
    """``roboscope eval --dry-run`` on shard ``index``'s host: its versions, files and output directory."""

    entry = plan["hosts"][index]
    command = eval_command(plan, index, f"{remote_dir}/{name}", "--dry-run", "--json")
    return _dry_run_command(entry, command)


def check_reports(names: Sequence[str], reports: Sequence[dict[str, Any]]) -> list[str]:
    """Problems that keep these hosts from running one evaluation together."""

    problems = []
    local = cli.kit_version()
    for name, report in zip(names, reports, strict=True):
        if report.get("kit_version") != local:
            problems.append(f"{name}: roboscope-kit {report.get('kit_version')}, this machine has {local}")
        if report.get("requires_gpu", True) and not report.get("gpus"):
            problems.append(f"{name}: no NVIDIA GPU found")
        checkpoint = report.get("checkpoint") or {}
        if not checkpoint.get("exists"):
            problems.append(f"{name}: checkpoint not found: {checkpoint.get('path')}")
        if report.get("output_dir_in_use"):
            problems.append(f"{name}: {report.get('output_dir')} already holds run artifacts")
    manifests = [report.get("manifest_sha256") for report in reports]
    checkpoints = [(report.get("checkpoint") or {}).get("digest") for report in reports]
    for label, values in (("benchmark manifests", manifests), ("checkpoint files", checkpoints)):
        if len(set(values)) > 1:
            pairs = zip(names, values, strict=True)
            listing = ", ".join(f"{name} {str(value)[:12]}" for name, value in pairs)
            problems.append(f"the hosts have different {label}: {listing}")
    return problems


def preflight(plan: dict[str, Any], targets: Sequence[tuple[int, str, str]]) -> dict[int, dict[str, Any]]:
    """Dry-run every ``(index, attempt name, remote dir)`` in parallel and refuse inconsistent hosts."""

    def one(target: tuple[int, str, str]) -> dict[str, Any] | HostError:
        try:
            return dry_run(plan, *target)
        except HostError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=min(16, len(targets)) or 1) as pool:
        outcomes = list(pool.map(one, targets))
    errors = [str(item) for item in outcomes if isinstance(item, HostError)]
    if errors:
        raise cli.UsageError("cannot start on every host:\n  " + "\n  ".join(errors))
    reports = {target[0]: item for target, item in zip(targets, outcomes, strict=True)}
    names = [plan["hosts"][index]["name"] for index, _, _ in targets]
    problems = check_reports(names, [reports[index] for index, _, _ in targets])
    if problems:
        raise cli.UsageError("the hosts cannot run this evaluation together:\n  " + "\n  ".join(problems))
    return reports


def preflight_all(
    requests: Sequence[tuple[str, dict[str, Any], Sequence[tuple[int, str, str]]]],
) -> dict[str, dict[int, dict[str, Any]]]:
    """Dry-run every target across all suites in parallel and refuse before any shard starts."""

    flat: list[tuple[str, dict[str, Any], tuple[int, str, str]]] = [
        (suite, s_plan, target)
        for suite, s_plan, targets in requests
        for target in targets
    ]
    if not flat:
        return {}

    def one(item: tuple[str, dict[str, Any], tuple[int, str, str]]) -> dict[str, Any] | HostError:
        suite, s_plan, target = item
        try:
            return dry_run(s_plan, *target)
        except HostError as exc:
            return HostError(f"{suite}: {exc}" if len(requests) > 1 else str(exc))

    with ThreadPoolExecutor(max_workers=min(16, len(flat)) or 1) as pool:
        outcomes = list(pool.map(one, flat))
    errors = [str(item) for item in outcomes if isinstance(item, HostError)]
    if errors:
        raise cli.UsageError("cannot start on every host:\n  " + "\n  ".join(errors))
    grouped: dict[str, dict[int, dict[str, Any]]] = {suite: {} for suite, _, _ in requests}
    for (suite, _, (index, _, _)), outcome in zip(flat, outcomes, strict=True):
        grouped[suite][index] = outcome  # type: ignore[assignment]
    problems: list[str] = []
    for suite, s_plan, targets in requests:
        names = [s_plan["hosts"][index]["name"] for index, _, _ in targets]
        suite_reports = [grouped[suite][index] for index, _, _ in targets]
        prefix = f"{suite}: " if len(requests) > 1 else ""
        problems.extend(prefix + item for item in check_reports(names, suite_reports))
    if problems:
        raise cli.UsageError("the hosts cannot run this evaluation together:\n  " + "\n  ".join(problems))
    return grouped


# ---------------------------------------------------------------------------------------------------------
# Remote shards


def launch_script(remote_dir: str, name: str, command: Sequence[str]) -> str:
    """Start ``command`` in a new session using ``remote_dir`` for logs and markers; print its PID.

    Does not change the working directory, so relative paths in ``command`` resolve in the same
    directory as ``dry_run``. ``<name>.out`` and ``<name>.log`` under ``remote_dir`` take its output,
    ``<name>.pid`` its PID and ``<name>.exit`` its exit status once it ends; an attempt name is never
    reused.
    """

    base = f"{remote_dir}/{name}"
    marker = _q(f"{ATTEMPT_VARIABLE}={base}")
    runner = '"$@" > "$0.out" 2> "$0.log" < /dev/null & echo $! > "$0.pid"; wait $!; echo $? > "$0.exit"'
    pid_file = _q(f"{base}.pid")
    return (
        f"mkdir -p {_q(remote_dir)} || exit 3\n"
        f"if [ -e {pid_file} ]; then echo 'attempt {name} was already started' >&2; exit 3; fi\n"
        f"env {marker} setsid sh -c {_q(runner)} {_q(base)} {_command_text(command)} "
        "< /dev/null > /dev/null 2>&1 &\n"
        f"i=0; while [ ! -s {pid_file} ] && [ $i -lt 100 ]; do sleep 0.1; i=$((i + 1)); done\n"
        f"cat {pid_file}"
    )


def start_shard(plan: dict[str, Any], shard: dict[str, Any]) -> None:
    name = shard["attempts"][-1]
    command = eval_command(plan, shard["index"], f"{shard['remote_dir']}/{name}", "--json")
    Host(shard["destination"]).check(launch_script(shard["remote_dir"], name, command))
    shard["state"] = "running"


def status_script(python: str, remote_dir: str, names: Sequence[str]) -> str:
    return _command_text(
        (python, "-I", "-c", STATUS_SCRIPT, remote_dir, json.dumps(list(names)), ATTEMPT_VARIABLE)
    )


def poll_destination(destination: str, shards: Sequence[dict[str, Any]]) -> dict[int, dict[str, Any]] | None:
    """Each shard's current attempt on one destination, or ``None`` when it cannot be reached."""

    report: dict[int, dict[str, Any]] = {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for shard in shards:
        groups.setdefault((shard["python"], shard["remote_dir"]), []).append(shard)
    try:
        for (python, remote_dir), members in groups.items():
            names = [shard["attempts"][-1] for shard in members]
            states = _last_json(Host(destination).check(status_script(python, remote_dir, names)))
            for shard, name in zip(members, names, strict=True):
                report[shard["index"]] = states[name]
    except (HostError, KeyError, TypeError):
        return None
    return report


def apply_status(shard: dict[str, Any], status: dict[str, Any] | None) -> str:
    """Update a running ``shard`` from one poll; return how to show it."""

    if shard["state"] == "running" and status is not None:
        if status["exit"] is not None:
            shard["state"] = "succeeded" if status["exit"] == 0 else "failed"
            shard["exit"] = status["exit"]
        elif not status["alive"]:
            shard["state"] = "lost"
    if shard["state"] == "succeeded":
        return "succeeded"
    if shard["state"] == "failed":
        return f"failed (exit {shard['exit']})"
    if shard["state"] == "lost":
        return "lost (its process ended without an exit status)"
    if shard["state"] == "unreachable":
        return shard.get("error") or "unreachable"
    if status is None:
        return "unreachable"
    if status.get("total_episodes") is not None:
        episodes = status.get("episodes") or 0
        rate = status.get("success_rate")
        rate_note = f" ({rate:.1%})" if isinstance(rate, (int, float)) and episodes > 0 else ""
        return f"{episodes}/{status['total_episodes']} ep{rate_note}"
    if status["total"] is None:
        return "starting"
    return f"{status['done'] or 0}/{status['total']} items"


def poll(
    shards: Sequence[dict[str, Any]], *, states: frozenset[str] = frozenset({"running"}),
) -> dict[int, dict[str, Any] | None]:
    """Poll every matching shard, one SSH call per destination, in parallel."""

    by_destination: dict[str, list[dict[str, Any]]] = {}
    for shard in shards:
        if shard["state"] in states:
            by_destination.setdefault(shard["destination"], []).append(shard)
    if not by_destination:
        return {}
    with ThreadPoolExecutor(max_workers=min(16, len(by_destination)) or 1) as pool:
        polled = list(pool.map(lambda item: poll_destination(*item), by_destination.items()))
    statuses: dict[int, dict[str, Any] | None] = {}
    for (_, members), report in zip(by_destination.items(), polled, strict=True):
        for shard in members:
            statuses[shard["index"]] = None if report is None else report.get(shard["index"])
    return statuses


def stop_script(remote_dir: str, name: str) -> str:
    """Send SIGTERM to an attempt, if the process with its PID still is the attempt."""

    base = f"{remote_dir}/{name}"
    marker = _q(f"{ATTEMPT_VARIABLE}={base}")
    return (
        f"[ ! -e {_q(base + '.exit')} ] && pid=$(cat {_q(base + '.pid')}) && "
        f"grep -Fqxz -e {marker} \"/proc/$pid/environ\" && kill -TERM \"$pid\""
    )


def stop_shards(shards: Sequence[dict[str, Any]]) -> None:
    """Send SIGTERM to every running attempt; the runtime then stops its Workers and Policy Servers."""

    running = [shard for shard in shards if shard["state"] == "running"]
    if not running:
        return

    def one(shard: dict[str, Any]) -> None:
        name = shard["attempts"][-1]
        with suppress(HostError):
            Host(shard["destination"]).run(stop_script(shard["remote_dir"], name))

    with ThreadPoolExecutor(max_workers=min(16, len(running)) or 1) as pool:
        list(pool.map(one, running))


def shard_error(shard: dict[str, Any]) -> str | None:
    """The last error the attempt reported: its ``--json`` summary, else the end of its log."""

    base = f"{shard['remote_dir']}/{shard['attempts'][-1]}"
    try:
        result = Host(shard["destination"]).run(
            f"tail -n 1 {_q(base + '.out')}; tail -n 3 {_q(base + '.log')}"
        )
    except HostError:
        return None
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    for line in lines:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("error"):
            return str(value["error"])
    return lines[-1] if lines else None


# ---------------------------------------------------------------------------------------------------------
# Merge


def pack_script(remote_dir: str, name: str) -> str:
    inputs = " ".join(_q(f"{name}/{item}") for item in MERGE_INPUTS)
    return (
        f"cd {_q(remote_dir)} || exit 3\nset --\n"
        f"for f in {inputs}; do if [ -e \"$f\" ]; then set -- \"$@\" \"$f\"; fi; done\n"
        "exec tar czf - \"$@\""
    )


def unpack_script(root: str, name: str) -> str:
    return f"rm -rf -- {_q(f'{root}/{name}')} && mkdir -p {_q(root)} && exec tar xzf - -C {_q(root)}"


def copy_shard(source: dict[str, Any], target_destination: str, target_root: str) -> str:
    """Stream the merge inputs of ``source``'s attempt through this machine to ``target_root``."""

    name = source["attempts"][-1]
    sender = subprocess.Popen(
        Host(source["destination"]).argv(pack_script(source["remote_dir"], name)),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert sender.stdout is not None
    receiver = subprocess.Popen(
        Host(target_destination).argv(unpack_script(target_root, name)),
        stdin=sender.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    sender.stdout.close()
    try:
        _, receive_error = receiver.communicate(timeout=TRANSFER_TIMEOUT_S)
        _, send_error = sender.communicate(timeout=60)
    except subprocess.TimeoutExpired as exc:
        sender.kill()
        receiver.kill()
        raise HostError(
            f"copying shard {source['index']} did not finish in {TRANSFER_TIMEOUT_S:.0f} s"
        ) from exc
    if sender.returncode != 0 or receiver.returncode != 0:
        detail = (send_error or receive_error or b"").decode(errors="replace").strip().splitlines()
        raise HostError(
            f"copying shard {source['index']} from {source['host']} failed"
            + (f": {detail[-1]}" if detail else "")
        )
    return f"{target_root}/{name}"


def merge_on_first_host(plan: dict[str, Any], state: dict[str, Any]) -> str:
    """Collect every shard's records on the first host, run the shard merge there, return its result."""

    first = state["shards"][0]
    merged_dir = f"{first['remote_dir']}/merged"
    host = Host(first["destination"])
    existing = host.run(f"cat {_q(merged_dir + '/result.json')}")
    if existing.returncode == 0 and existing.stdout.strip():
        return existing.stdout
    inputs_root = f"{first['remote_dir']}/merge-inputs"
    shard_dirs = []
    for shard in state["shards"]:
        if shard["destination"] == first["destination"] and shard["remote_dir"] == first["remote_dir"]:
            shard_dirs.append(f"{shard['remote_dir']}/{shard['attempts'][-1]}")
        else:
            _log(f"copying shard {shard['index']}'s records from {shard['host']} to {first['host']}")
            shard_dirs.append(copy_shard(shard, first["destination"], inputs_root))
    command = [*plan["hosts"][0]["roboscope"], "merge", plan["benchmark"], plan["suite"]]
    for directory in shard_dirs:
        command += ["--shard-dir", directory]
    options = plan["options"]
    for flag in ("--runtime", "--tasks", "--episodes"):
        if flag in options:
            command += [flag, options[options.index(flag) + 1]]
    command += ["--output-dir", merged_dir]
    _log(f"merging the shards on {first['host']}")
    host.check("exec " + _command_text(command), TRANSFER_TIMEOUT_S)
    return host.check(f"cat {_q(merged_dir + '/result.json')}")


# ---------------------------------------------------------------------------------------------------------
# State


def write_state(output_dir: Path, state: dict[str, Any]) -> None:
    path = output_dir / STATE_NAME
    staging = path.with_name(f".{path.name}.{os.getpid()}")
    staging.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(staging, path)


def load_state(output_dir: Path, plan: dict[str, Any]) -> dict[str, Any] | None:
    """The state of an earlier run of this plan in ``output_dir``, or ``None`` for a new directory."""

    path = output_dir / STATE_NAME
    if not path.is_file():
        if output_dir.exists() and any(entry.name != ".hosts.lock" for entry in output_dir.iterdir()):
            raise cli.UsageError(
                f"{output_dir} is not empty and holds no {STATE_NAME}; choose a new --output-dir"
            )
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise cli.UsageError(f"cannot read {path}: {exc}") from exc
    if state.get("schema_version") != STATE_SCHEMA_VERSION or state.get("plan") != plan:
        raise cli.UsageError(
            f"{output_dir} belongs to a different multi-host run; give the same benchmark, suite, options "
            "and --hosts to follow it, or choose a new --output-dir"
        )
    return state


@contextmanager
def exclusive(output_dir: Path) -> Iterator[None]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / ".hosts.lock", "a+") as handle:
        if fcntl is not None:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise cli.UsageError(f"another {cli.PROG} eval is already following {output_dir}") from exc
        yield


# ---------------------------------------------------------------------------------------------------------
# Command


class _Stop(Exception):
    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


class _Detach(Exception):
    pass


@contextmanager
def _signals() -> Iterator[None]:
    """Ctrl-C and SIGTERM stop the shards; SIGHUP (the terminal went away) leaves them running."""

    def stop(signum, frame):
        raise _Stop(signum)

    def detach(signum, frame):
        raise _Detach()

    previous: dict[int, Any] = {
        signal.SIGINT: signal.signal(signal.SIGINT, stop),
        signal.SIGTERM: signal.signal(signal.SIGTERM, stop),
    }
    sighup = getattr(signal, "SIGHUP", None)
    if sighup is not None:
        previous[sighup] = signal.signal(sighup, detach)
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def follow_command(args: argparse.Namespace, output_dir: Path) -> str:
    """The command that follows this run again: the original arguments with this ``--output-dir``."""

    argv = [item for item in getattr(args, "argv", None) or [] if item != "--detach"]
    if args.output_dir is None:
        argv += ["--output-dir", str(output_dir)]
    return _command_text([cli.PROG, *argv])


def _log(message: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')} {cli.PROG} eval: {message}", file=sys.stderr, flush=True)


def wait_for_shards(
    suite_state: dict[str, Any],
    output_dir: Path,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    full_state: dict[str, Any] | None = None,
    *,
    benchmark: str | None = None,
    suite: str | None = None,
    as_json: bool = False,
) -> None:
    save_state = suite_state if full_state is None else full_state
    use_rich = (
        sleep is time.sleep
        and benchmark is not None
        and suite is not None
        and eval_ui.is_rich_tty(plain=as_json)
    )
    dashboard = (
        eval_ui.MultiHostEvalDashboard(benchmark or "", suite or "", suite_state["shards"], rich=True)
        if use_rich
        else None
    )
    last_line = None
    last_report = 0.0
    unreachable_since: dict[int, float] = {}
    delay = min(5.0, POLL_SECONDS)
    try:
        while True:
            statuses = poll(suite_state["shards"])
            now = monotonic()
            parts: list[str] = []
            for shard in suite_state["shards"]:
                index = shard["index"]
                status = statuses.get(index)
                if shard["state"] == "running":
                    if status is not None:
                        unreachable_since.pop(index, None)
                        label = apply_status(shard, status)
                        parts.append(f"shard {index} {shard['host']}: {label}")
                    else:
                        since = unreachable_since.setdefault(index, now)
                        elapsed = now - since
                        if elapsed >= UNREACHABLE_GRACE_SECONDS:
                            shard["state"] = "unreachable"
                            shard["error"] = f"host unreachable for {elapsed:.0f} s"
                            label = f"unreachable (timed out after {elapsed:.0f} s)"
                            parts.append(f"shard {index} {shard['host']}: {label}")
                        else:
                            label = apply_status(shard, None)
                            parts.append(f"shard {index} {shard['host']}: {label}")
                else:
                    label = apply_status(shard, status)
                    parts.append(f"shard {index} {shard['host']}: {label}")
                if dashboard is not None:
                    st = status or {}
                    ep_total = st.get("total_episodes")
                    if ep_total is not None:
                        done_val = int(st.get("episodes") or 0)
                        total_val: int | None = int(ep_total)
                        unit = "ep"
                    else:
                        done_val = int(st.get("done") or 0)
                        total_val = int(st["total"]) if st.get("total") is not None else None
                        unit = "items"
                    dashboard.update_shard(
                        index,
                        done_val,
                        total_val,
                        label,
                        unit=unit,
                        successes=int(st["successes"]) if st.get("successes") is not None else None,
                        failures=int(st["failures"]) if st.get("failures") is not None else None,
                        total_steps=int(st["total_steps"]) if st.get("total_steps") is not None else None,
                    )
            write_state(output_dir, save_state)
            if dashboard is not None:
                dashboard.draw()
            else:
                line = " | ".join(parts)
                if line != last_line or now - last_report >= REPORT_SECONDS:
                    _log(line)
                    last_line, last_report = line, now
            if all(shard["state"] != "running" for shard in suite_state["shards"]):
                return
            if dashboard is not None:
                deadline = time.monotonic() + delay
                while time.monotonic() < deadline:
                    dashboard.draw()
                    time.sleep(min(0.15, max(0.0, deadline - time.monotonic())))
            else:
                sleep(delay)
            delay = min(delay * 2, POLL_SECONDS)
    finally:
        if dashboard is not None:
            dashboard.draw()
            dashboard.close()


def _refresh_unreachable(suite_state: dict[str, Any], output_dir: Path, full_state: dict[str, Any]) -> None:
    """Re-poll previously unreachable shards before retrying: an attempt may have continued or finished."""

    unreachable = [shard for shard in suite_state["shards"] if shard["state"] == "unreachable"]
    if not unreachable:
        return
    statuses = poll(unreachable, states=frozenset({"unreachable"}))
    changed = False
    for shard in unreachable:
        status = statuses.get(shard["index"])
        if status is not None:
            shard.pop("error", None)
            shard["state"] = "running"
            apply_status(shard, status)
            changed = True
    if changed:
        write_state(output_dir, full_state)


def _pending_targets(
    plan: dict[str, Any], suite_state: dict[str, Any],
) -> tuple[list[tuple[int, str, str]], dict[int, str]]:
    """Build retry candidate attempts without mutating ``suite_state`` until preflight succeeds."""

    targets: list[tuple[int, str, str]] = []
    retry_attempts: dict[int, str] = {}
    for shard in suite_state["shards"]:
        state = shard["state"]
        if state == "new":
            targets.append((shard["index"], shard["attempts"][-1], shard["remote_dir"]))
        elif state in RETRYABLE_STATES:
            name = attempt_name(shard["index"], len(shard["attempts"]))
            retry_attempts[shard["index"]] = name
            targets.append((shard["index"], name, shard["remote_dir"]))
    return targets, retry_attempts


def _apply_retry_attempts(suite_state: dict[str, Any], retry_attempts: dict[int, str]) -> None:
    if not retry_attempts:
        return
    for shard in suite_state["shards"]:
        if shard["index"] in retry_attempts:
            shard["attempts"].append(retry_attempts[shard["index"]])
            shard["state"] = "new"
            shard.pop("exit", None)
            shard.pop("error", None)


def _new_suite_shards(plan: dict[str, Any], reports: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "host": entry["name"],
            "destination": entry["destination"],
            "remote_dir": str(Path(reports[index]["output_dir"]).parent),
            "python": reports[index]["python"],
            "attempts": [attempt_name(index, 0)],
            "state": "new",
        }
        for index, entry in enumerate(plan["hosts"])
    ]


def _host_entries(suite_state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "index": shard["index"], "host": shard["host"], "state": shard["state"],
            "remote_dir": f"{shard['remote_dir']}/{shard['attempts'][-1]}",
            **({"error": shard["error"]} if shard.get("error") else {}),
        }
        for shard in suite_state["shards"]
    ]


def summary(
    plan: dict[str, Any], suite_state: dict[str, Any], result_dir: Path, exit_code: int,
    *, wall_s: float | None = None,
) -> dict[str, Any]:
    elapsed = (time.time() - suite_state.get("started_at", time.time())) if wall_s is None else wall_s
    value = cli.eval_summary(
        plan["benchmark"], plan["suite"], result_dir, exit_code, elapsed,
        reduced=bool(plan.get("reduced")),
    )
    value.pop("error", None)
    value["hosts"] = _host_entries(suite_state)
    return value


def _stop_gracefully(suite_state: dict[str, Any], output_dir: Path, full_state: dict[str, Any]) -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _log("stopping the shards")
    stop_shards(suite_state["shards"])
    deadline = time.monotonic() + STOP_GRACE_SECONDS

    def any_running() -> bool:
        return any(shard["state"] == "running" for shard in suite_state["shards"])

    while time.monotonic() < deadline and any_running():
        time.sleep(min(5.0, POLL_SECONDS))
        statuses = poll(suite_state["shards"])
        for shard in suite_state["shards"]:
            if shard["state"] == "running":
                apply_status(shard, statuses.get(shard["index"]))
    write_state(output_dir, full_state)


def _format_single_suite_line(
    s_plan: dict[str, Any], suite_state: dict[str, Any], result_dir: Path, value: dict[str, Any],
) -> str:
    target = f"{s_plan['benchmark']}/{s_plan['suite']}"
    count = len(suite_state["shards"])
    rate = value.get("success_rate")
    rate_text = f" ({rate:.1%})" if isinstance(rate, (int, float)) else ""
    selection = value.get("selection")
    partial_note = (
        f" [partial: {selection['episodes']} of {selection['full_episodes']} episodes]"
        if isinstance(selection, dict) and selection.get("partial")
        else ""
    )
    return (
        f"{cli.PROG} eval {target} on {count} hosts: {value['successes']}/{value['episodes']} episodes "
        f"succeeded{rate_text}{cli.excluded_text(value)}{partial_note}, wall {value['wall_s']:.0f} s; "
        "merged result in "
        f"{result_dir / 'result.json'}"
    )


def _run_suite_shards(
    args: argparse.Namespace,
    s_plan: dict[str, Any],
    suite_state: dict[str, Any],
    state_dir: Path,
    result_dir: Path,
    full_state: dict[str, Any],
    *,
    needs_preflight: bool,
) -> tuple[int, str | None]:
    """Run, wait and merge one suite's shards; return ``(exit_code, advice)``.

    May raise ``_Stop`` or ``_Detach`` when interrupted while waiting.
    """

    suite_state.setdefault("started_at", full_state.get("started_at", time.time()))
    if needs_preflight:
        _refresh_unreachable(suite_state, state_dir, full_state)
        targets, retry_attempts = _pending_targets(s_plan, suite_state)
        if targets:
            preflight(s_plan, targets)
            _apply_retry_attempts(suite_state, retry_attempts)
            write_state(state_dir, full_state)
    with _signals():
        try:
            for shard in suite_state["shards"]:
                if shard["state"] == "new":
                    start_shard(s_plan, shard)
                    write_state(state_dir, full_state)
                    _log(
                        f"started shard {shard['index']} on {shard['host']} in "
                        f"{shard['remote_dir']}/{shard['attempts'][-1]}"
                    )
            if args.detach:
                return cli.EXIT_OK, follow_command(args, state_dir)
            if any(shard["state"] == "running" for shard in suite_state["shards"]):
                wait_for_shards(
                    suite_state,
                    state_dir,
                    full_state=full_state,
                    benchmark=s_plan["benchmark"],
                    suite=s_plan["suite"],
                    as_json=bool(getattr(args, "json", False)),
                )
        except _Detach:
            write_state(state_dir, full_state)
            return 128 + getattr(signal, "SIGHUP", 1), None
        except _Stop as stop:
            _stop_gracefully(suite_state, state_dir, full_state)
            return 128 + stop.signum, None
        except HostError as exc:
            write_state(state_dir, full_state)
            raise cli.UsageError(str(exc)) from exc
    failed = [shard for shard in suite_state["shards"] if shard["state"] != "succeeded"]
    if failed:
        for shard in failed:
            if shard["state"] == "unreachable":
                shard.setdefault("error", "host unreachable")
            else:
                shard["error"] = shard_error(shard)
            log = f"{shard['remote_dir']}/{shard['attempts'][-1]}.log"
            _log(
                f"shard {shard['index']} on {shard['host']} {shard['state']}: "
                f"{shard['error'] or 'no error message'}; log {log}"
            )
        write_state(state_dir, full_state)
        return (
            cli.EXIT_FAILED,
            f"to start new attempts for the failed shards and merge, run:\n  "
            f"{follow_command(args, state_dir)}",
        )
    try:
        merged = merge_on_first_host(s_plan, suite_state)
    except HostError as exc:
        _log(f"merge failed: {exc}")
        return (
            cli.EXIT_FAILED,
            f"to merge again, run:\n  {follow_command(args, state_dir)}",
        )
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "result.json").write_text(merged, encoding="utf-8")
    first = suite_state["shards"][0]
    suite_state["merged"] = f"{first['host']}:{first['remote_dir']}/merged"
    suite_state["wall_s"] = round(time.time() - suite_state["started_at"], 1)
    write_state(state_dir, full_state)
    return cli.EXIT_OK, None


def _finish(
    args: argparse.Namespace, plan: dict[str, Any], state: dict[str, Any], output_dir: Path, exit_code: int,
    advice: str | None,
) -> int:
    value = summary(plan, state, output_dir, exit_code)
    if args.json:
        print(json.dumps(value, sort_keys=True))
        if advice:
            print(f"{cli.PROG} eval: {advice}", file=sys.stderr)
        return exit_code
    target = f"{plan['benchmark']}/{plan['suite']}"
    count = len(state["shards"])
    if exit_code == cli.EXIT_OK and value.get("episodes") is not None:
        print(_format_single_suite_line(plan, state, output_dir, value))
    else:
        failed = sum(shard["state"] != "succeeded" for shard in state["shards"])
        reason = f"{failed} of {count} shards did not succeed" if failed else "the merge failed"
        print(f"{cli.PROG} eval {target} on {count} hosts: {reason}; {advice}", file=sys.stderr)
    return exit_code


def _run_multi_suite(
    args: argparse.Namespace, plan: dict[str, Any], state: dict[str, Any], output_dir: Path,
    *, resumed: bool,
) -> int:
    suites = plan_suites(plan)
    if resumed:
        pending_requests: list[tuple[str, dict[str, Any], list[tuple[int, str, str]]]] = []
        candidate_retries: dict[str, dict[int, str]] = {}
        for suite in suites:
            s_state = state["suites"][suite]
            if s_state.get("merged") and (output_dir / suite / "result.json").is_file():
                continue
            _refresh_unreachable(s_state, output_dir, state)
            targets, retries = _pending_targets(suite_plan(plan, suite), s_state)
            if targets:
                pending_requests.append((suite, suite_plan(plan, suite), targets))
                candidate_retries[suite] = retries
        if pending_requests:
            preflight_all(pending_requests)
            for suite, retries in candidate_retries.items():
                _apply_retry_attempts(state["suites"][suite], retries)
            write_state(output_dir, state)

    summaries: list[dict[str, Any]] = []
    begun: list[str] = []
    signal_exit = cli.EXIT_OK
    advice: str | None = None
    for suite in suites:
        s_plan = suite_plan(plan, suite)
        s_state = state["suites"][suite]
        suite_dir = output_dir / suite
        if s_state.get("merged") and (suite_dir / "result.json").is_file():
            s_summary = summary(s_plan, s_state, suite_dir, cli.EXIT_OK, wall_s=s_state.get("wall_s", 0.0))
            summaries.append(s_summary)
            begun.append(suite)
            if not args.json:
                print(_format_single_suite_line(s_plan, s_state, suite_dir, s_summary), flush=True)
            continue
        begun.append(suite)
        exit_code, suite_advice = _run_suite_shards(
            args, s_plan, s_state, output_dir, suite_dir, state, needs_preflight=False,
        )
        if args.detach and exit_code == cli.EXIT_OK and suite_advice is not None:
            print(f"{cli.PROG} eval: the shards for {suite} run on; follow and merge with:\n  {suite_advice}")
            return cli.EXIT_OK
        if exit_code > 128:
            signal_exit = exit_code
            return exit_code
        s_summary = summary(s_plan, s_state, suite_dir, exit_code)
        summaries.append(s_summary)
        if suite_advice:
            advice = suite_advice
        if not args.json:
            if exit_code == cli.EXIT_OK and s_summary.get("episodes") is not None:
                print(_format_single_suite_line(s_plan, s_state, suite_dir, s_summary), flush=True)
            else:
                failed_count = sum(shard["state"] != "succeeded" for shard in s_state["shards"])
                reason = (
                    f"{failed_count} of {len(s_state['shards'])} shards did not succeed"
                    if failed_count else "the merge failed"
                )
                print(
                    f"{cli.PROG} eval {plan['benchmark']}/{suite} on {len(s_state['shards'])} hosts: "
                    f"{reason}; {suite_advice}",
                    file=sys.stderr,
                )
        if any(shard["state"] == "unreachable" for shard in s_state["shards"]):
            # Do not launch another suite onto a host whose earlier attempt may still hold its GPU.
            break

    failed_suites = [item["suite"] for item in summaries if item["exit_code"] != cli.EXIT_OK]
    not_run = suites[len(begun):]
    total = {
        "command": "eval",
        "benchmark": plan["benchmark"],
        "exit_code": signal_exit or (cli.EXIT_FAILED if failed_suites else cli.EXIT_OK),
        "output_dir": str(output_dir),
        "wall_s": round(time.time() - state["started_at"], 1),
        "suites": summaries,
        "failed": failed_suites,
        "not_run": not_run,
        **cli.total_counts(summaries),
    }
    if partial := [item["suite"] for item in summaries if "selection" in item]:
        total["partial"] = partial
    if args.json:
        print(json.dumps(total, sort_keys=True))
        if advice:
            print(f"{cli.PROG} eval: {advice}", file=sys.stderr)
    else:
        print(cli.format_total(total, len(suites)), file=sys.stderr if total["exit_code"] else sys.stdout)
        if advice and total["exit_code"] != cli.EXIT_OK:
            print(f"{cli.PROG} eval: {advice}", file=sys.stderr)
    return total["exit_code"]


def run(args: argparse.Namespace, now: datetime | None = None) -> int:
    """``roboscope eval ... --hosts``."""

    validate_host_eval_args(args)
    entries = resolve_hosts(args.hosts)
    suites = resolve_suites(args, entries)
    benchmark = cli.BenchmarkName(args.benchmark)
    label = f"{suites[0]}-hosts" if len(suites) == 1 else "hosts"
    output_dir = (
        cli._absolute(args.output_dir) if args.output_dir is not None
        else cli.default_output_dir(
            benchmark, label, now or datetime.now(), Path.cwd() / cli.RUNS_DIR_NAME,
        )
    )
    plan = make_plan(args, entries, suites, output_dir)
    if args.dry_run:
        requests = [
            (
                suite,
                suite_plan(plan, suite),
                [
                    (index, attempt_name(index, 0), f"{entry['dir']}/{suite_plan(plan, suite)['run_name']}")
                    for index, entry in enumerate(entries)
                ],
            )
            for suite in suites
        ]
        grouped = preflight_all(requests)
        if len(suites) == 1:
            reports = grouped[suites[0]]
            payload: dict[str, Any] = {
                "command": "eval", "dry_run": True,
                "hosts": [reports[index] for index in sorted(reports)],
            }
        else:
            payload = {
                "command": "eval",
                "dry_run": True,
                "benchmark": args.benchmark,
                "suites": suites,
                "runs": {
                    suite: {"hosts": [grouped[suite][index] for index in sorted(grouped[suite])]}
                    for suite in suites
                },
            }
        print(json.dumps(payload, sort_keys=True, indent=None if args.json else 2))
        return cli.EXIT_OK

    created = not output_dir.exists()
    runs_root = Path.cwd() / cli.RUNS_DIR_NAME
    created_runs_root = args.output_dir is None and not runs_root.exists()
    with exclusive(output_dir):
        state = load_state(output_dir, plan)
        resumed = state is not None
        if state is None:
            requests = [
                (
                    suite,
                    suite_plan(plan, suite),
                    [
                        (
                            index,
                            attempt_name(index, 0),
                            f"{entry['dir']}/{suite_plan(plan, suite)['run_name']}",
                        )
                        for index, entry in enumerate(entries)
                    ],
                )
                for suite in suites
            ]
            try:
                grouped = preflight_all(requests)
            except Exception:
                if created:
                    shutil.rmtree(output_dir, ignore_errors=True)
                if created_runs_root:
                    with suppress(OSError):
                        runs_root.rmdir()
                raise
            if args.output_dir is None:
                cli.prepare_default_runs_dir(args, "eval")
            started_at = time.time()
            if len(suites) == 1:
                state = {
                    "schema_version": STATE_SCHEMA_VERSION,
                    "plan": plan,
                    "started_at": started_at,
                    "shards": _new_suite_shards(plan, grouped[suites[0]]),
                }
            else:
                state = {
                    "schema_version": STATE_SCHEMA_VERSION,
                    "plan": plan,
                    "started_at": started_at,
                    "suites": {
                        suite: {
                            "started_at": started_at,
                            "shards": _new_suite_shards(suite_plan(plan, suite), grouped[suite]),
                        }
                        for suite in suites
                    },
                }
            write_state(output_dir, state)
        if len(suites) == 1:
            exit_code, advice = _run_suite_shards(
                args, plan, state, output_dir, output_dir, state, needs_preflight=resumed,
            )
            if args.detach and exit_code == cli.EXIT_OK and advice is not None:
                print(
                    f"{cli.PROG} eval: the shards run on; follow and merge them with:\n  {advice}"
                )
                return cli.EXIT_OK
            if exit_code > 128:
                return exit_code
            return _finish(args, plan, state, output_dir, exit_code, advice)
        return _run_multi_suite(args, plan, state, output_dir, resumed=resumed)


__all__ = ["command_hosts", "run"]
