# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""The ``roboscope`` command: evaluate a Policy, check or build a benchmark runtime, merge shards.

``roboscope`` and ``python -m roboscope_kit`` are the same program. It only assembles arguments: ``eval``
and ``check`` call the unchanged benchmark runtime (:mod:`roboscope_kit.runtime.benchmark.cli`) with the
argument list ``python -m roboscope_kit.runtime.benchmark`` takes, and ``merge`` calls the unchanged shard
merge with its own arguments. Those two module commands are deprecated.

Exit codes: 0 success; 1 the evaluation, check, build or merge failed, also when the runtime refused it before
the first episode (a missing checkpoint, an output directory in use); 2 this command refused its arguments or
a precondition; 128 + N after signal N.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import takewhile
from pathlib import Path
from typing import Any

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.policy import EVAL_MODES
from roboscope_kit.policy_config import POLICY_CONFIG_SCHEMA_VERSION, load_policy_runtime_config
from roboscope_kit.runtime.benchmark.run_cache import CACHE_MODES

PROG = "roboscope"
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
MANIFEST_NAME = "benchmark-manifest.json"
REPOSITORY_URL = "https://github.com/MINT-SJTU/RoboScope-Kit"

# Benchmarks whose build script reads only the shipped ``benchmarks/`` tree, so the copy in the wheel can run
# it. The values are the free space, in GB, a first build needs: rough upper bounds from the asset sizes the
# scripts state plus their environments.
BUILDABLE_BENCHMARKS: dict[BenchmarkName, int] = {
    BenchmarkName.CALVIN: 10,
    BenchmarkName.LIBERO: 10,
    BenchmarkName.LIBERO_PLUS: 25,
    BenchmarkName.LIBERO_PRO: 10,
    BenchmarkName.ROBOCASA: 20,
    BenchmarkName.ROBOINF: 45,
    BenchmarkName.ROBOTWIN: 45,
}

# Benchmarks that ship complete in the package. ``build`` copies their runtime (the manifest and the files
# beside it) and registers it; without a build, ``eval`` and ``check`` use the package's own copy.
BUILTIN_BENCHMARKS: frozenset[BenchmarkName] = frozenset({BenchmarkName.TOY})

# Benchmarks that read settings from a ``benchmark-config.json`` beside the Policy script.
CONFIGURED_BENCHMARKS: frozenset[BenchmarkName] = frozenset({BenchmarkName.METAWORLD})

# Options of earlier versions and what replaces them, for the error that refuses them.
REMOVED_OPTIONS = {
    "--policy-config": "put its command in --policy",
    "--policy-python": 'name it in --policy "/path/to/python policy.py"',
    "--policy-cwd": "run roboscope in that directory",
    "--checkpoint-source": "it is now --checkpoint",
    "--benchmark-manifest": "it is now --runtime",
}


def _absolute(path: str | Path) -> Path:
    """An absolute, normalized path; symlinks are kept, so a virtual environment's Python stays itself."""

    return Path(os.path.abspath(os.path.expanduser(path)))


class UsageError(Exception):
    """The command cannot start; reported with exit code 2."""


class _ArgumentParser(argparse.ArgumentParser):
    """Take options by their full names, and raise argument errors so ``main`` can report them as JSON."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**{**kwargs, "allow_abbrev": False})

    def error(self, message: str):
        raise _ParseError(self, message)


class _ParseError(Exception):
    def __init__(self, parser: argparse.ArgumentParser, message: str) -> None:
        super().__init__(message)
        self.parser = parser


# ---------------------------------------------------------------------------------------------------------
# Locations


def roboscope_home() -> Path:
    """Where runtimes are built by default: ``$ROBOSCOPE_HOME``, else ``~/.roboscope``."""

    value = os.environ.get("ROBOSCOPE_HOME", "").strip()
    return _absolute(value) if value else Path.home() / ".roboscope"


def registry_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME", "").strip() or str(Path.home() / ".config")
    return Path(base) / "roboscope-kit" / "runtimes.json"


def registered_runtimes() -> dict[str, str]:
    path = registry_path()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        raise UsageError(f"cannot read the runtime registry {path}: {exc}") from exc
    runtimes = value.get("runtimes") if isinstance(value, dict) else None
    if not isinstance(runtimes, dict):
        raise UsageError(f"the runtime registry {path} has no runtimes object")
    return {str(name): str(location) for name, location in runtimes.items()}


def register_runtime(benchmark: BenchmarkName, install_dir: Path) -> Path:
    path = registry_path()
    runtimes = registered_runtimes()
    runtimes[benchmark.value] = str(install_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{os.getpid()}")
    staging.write_text(
        json.dumps({"schema_version": 1, "runtimes": dict(sorted(runtimes.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(staging, path)
    return path


def manifest_in(location: Path) -> Path:
    """The manifest a ``--runtime`` value names: the file itself, or the one in that directory."""

    path = _absolute(location)
    if path.is_dir():
        path = path / MANIFEST_NAME
    if not path.is_file():
        raise UsageError(f"benchmark manifest not found: {path}")
    return path


def resolve_manifest(benchmark: BenchmarkName, given: Path | None) -> Path:
    """An explicit manifest or runtime directory, else the registered runtime, else the default home."""

    if given is not None:
        return manifest_in(given)
    registered = registered_runtimes().get(benchmark.value)
    if registered is not None and (benchmark not in BUILTIN_BENCHMARKS or Path(registered).is_dir()):
        return manifest_in(Path(registered))
    default = roboscope_home() / benchmark.value / MANIFEST_NAME
    if default.is_file():
        return default
    if benchmark in BUILTIN_BENCHMARKS:
        directory = shipped_benchmark_dir(benchmark, MANIFEST_NAME)
        if directory is not None:
            return directory / MANIFEST_NAME
    raise UsageError(
        f"no {benchmark.value} runtime is registered; build one with `{PROG} build {benchmark.value}` or "
        "give its runtime directory or benchmark-manifest.json"
    )


def manifest_defaults(manifest: Path) -> dict[str, Any]:
    """The ``defaults`` object of a manifest; empty when the runtime will refuse the file anyway."""

    try:
        defaults = json.loads(manifest.read_text(encoding="utf-8")).get("defaults")
    except (OSError, json.JSONDecodeError, AttributeError):
        return {}
    return defaults if isinstance(defaults, dict) else {}


def default_output_dir(benchmark: BenchmarkName, label: str, now: datetime, root: Path) -> Path:
    """A new directory under ``root``: ``<benchmark>-<label>-<YYYYmmdd-HHMMSS>[-<n>]``."""

    stem = f"{benchmark.value}-{label}-{now.strftime('%Y%m%d-%H%M%S')}"
    candidate = root / stem
    index = 1
    while candidate.exists():
        index += 1
        candidate = root / f"{stem}-{index}"
    return candidate


def shipped_benchmark_dir(benchmark: BenchmarkName, marker: str = "build-runtime.sh") -> Path | None:
    """The benchmark's directory shipped in the wheel, or a source checkout's own ``benchmarks/`` copy.

    ``marker`` is the file the directory must hold: the build script, or the manifest.
    """

    package = Path(__file__).resolve().parent
    for root in (package / "_benchmarks", package.parents[3] / "benchmarks"):
        if (root / benchmark.value / marker).is_file():
            return root / benchmark.value
    return None


def build_script(benchmark: BenchmarkName) -> Path:
    directory = shipped_benchmark_dir(benchmark)
    if directory is not None:
        return directory / "build-runtime.sh"
    raise UsageError(
        f"this roboscope-kit installation carries no build script for {benchmark.value}; reinstall it "
        f"from PyPI or build from a clone of {REPOSITORY_URL}"
    )


def shipped_suites(benchmark: BenchmarkName) -> tuple[str, ...]:
    directory = shipped_benchmark_dir(benchmark, MANIFEST_NAME)
    if directory is None:
        return ()
    try:
        manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    return tuple(manifest.get("supported_suites", {}).get(benchmark.value, ()))


def validate_suite(benchmark: BenchmarkName, suite: str) -> None:
    """Refuse a suite the benchmark does not define, before any runtime is looked up."""

    if suite in shipped_suites(benchmark):
        return
    from roboscope_kit.runtime.benchmark.registry import benchmark_factory

    try:
        benchmark_factory(benchmark).validate_suite(suite)
    except ValueError as exc:
        suites = shipped_suites(benchmark)
        listed = f"; its suites are {', '.join(suites)}" if suites else ""
        raise UsageError(f"{benchmark.value} has no suite {suite!r}{listed}") from exc


# ---------------------------------------------------------------------------------------------------------
# Policy


_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def python_imports_kit(python: str, assignments: Sequence[str] = ()) -> bool:
    if _absolute(python) == _absolute(sys.executable) and not assignments:
        return True
    env = {**os.environ, **dict(item.split("=", 1) for item in assignments)}
    try:
        result = subprocess.run(
            [python, "-c", "import roboscope_kit"], capture_output=True, timeout=120, check=False, env=env,
        )
    except OSError as exc:
        raise UsageError(f"cannot run the Policy's Python {python}: {exc}") from exc
    return result.returncode == 0


def policy_configs_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME", "").strip() or str(Path.home() / ".cache")
    return Path(base) / "roboscope-kit" / "policy-configs"


def policy_config_text(
    command: Sequence[str], cwd: Path, benchmark_config: dict[str, Any] | None = None,
) -> str:
    """The canonical JSON the runtime takes the Policy as: equal Policies give equal text."""

    value: dict[str, Any] = {
        "schema_version": POLICY_CONFIG_SCHEMA_VERSION, "command": list(command), "cwd": str(cwd),
    }
    if benchmark_config:
        value["benchmark_config"] = benchmark_config
    return json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"


def write_policy_config(text: str) -> Path:
    """Store the runtime's Policy file outside every output directory, named by its SHA-256."""

    directory = policy_configs_dir()
    path = directory / f"{hashlib.sha256(text.encode('utf-8')).hexdigest()}.json"
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        directory.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f".{path.name}.{os.getpid()}")
        staging.write_text(text, encoding="utf-8")
        os.replace(staging, path)
    return path


def split_policy(text: str) -> tuple[list[str], list[str]]:
    """``--policy`` as environment assignments and the command they precede.

    ``text`` is a Policy script or the command that starts the Policy, as typed in a terminal: optional
    ``NAME=VALUE`` assignments, then a program and its arguments. A ``.py`` script in the program's place runs
    with the Python that runs ``roboscope``.
    """

    if os.path.isfile(os.path.expanduser(text)):
        assignments, command = [], [text]
    else:
        try:
            words = shlex.split(text)
        except ValueError as exc:
            raise UsageError(f"--policy is not a command: {exc}") from exc
        if words and Path(words[0]).name == "env" and not "".join(words[1:2]).startswith("-"):
            words = words[1:]
        count = 0
        while count < len(words) and _ASSIGNMENT.match(words[count]):
            count += 1
        assignments, command = words[:count], words[count:]
    if not command:
        raise UsageError("--policy names no Policy; give a script or the command that starts it")
    program = os.path.expanduser(command[0])
    if Path(program).suffix.lower() == ".json":
        raise UsageError(f"--policy takes a Policy script or the command that starts it, not {program}")
    if Path(program).suffix == ".py":
        command = [sys.executable, program, *command[1:]]
    elif (found := shutil.which(program)) is None:
        raise UsageError(f"--policy: {program} was not found or is not executable")
    else:
        command = [found, *command[1:]]
    index = _script_index(command)
    if index is not None and command[index].endswith(".py"):
        script = _absolute(command[index])
        if not script.is_file():
            where = "" if command[index].startswith(("/", "~")) else f" in {Path.cwd()}"
            raise UsageError(f"--policy: {command[index]} was not found{where}")
        command[index] = str(script)
    return assignments, [str(_absolute(command[0])), *command[1:]]


def _is_python(program: str) -> bool:
    return Path(program).name.startswith("python")


def _script_index(command: Sequence[str]) -> int | None:
    """Where a Python command names its script; None for a module (``-m``), code (``-c``) or no Python."""

    index = 1
    while _is_python(command[0]) and index < len(command):
        word = command[index]
        if word == "--":
            return index + 1 if index + 1 < len(command) else None
        if not word.startswith("-"):
            return index
        if word == "-":
            return None
        index += 1
        if word.startswith("--"):
            index += word == "--check-hash-based-pycs"
            continue
        # A letter that takes a value ends the group: its value is the rest of the word, or the next word.
        letter = re.search("[cmWX]", word)
        if letter and letter.group() in "cm":
            return None
        if letter and letter.end() == len(word):
            index += 1
    return None


def policy_script(command: Sequence[str]) -> Path | None:
    """The Policy script a command names: a Python's script, else the program's first ``.py`` file."""

    if _is_python(command[0]):
        index = _script_index(command)
        words = [] if index is None else [command[index]]
    else:
        words = list(takewhile(lambda word: word not in ("-m", "-c"), command))
    return next((_absolute(word) for word in words if word.endswith(".py") and os.path.isfile(word)), None)


def benchmark_config_beside(command: Sequence[str], benchmark: BenchmarkName) -> dict[str, Any]:
    """What ``benchmark-config.json`` beside the Policy script declares for this benchmark."""

    script = policy_script(command)
    folders = [] if script is None else [script.parent, script.resolve().parent]
    path = next((found for folder in folders if (found := folder / "benchmark-config.json").is_file()), None)
    if path is None:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UsageError(f"{path} is not readable JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise UsageError(f"{path} must hold one JSON object per benchmark")
    readers = sorted(item.value for item in CONFIGURED_BENCHMARKS)
    if unread := sorted(set(value) - set(readers)):
        raise UsageError(
            f"{path} names {', '.join(unread)}, but only {', '.join(readers)} reads settings from it"
        )
    config = value.get(benchmark.value)
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise UsageError(f"{path}: {benchmark.value} must be a JSON object")
    print(f"roboscope eval: {benchmark.value} settings from {path}", file=sys.stderr)
    return {benchmark.value: config}


def policy_from_args(
    args: argparse.Namespace,
    benchmark: BenchmarkName,
    *,
    imports_kit: Callable[[str, Sequence[str]], bool] = python_imports_kit,
    kit_root: Callable[[], Path] | None = None,
) -> Path:
    """The file the runtime takes the Policy from, written from ``--policy``."""

    assignments, command = split_policy(args.policy)
    benchmark_config = benchmark_config_beside(command, benchmark)
    if _is_python(command[0]) and not imports_kit(command[0], assignments):
        # The Policy's interpreter lacks the kit: put this installation's kit on its path, the way
        # simulator Workers import it.
        if kit_root is None:
            from roboscope_kit.runtime.benchmark.kit_path import kit_import_root

            kit_root = kit_import_root
        given = [item.split("=", 1)[1] for item in assignments if item.startswith("PYTHONPATH=")]
        inherited = given[-1] if given else os.environ.get("PYTHONPATH", "")
        path = os.pathsep.join(item for item in (str(kit_root()), inherited) if item)
        others = [item for item in assignments if not item.startswith("PYTHONPATH=")]
        assignments = [f"PYTHONPATH={path}", *others]
    if assignments:
        command = ["/usr/bin/env", *assignments, *command]
    path = write_policy_config(policy_config_text(command, Path.cwd(), benchmark_config))
    try:
        load_policy_runtime_config(path)
    except ValueError as exc:
        raise UsageError(f"--policy: {exc}") from exc
    return path


# ---------------------------------------------------------------------------------------------------------
# eval


def eval_runtime_argv(
    args: argparse.Namespace, benchmark: BenchmarkName, manifest: Path, output_dir: Path, policy_config: Path,
) -> list[str]:
    """The benchmark runtime's argument list for ``roboscope eval``."""

    argv = [
        "--benchmark", benchmark.value,
        "--suite", args.suite,
        "--benchmark-manifest", str(manifest),
        "--output-dir", str(output_dir),
    ]
    if args.checkpoint is not None:
        argv += ["--checkpoint-source", str(_absolute(args.checkpoint))]
    argv += ["--policy-config", str(policy_config)]
    for flag, value in (
        ("--episodes", args.episodes),
        ("--eval-mode", args.eval_mode),
        ("--shard-index", args.shard_index),
        ("--shard-count", args.shard_count),
        ("--shard-episodes", args.shard_episodes),
        ("--autotune-strategy", args.autotune_strategy),
        ("--run-cache", args.run_cache),
        ("--concurrency", args.concurrency),
        ("--replicas", args.replicas),
    ):
        if value is not None:
            argv += [flag, str(value)]
    for flag, enabled in (
        ("--quick-test", args.quick_test), ("--cuda-mps", args.cuda_mps), ("--profile", args.profile),
    ):
        if enabled:
            argv.append(flag)
    return argv


@dataclass(frozen=True)
class Invocation:
    """What ``eval`` or ``check`` hands to the benchmark runtime."""

    argv: list[str]
    output_dir: Path
    manifest: Path | None = None


def plan_eval(args: argparse.Namespace, now: datetime | None = None) -> Invocation:
    benchmark = BenchmarkName(args.benchmark)
    validate_suite(benchmark, args.suite)
    if args.checkpoint is None and benchmark not in BUILTIN_BENCHMARKS:
        raise UsageError("give the checkpoint with --checkpoint PATH")
    policy = policy_from_args(args, benchmark)
    manifest = resolve_manifest(benchmark, args.runtime)
    if args.checkpoint is None:
        # A built-in benchmark's manifest names the checkpoint that ships beside it.
        shipped = manifest_defaults(manifest).get("default_checkpoint")
        if not shipped:
            raise UsageError("give the checkpoint with --checkpoint PATH")
        args = argparse.Namespace(**{**vars(args), "checkpoint": manifest.parent / str(shipped)})
    output_dir = (
        _absolute(args.output_dir) if args.output_dir is not None
        else default_output_dir(
            benchmark, args.suite + ("-quick" if args.quick_test else ""),
            now or datetime.now(), Path.cwd() / "roboscope-runs",
        )
    )
    return Invocation(eval_runtime_argv(args, benchmark, manifest, output_dir, policy), output_dir, manifest)


def eval_summary(benchmark: str, suite: str, output_dir: Path, exit_code: int, wall_s: float) -> dict:
    summary: dict[str, Any] = {
        "command": "eval",
        "benchmark": benchmark,
        "suite": suite,
        "exit_code": exit_code,
        "output_dir": str(output_dir),
        "wall_s": round(wall_s, 1),
    }
    try:
        result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        result = None
    if exit_code != EXIT_OK:
        try:
            lines = (output_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()
            summary["error"] = json.loads(lines[-1]).get("message") if lines else None
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
    if isinstance(result, dict):
        standard = result.get("result") or {}
        summary.update({
            "episodes": standard.get("episodes"),
            "successes": standard.get("successes"),
            "success_rate": standard.get("success_rate"),
            "evaluation_s": (result.get("phase_timings") or {}).get("evaluation_s"),
            "autotune": result.get("autotune"),
        })
    return summary


def format_eval_summary(summary: dict) -> str:
    target = f"{summary['benchmark']}/{summary['suite']}"
    if summary["exit_code"] == EXIT_OK and summary.get("episodes") is not None:
        rate = summary.get("success_rate")
        rate_text = f" ({rate:.1%})" if isinstance(rate, (int, float)) else ""
        evaluation_s = summary.get("evaluation_s")
        timing = f", evaluation {evaluation_s:.0f} s" if isinstance(evaluation_s, (int, float)) else ""
        return (
            f"{PROG} eval {target}: {summary['successes']}/{summary['episodes']} episodes succeeded"
            f"{rate_text}{timing}, wall {summary['wall_s']:.0f} s; results in {summary['output_dir']}"
        )
    # The last line of a recorded error is the exception itself, after any Worker traceback.
    lines = [line.strip() for line in str(summary.get("error") or "").splitlines() if line.strip()]
    # ``package.module.SomeError: text`` reads better as ``SomeError: text``.
    cause = f" ({re.sub(r'^(?:[A-Za-z_][A-Za-z0-9_]*[.])+', '', lines[-1])})" if lines else ""
    return (
        f"{PROG} eval {target}: failed with exit code {summary['exit_code']}{cause}; the traceback is in "
        f"{summary['output_dir']}/errors.jsonl. A run cannot be resumed: run the command again with a new "
        "--output-dir (the default creates one) to start over"
    )


def run_runtime(invocation: Invocation) -> int:
    """Run the benchmark runtime in this process and map its outcome to an exit code."""

    from roboscope_kit.runtime.benchmark import cli as runtime_cli

    try:
        return EXIT_OK if runtime_cli.main(invocation.argv) == 0 else EXIT_FAILED
    except SystemExit as exc:  # The runtime turns SIGTERM and SIGHUP into SystemExit(128 + N).
        return exc.code if isinstance(exc.code, int) else EXIT_FAILED
    except KeyboardInterrupt:
        return 128 + 2
    except Exception:
        # The runtime records the error with its traceback before it raises; the summary line names the
        # cause, so the terminal shows the traceback only when no record holds it.
        if not _traceback_recorded(invocation.output_dir):
            traceback.print_exc()
        return EXIT_FAILED


def _traceback_recorded(output_dir: Path) -> bool:
    try:
        lines = (output_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()
        return bool(lines) and bool(json.loads(lines[-1]).get("traceback"))
    except (OSError, json.JSONDecodeError, AttributeError):
        return False


def require_nvidia_driver() -> None:
    """Explain a missing driver before the runtime would fail on ``nvidia-smi``."""

    if "CUDA_VISIBLE_DEVICES" not in os.environ and shutil.which("nvidia-smi") is None:
        raise UsageError("nvidia-smi was not found; evaluation needs an NVIDIA GPU with its driver installed")


def command_eval(args: argparse.Namespace) -> int:
    invocation = plan_eval(args)
    if manifest_defaults(invocation.manifest).get("requires_gpu", True):
        require_nvidia_driver()
    started = time.monotonic()
    exit_code = run_runtime(invocation)
    summary = eval_summary(
        args.benchmark, args.suite, invocation.output_dir, exit_code, time.monotonic() - started,
    )
    if args.json:
        print(json.dumps(summary, sort_keys=True))
    else:
        print(format_eval_summary(summary), file=sys.stderr if exit_code else sys.stdout)
    return exit_code


# ---------------------------------------------------------------------------------------------------------
# merge


def plan_merge(args: argparse.Namespace, now: datetime | None = None) -> Invocation:
    """The shard merge's argument list for ``roboscope merge``."""

    benchmark = BenchmarkName(args.benchmark)
    validate_suite(benchmark, args.suite)
    manifest = resolve_manifest(benchmark, args.runtime)
    output_dir = (
        _absolute(args.output_dir) if args.output_dir is not None
        else default_output_dir(
            benchmark, f"{args.suite}-merged", now or datetime.now(), Path.cwd() / "roboscope-runs",
        )
    )
    argv = ["--benchmark", benchmark.value, "--suite", args.suite]
    if args.episodes is not None:
        argv += ["--episodes", str(args.episodes)]
    argv += ["--benchmark-manifest", str(manifest)]
    for shard_dir in args.shard_dir:
        argv += ["--shard-dir", str(_absolute(shard_dir))]
    argv += ["--output-dir", str(output_dir)]
    return Invocation(argv, output_dir)


def command_merge(args: argparse.Namespace) -> int:
    from roboscope_kit.runtime.benchmark import shard_merge

    invocation = plan_merge(args)
    exit_code = EXIT_OK if shard_merge.main(invocation.argv) == 0 else EXIT_FAILED
    if exit_code == EXIT_OK:
        result = invocation.output_dir / "result.json"
        print(f"{PROG} merge {args.benchmark}/{args.suite}: merged into {result}")
    return exit_code


# ---------------------------------------------------------------------------------------------------------
# check


def plan_check(args: argparse.Namespace, now: datetime | None = None) -> Invocation:
    benchmark = BenchmarkName(args.benchmark)
    manifest = resolve_manifest(benchmark, args.runtime)
    output_dir = (
        _absolute(args.output_dir) if args.output_dir is not None
        else default_output_dir(benchmark, "self-test", now or datetime.now(), Path.cwd() / "roboscope-runs")
    )
    argv = [
        "--benchmark", benchmark.value, "--self-test",
        "--benchmark-manifest", str(manifest), "--output-dir", str(output_dir),
    ]
    return Invocation(argv, output_dir, manifest)


def command_check(args: argparse.Namespace) -> int:
    invocation = plan_check(args)
    # The runtime is often found through the registry, so say which one was checked.
    runtime = invocation.manifest.parent
    exit_code = run_runtime(invocation)
    if exit_code == EXIT_OK:
        print(
            f"{PROG} check {args.benchmark}: runtime {runtime} passed; report in "
            f"{invocation.output_dir / 'self-test.json'}"
        )
    else:
        print(
            f"{PROG} check {args.benchmark}: runtime {runtime} failed with exit code {exit_code}; the "
            f"traceback is in {invocation.output_dir / 'errors.jsonl'}",
            file=sys.stderr,
        )
    return exit_code


# ---------------------------------------------------------------------------------------------------------
# build


def install_dir_for(benchmark: BenchmarkName, given: Path | None) -> Path:
    return _absolute(given) if given is not None else roboscope_home() / benchmark.value


def unsupported_build_message(benchmark: BenchmarkName, install_dir: str) -> str:
    return (
        f"`{PROG} build` does not build {benchmark.value} yet. Build it from a clone:\n"
        f"  git clone {REPOSITORY_URL}\n"
        f"  KIT_PYTHON={sys.executable} bash RoboScope-Kit/benchmarks/{benchmark.value}/build-runtime.sh "
        f"{install_dir}"
    )


def relocate_hint(benchmark: BenchmarkName, install_dir: Path) -> str:
    """How to continue a build on another disk without downloading again what ``install_dir`` holds."""

    return (
        "To continue on a larger disk, move the directory there and link it back, then run the build again:\n"
        f"  mv {install_dir} <dir-on-larger-disk>\n"
        f"  ln -s <dir-on-larger-disk> {install_dir}\n"
        f"  {PROG} build {benchmark.value} {install_dir}"
    )


def check_disk(benchmark: BenchmarkName, install_dir: Path, required_gb: int) -> None:
    """Refuse a first build where the install directory's file system lacks ``required_gb`` free."""

    if (install_dir / MANIFEST_NAME).is_file():
        return  # Rebuilding an existing runtime reuses most of what it downloaded.
    probe = install_dir
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < required_gb * 10**9:
        raise UsageError(
            f"{probe} has {free / 10**9:.1f} GB free; building this runtime needs about {required_gb} GB. "
            f"Nothing was downloaded. Build on a larger disk with `{PROG} build {benchmark.value} <dir>`, or "
            "set ROBOSCOPE_HOME to a directory there to build every runtime under it"
            + (f".\n{relocate_hint(benchmark, install_dir)}" if install_dir.exists() else "")
        )


def build_builtin(benchmark: BenchmarkName, given: Path | None) -> int:
    """Install a built-in benchmark's runtime: copy what the package ships and register the directory.

    The simulator is in the package, so the runtime is the manifest and the files beside it: the reference
    checkpoint and an example Policy to run and edit. ``eval`` and ``check`` also run without this step, from
    the package's own copy.
    """

    install_dir = install_dir_for(benchmark, given)
    source = shipped_benchmark_dir(benchmark, MANIFEST_NAME)
    if source is None:
        raise UsageError(
            f"this roboscope-kit installation carries no {benchmark.value} benchmark; reinstall it"
        )
    print(f"{PROG} build {benchmark.value}: copying {source} to {install_dir}", file=sys.stderr)
    # A rebuild keeps an example Policy that is already there: the user may have edited it.
    kept = {policy.name for policy in install_dir.glob("*_policy.py")}
    shutil.copytree(
        source, install_dir, dirs_exist_ok=True,
        ignore=lambda directory, names: kept & set(names) if Path(directory) == source else (),
    )
    registry = register_runtime(benchmark, install_dir)
    print(f"{PROG} build {benchmark.value}: built {install_dir}; registered in {registry}")
    for policy in sorted(install_dir.glob("*_policy.py")):
        suites = " ".join(shipped_suites(benchmark))
        command = f"{PROG} eval {benchmark.value} {suites} --policy {policy}"
        print(f"{PROG} build {benchmark.value}: try `{command}`")
    return EXIT_OK


def registered_runtime_environment() -> dict[str, str]:
    """``ROBOSCOPE_RUNTIME_<BENCHMARK>`` for each registered runtime that is still there.

    A build script reads these to take what another benchmark's runtime already holds, as RoboInF takes the
    RoboTwin assets, instead of downloading it again.
    """

    return {
        f"ROBOSCOPE_RUNTIME_{name.upper()}": directory
        for name, directory in registered_runtimes().items()
        if (Path(directory) / MANIFEST_NAME).is_file()
    }


def command_build(args: argparse.Namespace, run: Callable[..., Any] = subprocess.run) -> int:
    benchmark = BenchmarkName(args.benchmark)
    if benchmark in BUILTIN_BENCHMARKS:
        return build_builtin(benchmark, args.install_dir)
    if benchmark not in BUILDABLE_BENCHMARKS:
        given = str(install_dir_for(benchmark, args.install_dir)) if args.install_dir else "<install-dir>"
        raise UsageError(unsupported_build_message(benchmark, given))
    install_dir = install_dir_for(benchmark, args.install_dir)
    script = build_script(benchmark)
<<<<<<< HEAD
    check_disk(benchmark, install_dir, BUILDABLE_BENCHMARKS[benchmark])
=======
    check_disk(install_dir, BUILDABLE_BENCHMARKS[benchmark])
>>>>>>> 6bc3f4970601d9455699f4935d917ad06af25853
    env = {
        **registered_runtime_environment(), **os.environ,
        "KIT_PYTHON": os.environ.get("KIT_PYTHON") or str(_absolute(sys.executable)),
    }
    print(f"{PROG} build {benchmark.value}: running {script} {install_dir}", file=sys.stderr)
    result = run(["bash", str(script), str(install_dir)], env=env, check=False)
    if result.returncode != 0:
        print(
            f"{PROG} build {benchmark.value}: the build script exited with {result.returncode}. Run the same "
            f"command again to continue: {install_dir} keeps the finished steps and downloads."
            + (f"\n{relocate_hint(benchmark, install_dir)}" if install_dir.exists() else ""),
            file=sys.stderr,
        )
        return EXIT_FAILED
    registry = register_runtime(benchmark, install_dir)
    print(f"{PROG} build {benchmark.value}: built {install_dir}; registered in {registry}")
    return EXIT_OK


# ---------------------------------------------------------------------------------------------------------
# Parser


def _benchmark_argument(parser: argparse.ArgumentParser, help_text: str, names: Sequence[str] = ()) -> None:
    choices = tuple(names) or tuple(item.value for item in BenchmarkName)
    parser.add_argument(
        "benchmark", choices=choices, metavar="BENCHMARK", help=f"{help_text}: {', '.join(choices)}",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog=PROG,
        description="Evaluate a Policy on RoboScope simulation benchmarks.",
        epilog=f"Documentation: {REPOSITORY_URL}/blob/main/packages/roboscope-kit/README.md",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    evaluate = commands.add_parser(
        "eval", help="evaluate a Policy on a benchmark suite",
        description="Evaluate a Policy on one benchmark suite. The runtime starts the Policy, drives the "
        "simulators, tunes concurrency and scores the results under --output-dir.",
    )
    _benchmark_argument(evaluate, "benchmark to evaluate")
    evaluate.add_argument("suite", metavar="SUITE", help="benchmark suite to evaluate")
    evaluate.add_argument(
        "--policy", required=True, metavar="COMMAND",
        help="Policy script, run with this Python; or the quoted command that starts the Policy, as typed in "
        "a terminal: 'NAME=VALUE /path/to/python policy.py --option'. It starts in the current directory",
    )
    evaluate.add_argument(
        "--checkpoint", type=Path, metavar="PATH",
        help="local checkpoint file or directory, passed to Policy.load(); required, except that toy "
        "defaults to the reference controller it ships",
    )
    evaluate.add_argument(
        "--runtime", type=Path, metavar="DIR",
        help="the benchmark's runtime directory, or its benchmark-manifest.json "
        "(default: the runtime `roboscope build` registered, then $ROBOSCOPE_HOME/<benchmark>)",
    )
    evaluate.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="new or empty run directory (default: ./roboscope-runs/<benchmark>-<suite>-<time>)",
    )
    evaluate.add_argument(
        "--episodes", type=int, metavar="N", help="positive episode count overriding the manifest default",
    )
    evaluate.add_argument(
        "--quick-test", action="store_true",
        help="run a short real evaluation with one Worker and one Server",
    )
    evaluate.add_argument(
        "--eval-mode", choices=EVAL_MODES,
        help="strict (default, protocol-faithful) or fast (opt-in throughput optimizations)",
    )
    evaluate.add_argument(
        "--concurrency", type=int, metavar="K", help="evaluate with K Workers instead of autotuning; "
        "requires --replicas",
    )
    evaluate.add_argument(
        "--replicas", type=int, metavar="G", help="evaluate with G Policy replicas instead of autotuning; "
        "requires --concurrency",
    )
    evaluate.add_argument(
        "--autotune-strategy", metavar="STRATEGY", help="K/g autotune strategy overriding the manifest's",
    )
    evaluate.add_argument(
        "--run-cache", choices=CACHE_MODES, help="use (default), refresh or off: reuse this host's earlier "
        "K/g search and task times",
    )
    evaluate.add_argument("--cuda-mps", action="store_true", help="run Policy replicas under CUDA MPS")
    evaluate.add_argument(
        "--profile", action="store_true", help="capture each Worker's first episode with Nsight Systems; "
        "needs --quick-test or --concurrency and --replicas",
    )
    evaluate.add_argument(
        "--shard-index", type=int, metavar="INDEX", help="run only shard INDEX of a cross-instance run",
    )
    evaluate.add_argument(
        "--shard-count", type=int, metavar="COUNT", help="total shard count (default: from the workload)",
    )
    evaluate.add_argument(
        "--shard-episodes", type=int, metavar="EPISODES", help="episode budget per derived shard",
    )
    evaluate.add_argument("--json", action="store_true", help="print the final summary as one JSON line")
    evaluate.set_defaults(handler=command_eval)

    check = commands.add_parser(
        "check", help="check a built benchmark runtime without loading a Policy",
        description="Run the benchmark's runtime checks (its self-test) without loading a Policy.",
    )
    _benchmark_argument(check, "benchmark to check")
    check.add_argument(
        "runtime", type=Path, nargs="?", metavar="RUNTIME",
        help="runtime directory or its benchmark-manifest.json (default: the registered runtime, then "
        "$ROBOSCOPE_HOME/<benchmark>)",
    )
    check.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="new or empty directory for the report (default: ./roboscope-runs/<benchmark>-self-test-<time>)",
    )
    check.set_defaults(handler=command_check)

    build = commands.add_parser(
        "build", help="build a benchmark's pinned simulator runtime",
        description="Build a benchmark's pinned simulator runtime with the build script shipped in this "
        "package, then register where it is installed. Supported: "
        + ", ".join(item.value for item in (*BUILDABLE_BENCHMARKS, *sorted(BUILTIN_BENCHMARKS))) + ".",
    )
    _benchmark_argument(build, "benchmark to build")
    build.add_argument(
        "install_dir", type=Path, nargs="?", metavar="INSTALL_DIR",
        help="directory to build into (default: $ROBOSCOPE_HOME/<benchmark>, with ROBOSCOPE_HOME defaulting "
        "to ~/.roboscope)",
    )
    build.set_defaults(handler=command_build)

    merge = commands.add_parser(
        "merge", help="merge the shards of a cross-instance evaluation",
        description="Check that the shard runs of one evaluation cover its workload exactly once and merge "
        "their records into one result.json.",
    )
    _benchmark_argument(merge, "benchmark the shards evaluated")
    merge.add_argument("suite", metavar="SUITE", help="suite the shards evaluated")
    merge.add_argument(
        "--shard-dir", type=Path, action="append", required=True, metavar="DIR",
        help="output directory of one shard run; repeat for every shard",
    )
    merge.add_argument(
        "--runtime", type=Path, metavar="DIR",
        help="runtime directory the shards used, or its benchmark-manifest.json (default: the runtime "
        "`roboscope build` registered, then $ROBOSCOPE_HOME/<benchmark>)",
    )
    merge.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="new or empty directory for the merged result.json "
        "(default: ./roboscope-runs/<benchmark>-<suite>-merged-<time>)",
    )
    merge.add_argument(
        "--episodes", type=int, metavar="N", help="episode count the shard runs used, if not the default",
    )
    merge.set_defaults(handler=command_merge)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in arguments
    command = next((item for item in arguments if not item.startswith("-")), None)
    try:
        args = build_parser().parse_args(arguments)
    except _ParseError as exc:
        hints = [
            f"{option} was removed: {replacement}" for option, replacement in REMOVED_OPTIONS.items()
            if command in ("eval", "merge")
            and any(item == option or item.startswith(f"{option}=") for item in arguments)
        ]
        message = "; ".join([str(exc), *hints])
        exc.parser.print_usage(sys.stderr)
        print(f"{exc.parser.prog}: error: {message}", file=sys.stderr)
        return _usage_failure(command, message, as_json)
    try:
        return args.handler(args)
    except UsageError as exc:
        print(f"{PROG} {args.command}: error: {exc}", file=sys.stderr)
        return _usage_failure(args.command, str(exc), as_json)


def _usage_failure(command: str | None, message: str, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"command": command, "exit_code": EXIT_USAGE, "error": message}, sort_keys=True))
    return EXIT_USAGE


__all__ = ["main"]
