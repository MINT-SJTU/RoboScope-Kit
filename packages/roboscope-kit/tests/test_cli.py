# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""The ``roboscope`` command: argument resolution, runtime argv, Policy contracts, build and exit codes."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from roboscope_kit import cli, licenses, mirrors
from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import cli as runtime_cli
from roboscope_kit.runtime.benchmark.orchestrator import aggregate_standard_results
from roboscope_kit.runtime.benchmark.schema import EvaluationRecord, WorkResult

NOW = datetime(2026, 11, 27, 9, 30, 5)
PYTHON = os.path.abspath(sys.executable)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Isolate ~/.roboscope and ROBOSCOPE_HOME, and run from an empty working directory."""

    which = cli.shutil.which
    monkeypatch.setattr(cli.shutil, "which",
                        lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else which(name))
    monkeypatch.setattr(
        cli,
        "configure_build_mirrors",
        lambda *args, **kwargs: mirrors.MirrorSelection({}, {}, ()),
    )
    monkeypatch.delenv("ROBOSCOPE_HOME", raising=False)
    monkeypatch.delenv("ROBOSCOPE_RUN_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.delenv("KIT_PYTHON", raising=False)
    work = tmp_path / "work"
    work.mkdir()
    (work / "p.py").write_text("")
    monkeypatch.chdir(work)
    return tmp_path


def _runtime(root: Path, benchmark: str = "libero", suites=("libero_10",)) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "benchmark-manifest.json").write_text(json.dumps({
        "schema_version": 3,
        "supported_benchmarks": [benchmark],
        "supported_suites": {benchmark: list(suites)},
        "protocol_versions": {benchmark: f"{benchmark}-v1"},
        "runtime": {"python": sys.executable, "benchmark_root": str(root), "config_path": str(root)},
        "defaults": {},
        "benchmark_protocols": {},
    }))
    return root


def _parse(*argv: str):
    return cli.build_parser().parse_args(list(argv))


def _flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_eval_argv_forwards_every_option_under_its_runtime_name(home):
    runtime = _runtime(home / "sim" / "libero")
    args = _parse(
        "eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "ckpt",
        "--runtime", str(runtime), "--output-dir", "out", "--episodes", "5", "--eval-mode", "fast",
        "--concurrency", "2", "--replicas", "1", "--run-cache", "off", "--cuda-mps", "--profile",
        "--shard-index", "1", "--shard-count", "2", "--shard-episodes", "50",
    )
    invocation = cli.plan_eval(args, NOW)
    argv = invocation.argv
    assert argv[:2] == ["--benchmark", "libero"] and _flag(argv, "--suite") == "libero_10"
    assert _flag(argv, "--benchmark-manifest") == str(runtime / "benchmark-manifest.json")
    assert _flag(argv, "--output-dir") == str(Path.cwd() / "out") == str(invocation.output_dir)
    assert _flag(argv, "--checkpoint-source") == str(Path.cwd() / "ckpt")
    assert json.loads(Path(_flag(argv, "--policy-config")).read_text())["command"] == [
        PYTHON, str(Path.cwd() / "p.py")]
    for name, value in (("--episodes", "5"), ("--eval-mode", "fast"), ("--concurrency", "2"),
                        ("--replicas", "1"), ("--run-cache", "off"), ("--shard-index", "1"),
                        ("--shard-count", "2"), ("--shard-episodes", "50")):
        assert _flag(argv, name) == value
    assert {"--cuda-mps", "--profile"} <= set(argv) and "--quick-test" not in argv
    # The assembled list is exactly what the runtime parser accepts.
    parsed = runtime_cli.parse_args(argv)
    assert (parsed.benchmark, parsed.suite, parsed.episodes) == ("libero", "libero_10", 5)
    assert parsed.cuda_mps


def test_eval_leaves_runtime_defaults_to_the_runtime(home):
    _runtime(home / "sim")
    args = _parse("eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/ckpt",
                  "--runtime", str(home / "sim" / "benchmark-manifest.json"))
    argv = cli.plan_eval(args, NOW).argv
    for name in ("--episodes", "--eval-mode", "--run-cache", "--concurrency", "--shard-index"):
        assert name not in argv
    parsed = runtime_cli.parse_args(argv)
    assert parsed.eval_mode == "strict" and parsed.run_cache == "use"


def test_eval_autotune_clears_earlier_fixed_concurrency_and_last_flag_wins(home):
    from roboscope_kit import hosts

    runtime = _runtime(home / "sim")
    base = [
        "eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/ckpt",
        "--runtime", str(runtime),
    ]

    # Standalone --autotune omits fixed K/g from runtime and multi-host forwarded args.
    standalone = _parse(*base, "--autotune")
    assert standalone.concurrency is None and standalone.replicas is None
    argv = cli.plan_eval(standalone, NOW).argv
    assert "--concurrency" not in argv and "--replicas" not in argv and "--autotune" not in argv
    assert runtime_cli.parse_args(argv).concurrency is None

    # Trailing --autotune overrides earlier --concurrency/--replicas (e.g., wrapper defaults).
    overridden = _parse(*base, "--concurrency", "1", "--replicas", "1", "--autotune",
                        "--autotune-strategy", "two-phase")
    assert overridden.concurrency is None and overridden.replicas is None
    argv = cli.plan_eval(overridden, NOW).argv
    assert "--concurrency" not in argv and "--replicas" not in argv
    assert _flag(argv, "--autotune-strategy") == "two-phase"
    forwarded = hosts.forwarded_options(overridden)
    assert not ({"--concurrency", "--replicas", "--autotune"} & set(forwarded))
    assert _flag(forwarded, "--autotune-strategy") == "two-phase"

    # Fixed --concurrency/--replicas after --autotune win.
    fixed_after = _parse(*base, "--autotune", "--concurrency", "4", "--replicas", "1")
    assert (fixed_after.concurrency, fixed_after.replicas) == (4, 1)
    argv = cli.plan_eval(fixed_after, NOW).argv
    assert _flag(argv, "--concurrency") == "4" and _flag(argv, "--replicas") == "1"
    forwarded = hosts.forwarded_options(fixed_after)
    assert _flag(forwarded, "--concurrency") == "4" and _flag(forwarded, "--replicas") == "1"
    assert "--autotune" not in forwarded

    # Partial --concurrency after --autotune still fails validation.
    partial = _parse(*base, "--autotune", "--concurrency", "4")
    with pytest.raises(cli.UsageError, match="--concurrency and --replicas must be given together"):
        cli.dry_run_report(partial, cli.plan_evals(partial, NOW))


def test_default_output_directory_is_new_and_names_the_run(home):
    _runtime(home / "sim")
    base = ["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/ckpt",
            "--runtime", str(home / "sim")]
    first = cli.plan_eval(_parse(*base), NOW).output_dir
    assert first == Path.cwd() / "roboscope-runs" / "libero-libero_10-20261127-093005"
    first.mkdir(parents=True)
    assert cli.plan_eval(_parse(*base), NOW).output_dir.name == "libero-libero_10-20261127-093005-2"
    quick = cli.plan_eval(_parse(*base, "--quick-test"), NOW).output_dir
    assert quick.name == "libero-libero_10-quick-20261127-093005"


def test_manifest_comes_from_the_registry_then_roboscope_home(home, monkeypatch):
    args = _parse("eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/ckpt")
    with pytest.raises(cli.UsageError, match="roboscope build libero"):
        cli.plan_eval(args, NOW)
    monkeypatch.setenv("ROBOSCOPE_HOME", str(home / "rh"))
    _runtime(home / "rh" / "benchmarks" / "libero")
    assert _flag(cli.plan_eval(args, NOW).argv, "--benchmark-manifest") == str(
        home / "rh" / "benchmarks" / "libero" / "benchmark-manifest.json")
    registered = _runtime(home / "data" / "libero-runtime")
    cli.register_runtime(BenchmarkName.LIBERO, registered)
    assert _flag(cli.plan_eval(args, NOW).argv, "--benchmark-manifest") == str(
        registered / "benchmark-manifest.json")
    stored = json.loads((home / "rh" / "runtimes.json").read_text())
    assert stored == {"schema_version": 1, "runtimes": {"libero": str(registered)}}


def test_run_cache_lives_under_roboscope_home(home, monkeypatch):
    from roboscope_kit.runtime.benchmark import run_cache

    assert run_cache.cache_root() == home / "user" / ".roboscope" / "cache" / "run-cache"
    monkeypatch.setenv("ROBOSCOPE_HOME", str(home / "rh"))
    assert run_cache.cache_root() == home / "rh" / "cache" / "run-cache"
    monkeypatch.setenv("ROBOSCOPE_RUN_CACHE_DIR", str(home / "explicit-cache"))
    assert run_cache.cache_root() == home / "explicit-cache"


def test_missing_manifest_is_a_usage_error(home, capsys):
    code = cli.main(["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/c",
                     "--runtime", str(home / "nowhere")])
    assert code == cli.EXIT_USAGE
    assert "benchmark manifest not found" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("quick_test", "concurrency", "all_profiles"),
    [(False, None, True), (True, None, False), (False, 2, False)],
)
def test_runtime_cli_prepares_assets_before_running(
    tmp_path, monkeypatch, quick_test, concurrency, all_profiles,
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.touch()
    request = object()
    monkeypatch.setattr(runtime_cli, "_run_request", lambda *args: request)
    calls = []

    class StopAfterPreparation(Exception):
        pass

    class Factory:
        def prepare_runtime(self, received, manifest, *, all_suite_profiles):
            calls.append((received, manifest, all_suite_profiles))
            raise StopAfterPreparation

    args = SimpleNamespace(
        checkpoint_source=checkpoint, output_dir=tmp_path / "out",
        quick_test=quick_test, concurrency=concurrency,
    )
    manifest = object()
    plan = SimpleNamespace(
        evaluation_config=None, policy=None, benchmark_spec=None,
        gpu_devices=(), shard_kwargs={},
    )
    with pytest.raises(StopAfterPreparation):
        runtime_cli._run_evaluation(args, BenchmarkName.TOY, manifest, Factory(), plan, None)
    assert calls == [(request, manifest, all_profiles)]


def test_rlbench_build_pins_mesa_and_documents_condarc():
    script = Path(__file__).resolve().parents[3] / "benchmarks/rlbench/build-runtime.sh"
    source = script.read_text(encoding="utf-8")
    assert "XVFB_CONDA_SPEC=(xorg-xvfb-server=21.1.26 mesalib=26.3.1)" in source
    assert "Set CONDARC" in source


def _policy(args, benchmark=BenchmarkName.LIBERO, **kwargs) -> dict:
    return json.loads(cli.policy_from_args(args, benchmark, **kwargs).read_text())


def _policy_args(policy: str, *extra: str, benchmark: str = "libero", suite: str = "libero_10"):
    return _parse("eval", benchmark, suite, "--policy", policy, "--checkpoint", "/ckpt", *extra)


def _program(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    path.chmod(0o755)
    return str(path)


def test_policy_script_runs_with_this_python_in_the_current_directory(home):
    script = Path(_program(home / "agent" / "my_policy.py"))
    args = _policy_args(str(script))
    path = cli.policy_from_args(args, BenchmarkName.LIBERO)
    text = path.read_text()
    assert json.loads(text) == {"schema_version": 2, "command": [PYTHON, str(script)], "cwd": str(Path.cwd())}
    assert path == home / "user" / ".roboscope" / "cache" / "policy-configs" / (
        hashlib.sha256(text.encode()).hexdigest() + ".json")
    assert cli.policy_from_args(args, BenchmarkName.LIBERO) == path  # same input, same file
    _runtime(home / "sim")
    invocation = cli.plan_eval(_policy_args(str(script), "--runtime", str(home / "sim")), NOW)
    assert _flag(invocation.argv, "--policy-config") == str(path)
    assert not str(path).startswith(str(invocation.output_dir))


def test_policy_is_read_like_a_terminal_command(home, monkeypatch):
    python = _program(home / "env" / "bin" / "python")
    server = _program(home / "bin" / "serve")
    _program(Path.cwd() / "p.py")
    script = str(Path.cwd() / "p.py")
    spaced = _program(home / "my agent" / "policy.py")
    monkeypatch.setenv("PATH", str(home / "bin"))
    for text, command in (
        ("p.py", [PYTHON, script]),
        ("p.py --port 1 --name 'a b'", [PYTHON, script, "--port", "1", "--name", "a b"]),
        (spaced, [PYTHON, spaced]),
        (f"{python} p.py --x=1", [python, script, "--x=1"]),
        (f"A=1 B='x y' {python} {script}", ["/usr/bin/env", "A=1", "B=x y", python, script]),
        ("A=1 p.py", ["/usr/bin/env", "A=1", PYTHON, script]),
        (f"{python} -u p.py", [python, "-u", script]),
        (f"{python} -W ignore -X dev -OO p.py -m x",
         [python, "-W", "ignore", "-X", "dev", "-OO", script, "-m", "x"]),
        (f"p.py {'x' * 300}", [PYTHON, script, "x" * 300]),
        (f"{python} -- p.py", [python, "--", script]),
        (f"env A=1 {python} p.py", ["/usr/bin/env", "A=1", python, script]),
        (f"/usr/bin/env {python} p.py", [python, script]),
        (f"{python} -uc 'import p' p.py", [python, "-uc", "import p", "p.py"]),
        (f"{python} -c'import p' none.py", [python, "-cimport p", "none.py"]),
        (f"{python} -magent.serve none.py", [python, "-magent.serve", "none.py"]),
        (f"{python} - none.py", [python, "-", "none.py"]),
        (f"{python} -Xtracemalloc -Wonce -uW ignore p.py",
         [python, "-Xtracemalloc", "-Wonce", "-uW", "ignore", script]),
        (f"{python} --check-hash-based-pycs default p.py",
         [python, "--check-hash-based-pycs", "default", script]),
        (f"{python} -m agent.serve", [python, "-m", "agent.serve"]),
        ("serve --config c.json", [server, "--config", "c.json"]),
    ):
        config = _policy(_policy_args(text), imports_kit=lambda python, assignments: True)
        assert config["command"] == command, text
        assert config["cwd"] == str(Path.cwd())


def test_policy_paths_may_hold_spaces_equal_signs_and_the_home_directory(home, monkeypatch):
    monkeypatch.setenv("HOME", str(home / "me"))
    spaced = _program(home / "me" / "my dir" / "p.py")
    plain = _program(home / "me" / "p.py")
    odd = _program(Path.cwd() / "a=b.py")
    for text, command in (
        ("~/my dir/p.py", [PYTHON, spaced]),
        (f"{PYTHON} '~/my dir/p.py'", [PYTHON, spaced]),
        ("~/p.py --x", [PYTHON, plain, "--x"]),
        (f"{PYTHON} -u ~/p.py", [PYTHON, "-u", plain]),
        ("a=b.py", [PYTHON, odd]),
    ):
        assert _policy(_policy_args(text))["command"] == command, text


def test_policy_python_without_the_kit_gets_it_injected(home, monkeypatch):
    other = _program(home / "env" / "bin" / "python")
    script = _program(home / "my_policy.py")
    server = _program(home / "bin" / "serve")
    monkeypatch.setenv("PYTHONPATH", "/existing")
    seen = []
    without = {"imports_kit": lambda python, assignments: seen.append((python, assignments)) or False,
               "kit_root": lambda: Path("/kit-root")}
    config = _policy(_policy_args(f"A=1 {other} {script}"), **without)
    assert seen == [(other, ["A=1"])]
    assert config["command"] == [
        "/usr/bin/env", "PYTHONPATH=/kit-root:/existing", "A=1", other, script]
    own = _policy(_policy_args(f"A=1 PYTHONPATH=/mine {other} {script}"), **without)
    assert own["command"] == ["/usr/bin/env", "PYTHONPATH=/kit-root:/mine", "A=1", other, script]
    program = _policy(_policy_args(server), **without)
    assert program["command"] == [server] and len(seen) == 2
    env = _policy(_policy_args(f"env A=1 {other} {script}"), **without)
    assert env["command"] == ["/usr/bin/env", "PYTHONPATH=/kit-root:/existing", "A=1", other, script]


def test_the_kit_is_looked_for_under_the_policy_environment(home, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    python = home / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\n[ "$PYTHONPATH" = /kit ]\n')
    python.chmod(0o755)
    assert cli.python_imports_kit(str(python), ["PYTHONPATH=/kit"])
    assert not cli.python_imports_kit(str(python))


@pytest.mark.parametrize("policy, message", [
    ("none.py", "none.py was not found in"),
    ("python none.py", "none.py was not found in"),
    ("python -u none.py", "none.py was not found in"),
    ("/nowhere/p.py", "/nowhere/p.py was not found\n"),
    ("env A=1", "names no Policy"),
    ("~nobody-here/p.py", "~nobody-here/p.py was not found"),
    ("/nowhere/python p.py", "/nowhere/python was not found"),
    ("A=1", "names no Policy"),
    ("", "names no Policy"),
    ("python 'p.py", "is not a command"),
    ("x.json", "not x.json"),
    ("X.JSON", "not X.JSON"),
])
def test_policy_mistakes_are_explained(home, capsys, monkeypatch, policy, message):
    _runtime(home / "sim")
    (home / "bin").mkdir()
    (home / "bin" / "python").symlink_to(PYTHON)
    monkeypatch.setenv("PATH", f"{home / 'bin'}{os.pathsep}{os.environ['PATH']}")
    code = cli.main(["eval", "libero", "libero_10", "--checkpoint", "/c", "--policy", policy,
                     "--runtime", str(home / "sim")])
    assert code == cli.EXIT_USAGE
    assert message in capsys.readouterr().err


REMOVED_OPTIONS = {
    "--policy-config": "put its command in --policy",
    "--policy-python": 'name it in --policy "/path/to/python policy.py"',
    "--policy-cwd": "run roboscope in that directory",
    "--checkpoint-source": "it is now --checkpoint",
    "--benchmark-manifest": "it is now --runtime",
}


@pytest.mark.parametrize("option", REMOVED_OPTIONS)
def test_an_option_of_an_earlier_version_is_refused_with_what_replaces_it(home, capsys, option):
    hint = f"{option} was removed: {REMOVED_OPTIONS[option]}"
    for given in ([option, "x"], [f"{option}=x"]):
        # Beside the new options, and alone, where argparse misses --policy first.
        for words in (["--checkpoint", "/c", "--policy", "p.py", *given], given):
            assert cli.main(["eval", "libero", "libero_10", *words]) == cli.EXIT_USAGE
            assert hint in capsys.readouterr().err
    assert cli.main(["eval", "libero", "libero_10", option, "x", "--json"]) == cli.EXIT_USAGE
    assert hint in json.loads(capsys.readouterr().out)["error"]
    for words in (["eval", "libero", "libero_10", "--nonsense"], ["check", "libero", option, "x"]):
        assert cli.main(words) == cli.EXIT_USAGE
        assert "was removed" not in capsys.readouterr().err


# The process each example's roboscope-policy.json described before --policy took a command: (command, cwd).
EXAMPLE_POLICIES = {
    "maniskill/octo-policy": (
        ["/path/to/octo-policy-runtime/env/bin/python",
         "/path/to/RoboScope-Kit/examples/maniskill/octo_policy.py"],
        "/path/to/RoboScope-Kit/examples/maniskill",
    ),
    "maniskill": (
        ["/path/to/maniskill-runtime/env/bin/python",
         "/path/to/RoboScope-Kit/examples/maniskill/ppo_policy.py"],
        "/path/to/RoboScope-Kit/examples/maniskill",
    ),
    "openvla": (
        ["/absolute/openvla-policy/env/bin/python",
         "/absolute/RoboScope-Kit/examples/openvla/openvla_policy.py"],
        "/absolute/RoboScope-Kit/examples/openvla",
    ),
    "peract": (
        ["/usr/bin/env",
         "PYTHONPATH=/path/to/RoboScope-Kit/packages/roboscope-kit/src",
         "PERACT_ROOT=/sim/rlbench/src/peract",
         "COPPELIASIM_ROOT=/sim/rlbench/coppeliasim",
         "LD_LIBRARY_PATH=/sim/rlbench/coppeliasim",
         "/sim/rlbench/env/bin/python",
         "/path/to/RoboScope-Kit/examples/peract/peract_policy.py"],
        "/path/to/RoboScope-Kit/examples/peract",
    ),
    "robocasa365_diffusion": (
        ["/sim/robocasa365-policy/env/bin/python",
         "/path/to/RoboScope-Kit/examples/robocasa365_diffusion/policy.py"],
        "/path/to/RoboScope-Kit/examples/robocasa365_diffusion",
    ),
    "robomimic": (
        ["/usr/bin/env",
         "PYTHONPATH=/path/to/RoboScope-Kit/packages/roboscope-kit/src",
         "/sim/robomimic/env/bin/python",
         "/path/to/RoboScope-Kit/examples/robomimic/robomimic_policy.py"],
        "/path/to/RoboScope-Kit/examples/robomimic",
    ),
    "rt1": (
        ["/usr/bin/env",
         "PYTHONPATH=/path/to/RoboScope-Kit/packages/roboscope-kit/src",
         "ROBOSCOPE_RT1_TF_MEMORY_MB=3072",
         "TF_CPP_MIN_LOG_LEVEL=2",
         "/sim/simpler-env/env/bin/python",
         "/path/to/RoboScope-Kit/examples/rt1/rt1_policy.py"],
        "/path/to/RoboScope-Kit/examples/rt1",
    ),
    "starvla/simpler_env": (
        ["/path/to/envs/starVLA/bin/python",
         "/path/to/RoboScope-Kit/examples/starvla/starvla_simpler_policy.py"],
        "/path/to/starVLA",
    ),
    "starvla/libero": (
        ["/path/to/envs/starVLA/bin/python",
         "/path/to/RoboScope-Kit/examples/starvla/starvla_libero_policy.py"],
        "/path/to/starVLA",
    ),
    "starvla": (
        ["/path/to/envs/starVLA/bin/python",
         "/path/to/RoboScope-Kit/examples/starvla/starvla_policy.py"],
        "/path/to/starVLA",
    ),
    "xpolicylab": (
        ["/sim/robodojo/miniforge/envs/simate-beta-eval/bin/python",
         "/path/to/RoboScope-Kit/examples/xpolicylab/xpolicylab_policy.py",
         "--policy",
         "Simate_beta"],
        "/sim/robodojo/RoboDojo",
    ),
    "xvla": (
        ["/path/to/envs/xvla/bin/python",
         "/path/to/RoboScope-Kit/examples/xvla/xvla_demo_policy.py"],
        "/path/to/RoboScope-Kit/examples/xvla/X-VLA",
    ),
}


@pytest.mark.parametrize("name", EXAMPLE_POLICIES)
def test_every_example_policy_is_one_terminal_command(home, monkeypatch, name):
    """``--policy`` hands the runtime exactly the process the example's JSON described."""

    command, cwd = EXAMPLE_POLICIES[name]
    command = [re.sub(r"(^|=)/", rf"\1{home}/", item) for item in command]
    words = command[1:] if command[0].endswith("/usr/bin/env") else command
    for word in words:
        if "=" not in word and word.startswith(str(home)):
            _program(Path(word))
    Path(f"{home}{cwd}").mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(f"{home}{cwd}")
    config = _policy(_policy_args(" ".join(words)), imports_kit=lambda python, assignments: True)
    env = ["/usr/bin/env"] if len(words) < len(command) else []
    assert config == {"schema_version": 2, "command": [*env, *words], "cwd": f"{home}{cwd}"}


CAMERAS = {"cameras": [{"feature": "images.primary", "camera_name": "corner2"}]}


def _metaworld(policy: str) -> dict | None:
    args = _policy_args(policy, benchmark="metaworld", suite="mt50")
    return _policy(args, BenchmarkName.METAWORLD).get("benchmark_config")


def test_benchmark_config_is_read_beside_the_policy_script(home, capsys):
    assert _metaworld("p.py") is None and capsys.readouterr().err == ""
    beside = Path("benchmark-config.json")
    beside.write_text(json.dumps({"metaworld": CAMERAS}))
    for policy in ("p.py", "A=1 p.py --x", "env --unset=A python3 p.py", f"{PYTHON} -u p.py"):
        assert _metaworld(policy) == {"metaworld": CAMERAS}
    assert f"metaworld settings from {Path.cwd() / beside}" in capsys.readouterr().err
    assert "benchmark_config" not in _policy(_policy_args("p.py")) and capsys.readouterr().err == ""
    # Not a Policy script: a module's argument, and a file the command does not name.
    assert _metaworld(f"{PYTHON} -m package --config p.py") is None
    assert _metaworld("bash -c 'exec python p.py'") is None
    assert _metaworld(f"{PYTHON} -c 'print(1)' p.py") is None
    assert _metaworld(f"{PYTHON} -uc 'print(1)' p.py") is None
    assert _metaworld(f"{PYTHON} -mpackage --config p.py") is None
    assert _metaworld(f"{PYTHON} -Xtracemalloc p.py") == {"metaworld": CAMERAS}
    beside.write_text('{"metaworld": null}')
    assert _metaworld("p.py") is None


def test_benchmark_config_is_found_beside_a_linked_script(home):
    policy = home / "policy"
    policy.mkdir()
    (policy / "policy.py").write_text("")
    (policy / "benchmark-config.json").write_text(json.dumps({"metaworld": CAMERAS}))
    Path("linked.py").symlink_to(policy / "policy.py")
    assert _metaworld("linked.py") == {"metaworld": CAMERAS}
    Path("benchmark-config.json").write_text("{}")
    assert _metaworld("linked.py") is None


@pytest.mark.parametrize("content, message", [
    ("{", "is not readable JSON"), ("[]", "one JSON object per benchmark"),
    ('{"Metaworld": {}}', "names Metaworld"), ('{"metaworld": []}', "must be a JSON object"),
    ('{"metaworld": {}, "roboinf": {}}', "names roboinf, but only metaworld reads settings from it"),
])
def test_a_wrong_benchmark_config_is_a_usage_error(home, content, message):
    Path("benchmark-config.json").write_text(content)
    with pytest.raises(cli.UsageError, match=f"benchmark-config.json.* {message}|json: .*{message}"):
        _metaworld("p.py")


def test_starvla_keeps_the_metaworld_camera_its_checkpoint_was_trained_on():
    starvla = Path(__file__).resolve().parents[3] / "examples" / "starvla"
    config = cli.benchmark_config_beside([sys.executable, str(starvla / "starvla_policy.py")],
                                         BenchmarkName.METAWORLD)
    assert config == {"metaworld": {"cameras": [{
        "feature": "images.primary", "camera_name": "corner2", "render_width": 480, "render_height": 480,
        "camera_position": None, "rotation_deg": 180, "center_crop_ratio": 0.6666666666666667,
        "output_width": 224, "output_height": 224,
    }]}}


def test_unknown_suite_is_refused_before_the_runtime_lookup(home, capsys):
    code = cli.main(["eval", "libero", "libero_99", "--policy", "p.py", "--checkpoint", "/c"])
    assert code == cli.EXIT_USAGE
    error = capsys.readouterr().err
    assert "libero has no suite 'libero_99'; its suites are libero_spatial, libero_object" in error
    assert "registered" not in error


@pytest.mark.parametrize("argv, message", [
    (["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/c"],
     "no libero runtime is registered"),
    (["eval", "libero", "libero_10", "--json"], "--policy"),
    (["eval", "libero", "libero_10", "--policy", "p.py", "--json"], "--checkpoint PATH"),
])
def test_startup_errors_are_one_json_line_with_json(home, capsys, argv, message):
    code = cli.main([*argv, "--json"] if "--json" not in argv else argv)
    assert code == cli.EXIT_USAGE
    summary = json.loads(capsys.readouterr().out)
    assert summary["command"] == "eval" and summary["exit_code"] == cli.EXIT_USAGE
    assert message in summary["error"]


def test_check_argv_runs_the_self_test(home):
    runtime = _runtime(home / "sim")
    invocation = cli.plan_check(_parse("check", "libero", str(runtime), "--output-dir", "report"), NOW)
    assert invocation.argv == [
        "--benchmark", "libero", "--self-test",
        "--benchmark-manifest", str(runtime / "benchmark-manifest.json"),
        "--output-dir", str(Path.cwd() / "report"),
    ]
    assert runtime_cli.parse_args(invocation.argv).self_test
    default = cli.plan_check(_parse("check", "libero", str(runtime)), NOW).output_dir
    assert default.name == "libero-self-test-20261127-093005"


def _fake_runtime(monkeypatch, result: dict | None, code: int = 0, seen: list | None = None):
    def main(argv):
        if seen is not None:
            seen.append(argv)
        output = Path(argv[argv.index("--output-dir") + 1])
        output.mkdir(parents=True, exist_ok=True)
        if result is not None:
            (output / "result.json").write_text(json.dumps(result))
        return code

    monkeypatch.setattr(runtime_cli, "main", main)


def test_eval_prints_one_summary_line(home, monkeypatch, capsys):
    _runtime(home / "sim")
    script = home / "p.py"
    script.write_text("")
    seen = []
    _fake_runtime(monkeypatch, {"result": {"episodes": 10, "successes": 7, "success_rate": 0.7},
                                "phase_timings": {"evaluation_s": 42.0}}, seen=seen)
    code = cli.main(["eval", "libero", "libero_10", "--policy", str(script), "--checkpoint", "/c",
                     "--runtime", str(home / "sim"), "--output-dir", "out"])
    assert code == cli.EXIT_OK
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    assert "libero/libero_10: 7/10 episodes succeeded (70.0%), evaluation 42 s" in out[0]
    config = json.loads(Path(_flag(seen[0], "--policy-config")).read_text())
    assert config["command"] == [PYTHON, str(script)]


@pytest.mark.parametrize("as_json", [False, True])
def test_eval_reports_only_success_scored_episodes_in_the_denominator(home, monkeypatch, capsys, as_json):
    suite = "official_ppo_state_v1"
    runtime = _runtime(home / "sim", "maniskill", (suite,))
    result = _maniskill_result((True, False), return_count=1)
    _fake_runtime(monkeypatch, result)
    argv = ["eval", "maniskill", suite, "--policy", "p.py", "--checkpoint", "ckpt",
            "--runtime", str(runtime), "--output-dir", "out"]
    assert cli.main([*argv, "--json"] if as_json else argv) == cli.EXIT_OK
    output = capsys.readouterr().out
    if as_json:
        summary = json.loads(output)
        assert summary["episodes"] == 3
        assert summary["success_evaluated_episodes"] == 2
        assert summary["return_evaluated_episodes"] == 1
        assert summary["success_rate"] == 0.5
    else:
        assert "1/2 success-scored episodes succeeded (50.0%); 1 return-only episode" in output


def _maniskill_result(successes: tuple[bool, ...], *, return_count: int) -> dict:
    records = tuple(
        EvaluationRecord(str(i), success, 1, 0.1, {"success_metric": metric})
        for i, (success, metric) in enumerate(
            [(success, "success_once") for success in successes] + [(False, "return")] * return_count
        )
    )
    return {"result": aggregate_standard_results([WorkResult("item", "group", 0, records)], len(records))}


def test_eval_json_summary_and_failure_exit_code(home, monkeypatch, capsys):
    _runtime(home / "sim")
    _fake_runtime(monkeypatch, None, code=1)
    code = cli.main(["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/c",
                     "--runtime", str(home / "sim"), "--output-dir", "out", "--json"])
    assert code == cli.EXIT_FAILED
    summary = json.loads(capsys.readouterr().out)
    assert summary["exit_code"] == 1 and summary["output_dir"] == str(Path.cwd() / "out")
    assert "episodes" not in summary and summary.get("error") is None


SUITES = ("libero_spatial", "libero_goal")


def _eval_suites(home, *options: str) -> list[str]:
    _runtime(home / "sim", suites=SUITES)
    (home / "ckpt").touch()
    return ["eval", "libero", *SUITES, "--policy", "p.py", "--checkpoint", str(home / "ckpt"),
            "--runtime", str(home / "sim"), "--output-dir", "out", *options]


def _fake_suites(monkeypatch, outcomes):
    """Replace the runtime's evaluation; ``outcomes`` gives each suite's exit code, result or exception."""

    ran = []

    def main(argv):
        suite = _flag(argv, "--suite")
        ran.append(suite)
        outcome = outcomes.get(suite, {"result": {"episodes": 10, "successes": 7, "success_rate": 0.7}})
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, int):
            return outcome
        output = Path(_flag(argv, "--output-dir"))
        output.mkdir(parents=True)
        (output / "result.json").write_text(json.dumps(outcome))
        return 0

    monkeypatch.setattr(runtime_cli, "main", main)
    return ran


@pytest.mark.parametrize("words, suites", [
    ("libero --policy p.py --checkpoint c libero_10", ["libero_10"]),
    ("--policy p.py --checkpoint c libero libero_10", ["libero_10"]),
    ("libero libero_10 --policy p.py --checkpoint c", ["libero_10"]),
    ("--policy p.py libero --checkpoint c libero_10 --json", ["libero_10"]),
    ("libero --policy p.py --checkpoint c -- libero_10", ["libero_10"]),
    ("libero b a --policy p.py --checkpoint c", ["b", "a"]),
    ("libero b --policy p.py a --checkpoint c d", ["b", "a", "d"]),
    ("libero --policy p.py b --checkpoint c a", ["b", "a"]),
    ("libero --policy p.py --checkpoint c", []),
])
def test_suites_and_options_mix_in_any_order(words, suites):
    args = _parse("eval", *words.split())
    assert (args.benchmark, args.suites, args.policy) == ("libero", suites, "p.py")


@pytest.mark.parametrize("words", [
    "eval libero libero_10 --policy p.py --checkpoint c --bogus x", "check libero runtime extra",
    "merge libero libero_10 libero_goal --shard-dir s",
])
def test_unknown_arguments_are_still_refused(home, capsys, words):
    assert cli.main(words.split()) == cli.EXIT_USAGE
    assert "unrecognized arguments: " in capsys.readouterr().err


@pytest.mark.parametrize("command, rest", [
    ("eval", ["libero"]), ("eval", ["libero", "libero_goal", "libero_10"]),
    ("merge", ["libero", "libero_10", "--shard-dir", "s"]),
])
@pytest.mark.parametrize("given", [["--checkpoint-source", "/c"], ["--benchmark-manifest=/m"]])
@pytest.mark.parametrize("after", [[], ["libero_goal"], ["libero_goal", "libero_10"]])
@pytest.mark.parametrize("required", [[], ["--policy", "p.py", "--checkpoint", "/c"]])
def test_a_removed_option_is_explained_wherever_suites_stand(
    home, capsys, command, rest, given, after, required,
):
    """Suites after the option, even where argparse could take its value for one, do not hide the hint."""

    required = required if command == "eval" else []
    for argv in ([command, *rest, *given, *after, *required], [command, *given, *rest, *after, *required],
                 [command, *rest, *required, *given, *after, "--json"]):
        assert cli.main(argv) == cli.EXIT_USAGE, argv
        captured = capsys.readouterr()
        option = given[0].partition("=")[0]
        assert f"{option} was removed: it is now --" in captured.err
        if "--json" in argv:
            assert f"{option} was removed" in json.loads(captured.out)["error"]


@pytest.mark.parametrize("benchmark, suites", [
    ("libero", ["libero_spatial", "libero_object", "libero_goal", "libero_10"]),
    ("robocasa365", ["target50"]), ("robodojo", ["arx_x5", "arx_x5_randomized"]),
    ("robotwin", ["demo_clean", "demo_randomized"]), ("metaworld", ["mt50"]),
    ("calvin", None), ("simpler_env", None), ("maniskill", None),
])
def test_default_suites(home, capsys, benchmark, suites):
    runtime = _runtime(home / "sim", benchmark, cli.shipped_suites(BenchmarkName(benchmark)))
    args = _parse("eval", benchmark, "--policy", "p.py", "--checkpoint", "c", "--runtime", str(runtime))
    if suites is None:
        with pytest.raises(cli.UsageError, match=f"{benchmark} has no default suite; give one or more of "):
            cli.plan_evals(args, NOW)
        return
    plan = cli.plan_evals(args, NOW)
    assert list(plan.runs) == suites
    notice = f"roboscope eval {benchmark}: no suite given, running {' '.join(suites)}\n"
    assert capsys.readouterr().err == notice
    root = Path.cwd() / "roboscope-runs"
    if len(suites) == 1:  # like naming that suite
        assert plan.output_dir == root / f"{benchmark}-{suites[0]}-20261127-093005"
        assert plan.runs[suites[0]].output_dir == plan.output_dir
    else:
        assert plan.output_dir == root / f"{benchmark}-20261127-093005"
        assert all(run.output_dir == plan.output_dir / suite for suite, run in plan.runs.items())


def test_unknown_and_repeated_suites_are_all_named(home, capsys):
    code = cli.main(["eval", "libero", "libero_1", "libero_goal", "x", "libero_goal", "--policy", "p.py",
                     "--checkpoint", "c", "--runtime", str(home)])
    assert code == cli.EXIT_USAGE
    error = capsys.readouterr().err
    for text in ("no suite 'libero_1'", "no suite 'x'", "suite 'libero_goal' is given more than once"):
        assert text in error


def test_several_suites_print_a_line_each_and_a_total(home, monkeypatch, capsys):
    ran = _fake_suites(monkeypatch, {})
    assert cli.main(_eval_suites(home)) == cli.EXIT_OK
    assert ran == list(SUITES)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == [
        "roboscope eval libero/libero_spatial", "roboscope eval libero/libero_goal", "roboscope eval libero"]
    assert "2 of 2 suites finished, 14/20 episodes succeeded (70.0%)" in lines[2]
    assert (Path.cwd() / "out" / "libero_goal" / "result.json").is_file()


@pytest.mark.parametrize("as_json", [False, True])
def test_maniskill_multi_suite_summary_counts_return_only(home, monkeypatch, capsys, as_json):
    suites = ("official_ppo_state_v1", "upstream_tasks_v1", "pickcube_state_v1")
    runtime = _runtime(home / "sim", "maniskill", suites)
    _fake_suites(monkeypatch, {
        suites[0]: _maniskill_result((True, False), return_count=1),
        suites[1]: _maniskill_result((), return_count=5),
        suites[2]: _maniskill_result((True,), return_count=0),
    })
    monkeypatch.setattr(runtime_cli, "check_request", lambda argv: None)
    argv = ["eval", "maniskill", *suites, "--policy", "p.py", "--checkpoint", "ckpt",
            "--runtime", str(runtime), "--output-dir", "out"]
    assert cli.main([*argv, "--json"] if as_json else argv) == cli.EXIT_OK
    output = capsys.readouterr().out
    if as_json:
        summary = json.loads(output)
        assert summary["episodes"] == 9
        assert summary["success_evaluated_episodes"] == 3
        assert summary["return_evaluated_episodes"] == 6
        assert summary["success_rate"] == pytest.approx(2 / 3)
    else:
        lines = output.splitlines()
        assert "5 return-only episodes evaluated" in lines[1]
        assert "2/3 success-scored episodes succeeded (66.7%); 6 return-only episodes" in lines[-1]


def test_a_failed_suite_does_not_stop_the_next(home, monkeypatch, capsys):
    ran = _fake_suites(monkeypatch, {"libero_spatial": 1})
    assert cli.main(_eval_suites(home, "--json")) == cli.EXIT_FAILED
    assert ran == list(SUITES)
    (line,) = capsys.readouterr().out.splitlines()
    total = json.loads(line)
    assert total["failed"] == ["libero_spatial"] and total["not_run"] == []
    assert [item["exit_code"] for item in total["suites"]] == [1, 0]
    assert (total["episodes"], total["successes"], total["exit_code"]) == (10, 7, 1)


def test_a_failed_suite_prints_one_line_with_its_cause(home, monkeypatch, capsys):
    from roboscope_kit.runtime.benchmark.cli import _record_error

    def main(argv):
        output = Path(_flag(argv, "--output-dir"))
        output.mkdir(parents=True)
        error = RuntimeError("worker 0 failed\nTraceback (most recent call last):\nm.KeyError: 'state'")
        _record_error(output, error)
        raise error

    monkeypatch.setattr(runtime_cli, "main", main)
    assert cli.main(_eval_suites(home)) == cli.EXIT_FAILED
    captured = capsys.readouterr()
    lines = captured.err.splitlines()
    assert captured.out == "" and len(lines) == 3  # one line per suite and the total
    for line, suite in zip(lines, SUITES, strict=False):
        assert line.startswith(f"roboscope eval libero/{suite}: failed with exit code 1 (KeyError: 'state')")
    assert lines[2].endswith("; failed: libero_spatial, libero_goal")


@pytest.mark.parametrize("outcome, code", [(SystemExit(143), 143), (SystemExit(129), 129),
                                           (KeyboardInterrupt(), 130)])
def test_a_signal_stops_every_suite(home, monkeypatch, capsys, outcome, code):
    ran = _fake_suites(monkeypatch, {"libero_spatial": outcome})
    assert cli.main(_eval_suites(home)) == code
    assert ran == ["libero_spatial"]
    assert "failed: libero_spatial; not run: libero_goal" in capsys.readouterr().err


@pytest.mark.parametrize("number, code", [(signal.SIGTERM, 143), (signal.SIGHUP, 129), (signal.SIGINT, 130)])
def test_a_signal_between_two_suites_stops_the_second(home, monkeypatch, capsys, number, code):
    ran = _fake_suites(monkeypatch, {})
    original = cli.eval_summary

    def between(*args, **kwargs):  # The runtime has returned, so its own signal handling is over.
        os.kill(os.getpid(), number)
        return original(*args, **kwargs)

    monkeypatch.setattr(cli, "eval_summary", between)
    handlers = [signal.signal(item, signal.SIG_DFL) for item in (signal.SIGTERM, signal.SIGHUP)]
    try:
        assert cli.main(_eval_suites(home)) == code
    finally:
        for item, handler in zip((signal.SIGTERM, signal.SIGHUP), handlers, strict=True):
            signal.signal(item, handler)
    assert ran == ["libero_spatial"]
    assert capsys.readouterr().err.rstrip().endswith("; not run: libero_goal")


@pytest.mark.parametrize("several", [False, True])
def test_a_repeated_signal_does_not_interrupt_the_cleanup(home, monkeypatch, several):
    events = []

    def main(argv):
        with runtime_cli.exit_on_termination():
            try:
                events.append("run")
                os.kill(os.getpid(), signal.SIGTERM)
            finally:
                os.kill(os.getpid(), signal.SIGTERM)
                os.kill(os.getpid(), signal.SIGHUP)
                events.append("cleaned up")

    monkeypatch.setattr(runtime_cli, "main", main)
    argv = _eval_suites(home)
    if not several:
        argv.remove("libero_goal")
    handlers = [signal.signal(item, signal.SIG_DFL) for item in (signal.SIGTERM, signal.SIGHUP)]
    try:
        assert cli.main(argv) == 143
        assert [signal.getsignal(item) for item in (signal.SIGTERM, signal.SIGHUP)] == [signal.SIG_DFL] * 2
    finally:
        for item, handler in zip((signal.SIGTERM, signal.SIGHUP), handlers, strict=True):
            signal.signal(item, handler)
    assert events == ["run", "cleaned up"]


def test_the_total_names_the_partial_suites(home, monkeypatch, capsys):
    partial = {"result": {"episodes": 10, "successes": 7, "success_rate": 0.7},
               "selection": {"partial": True, "episodes": 10, "full_episodes": 500}}
    _fake_suites(monkeypatch, {"libero_goal": partial})
    assert cli.main(_eval_suites(home, "--tasks", "0")) == cli.EXIT_OK
    total = capsys.readouterr().out.splitlines()[-1]
    assert "14/20 episodes succeeded (70.0%) [partial: libero_goal]" in total


def test_a_shard_of_a_reduced_run_names_the_shard_and_the_whole_selection(home, monkeypatch, capsys):
    result = {"result": {"episodes": 10, "successes": 10, "success_rate": 1.0},
              "shard": {"index": 2, "count": 10},
              "selection": {"partial": True, "episodes": 100, "full_episodes": 500}}
    _runtime(home / "sim")
    _fake_runtime(monkeypatch, result)
    argv = ["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/c", "--output-dir", "out",
            "--runtime", str(home / "sim"), "--shard-index", "2", "--shard-count", "10"]
    assert cli.main([*argv, "--episodes", "10"]) == cli.EXIT_OK
    line = capsys.readouterr().out
    shown = " [shard index 2 of 10, part of 100 selected episodes, 500 in full]"
    assert f"10/10 episodes succeeded (100.0%){shown}" in line
    assert "partial" not in line
    assert cli.main([*argv, "--episodes", "10", "--json"]) == cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)["selection"] == result["selection"]
    # A shard of a complete evaluation prints what it printed before.
    complete = {"partial": False, "episodes": 500, "full_episodes": 500}
    _fake_runtime(monkeypatch, {**result, "selection": complete})
    assert cli.main(argv) == cli.EXIT_OK
    line = capsys.readouterr().out
    assert "(100.0%), wall " in line and "[" not in line


def test_the_total_of_sharded_suites_says_so(home, monkeypatch, capsys):
    shard = {"result": {"episodes": 1, "successes": 1, "success_rate": 1.0},
             "shard": {"index": 0, "count": 10},
             "selection": {"partial": True, "episodes": 10, "full_episodes": 500}}
    _fake_suites(monkeypatch, dict.fromkeys(SUITES, shard))
    assert cli.main(_eval_suites(home, "--episodes", "1", "--shard-index", "0", "--shard-count", "10")) == 0
    total = capsys.readouterr().out.splitlines()[-1]
    assert "2/2 episodes succeeded (100.0%) [shards of partial runs: libero_spatial, libero_goal]" in total


def test_every_problem_is_reported_before_any_suite_runs(home, monkeypatch, capsys):
    ran = _fake_suites(monkeypatch, {})
    argv = _eval_suites(home, "--concurrency", "2", "--json")
    (Path.cwd() / "out").mkdir()
    (Path.cwd() / "out" / "file").touch()
    monkeypatch.setattr(runtime_cli, "detect_gpu_devices", lambda: pytest.fail("the check used the GPU"))
    assert cli.main(argv) == cli.EXIT_FAILED
    captured = capsys.readouterr()
    assert "libero_spatial, libero_goal: --concurrency and --replicas must be given together" in captured.err
    assert "out must be new or empty" in captured.err
    assert json.loads(captured.out)["exit_code"] == 1
    assert ran == [] and [path.name for path in (Path.cwd() / "out").iterdir()] == ["file"]


@pytest.mark.parametrize("options, marked", [([], False), (["--quick-test"], False),
                                             (["--episodes", "5"], True), (["--tasks", "0"], True),
                                             (["--quick-test", "--tasks", "0"], True)])
def test_only_a_requested_reduction_changes_the_summary(home, monkeypatch, capsys, options, marked):
    _runtime(home / "sim")
    result = {"result": {"episodes": 10, "successes": 7, "success_rate": 0.7},
              "phase_timings": {"evaluation_s": 4.0}, "recovery": {"oom_events": 1, "worker_failures": []},
              "selection": {"partial": True, "episodes": 10, "full_episodes": 500}}
    _fake_runtime(monkeypatch, result)
    argv = ["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/c",
            "--runtime", str(home / "sim"), "--output-dir", "out", *options]
    assert cli.main(argv) == cli.main([*argv, "--json"]) == cli.EXIT_OK
    lines = capsys.readouterr().out.splitlines()
    assert ("(70.0%) [partial: 10 of 500 episodes], evaluation 4 s" in lines[0]) == marked
    assert ("(70.0%), evaluation 4 s" in lines[0]) == (not marked)
    assert len(lines) == (3 if marked else 2)
    assert ({"selection", "warning"} <= set(json.loads(lines[-1]))) == marked
    if marked:
        assert "run again with a smaller --concurrency" in lines[1]


def test_eval_passes_the_signal_exit_code_through(home, monkeypatch, capsys):
    _runtime(home / "sim")

    def terminated(argv):
        raise SystemExit(128 + 15)

    monkeypatch.setattr(runtime_cli, "main", terminated)
    code = cli.main(["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/c",
                     "--runtime", str(home / "sim"), "--output-dir", "out"])
    assert code == 143
    assert "Run the command again with a new --output-dir" in capsys.readouterr().err


def test_eval_runs_through_the_runtime_with_a_generated_policy_config(home, monkeypatch):
    """The unchanged runtime accepts a generated contract and keys the run cache on its stable text."""

    runtime = _runtime(home / "sim")
    script = home / "p.py"
    script.write_text("")
    keys = []
    monkeypatch.setattr(runtime_cli, "detect_gpu_devices", lambda: ("0",))
    monkeypatch.setattr(runtime_cli, "_autotuned_run", lambda *a, **k: ({"result": {}}, {"k": 1, "g": 1}))
    original = runtime_cli.RunCache

    def recording_cache(mode, fields):
        keys.append(fields.get("policy_config"))
        return original("off", {})

    monkeypatch.setattr(runtime_cli, "RunCache", recording_cache)
    argv = ["eval", "libero", "libero_10", "--policy", str(script), "--checkpoint", str(home),
            "--runtime", str(runtime)]
    assert cli.main([*argv, "--output-dir", "a"]) == cli.EXIT_OK
    assert cli.main([*argv, "--output-dir", "b"]) == cli.EXIT_OK
    assert keys[0] == keys[1] == cli.policy_config_text([PYTHON, str(script)], Path.cwd())
    assert {p.name for p in (Path.cwd() / "a").iterdir()} >= {"result.json"}
    assert not list((Path.cwd() / "a").glob("*policy*"))


def test_every_benchmark_is_buildable_or_builtin():
    assert set(cli.BUILDABLE_BENCHMARKS) | cli.BUILTIN_BENCHMARKS == set(BenchmarkName)


def test_unsupported_build_message_names_the_clone_command(home):
    message = cli.unsupported_build_message(BenchmarkName.RLBENCH, str(home / "rl"))
    assert "git clone https://github.com/MINT-SJTU/RoboScope-Kit" in message
    assert f"bash RoboScope-Kit/benchmarks/rlbench/build-runtime.sh {home / 'rl'}" in message


def test_build_defaults_to_the_roboscope_directory_in_the_home(home, monkeypatch):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    calls = []
    run = lambda command, env, check: calls.append(command) or SimpleNamespace(returncode=0)  # noqa: E731
    assert cli.command_build(_parse("build", "libero"), run=run) == cli.EXIT_OK
    default = home / "user" / ".roboscope" / "benchmarks" / "libero"
    assert calls[0][2] == str(default)
    _runtime(default)
    cli.registry_path().unlink()
    args = _parse("eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/ckpt")
    manifest = _flag(cli.plan_eval(args, NOW).argv, "--benchmark-manifest")
    assert manifest == str(default / "benchmark-manifest.json")


def test_build_refuses_a_disk_without_room(home, monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=2 * 10**9))
    assert cli.main(["build", "robotwin", str(home / "rt")]) == cli.EXIT_USAGE
    error = capsys.readouterr().err
    assert "needs about 45 GB" in error and "Nothing was downloaded" in error
    assert "roboscope build robotwin <dir>" in error and "ROBOSCOPE_HOME" in error
    assert "ln -s" not in error  # Nothing is there to move yet.
    (home / "rt").mkdir()
    assert cli.main(["build", "robotwin", str(home / "rt")]) == cli.EXIT_USAGE
    assert f"ln -s <dir-on-larger-disk> {home / 'rt'}" in capsys.readouterr().err


def test_build_runs_the_script_and_registers_the_runtime(home, monkeypatch):
    monkeypatch.setenv("ROBOSCOPE_HOME", str(home / "rh"))
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    calls = []

    def run(command, env, check):
        calls.append((command, env["KIT_PYTHON"]))
        return SimpleNamespace(returncode=0)

    args = _parse("build", "libero")
    assert cli.command_build(args, run=run) == cli.EXIT_OK
    command, kit_python = calls[0]
    assert command[0] == "bash" and Path(command[1]).name == "build-runtime.sh"
    expected = home / "rh" / "benchmarks" / "libero"
    assert Path(command[1]).parent.name == "libero" and command[2] == str(expected)
    assert kit_python == PYTHON
    assert cli.registered_runtimes() == {"libero": str(expected)}
    failed = cli.command_build(args, run=lambda *a, **k: SimpleNamespace(returncode=4))
    assert failed == cli.EXIT_FAILED


def test_build_writes_gitignore_in_install_dir_without_clobbering_existing(home, monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))

    def mk_run(returncode=0):
        def _run(command, env, check):
            Path(command[2]).mkdir(parents=True, exist_ok=True)
            return SimpleNamespace(returncode=returncode)

        return _run

    target = home / "libero"
    assert cli.command_build(_parse("build", "libero", str(target)), run=mk_run(0)) == cli.EXIT_OK
    assert (target / ".gitignore").read_text(encoding="utf-8") == cli.RUNTIME_GITIGNORE_TEXT

    # Rebuild preserves an existing custom .gitignore.
    (target / ".gitignore").write_text("custom\n", encoding="utf-8")
    assert cli.command_build(_parse("build", "libero", str(target)), run=mk_run(0)) == cli.EXIT_OK
    assert (target / ".gitignore").read_text(encoding="utf-8") == "custom\n"

    # Existing .gitignore symlink (even broken) is also left untouched.
    symlinked = home / "symlinked"
    symlinked.mkdir()
    (symlinked / ".gitignore").symlink_to(home / "missing-gitignore")
    assert cli.command_build(_parse("build", "libero", str(symlinked)), run=mk_run(0)) == cli.EXIT_OK
    assert (symlinked / ".gitignore").is_symlink()

    # Partial builds (failure or Ctrl-C) still get .gitignore once install_dir exists.
    partial = home / "partial"
    assert cli.command_build(_parse("build", "libero", str(partial)), run=mk_run(1)) == cli.EXIT_FAILED
    assert (partial / ".gitignore").read_text(encoding="utf-8") == cli.RUNTIME_GITIGNORE_TEXT

    interrupted = home / "interrupted"

    def interrupt(command, env, check):
        Path(command[2]).mkdir(parents=True, exist_ok=True)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cli.command_build(_parse("build", "libero", str(interrupted)), run=interrupt)
    assert (interrupted / ".gitignore").read_text(encoding="utf-8") == cli.RUNTIME_GITIGNORE_TEXT

    # If the build script never created install_dir, no empty directory is left behind.
    uncreated = home / "uncreated"
    failed = cli.command_build(
        _parse("build", "libero", str(uncreated)),
        run=lambda *a, **k: SimpleNamespace(returncode=1),
    )
    assert failed == cli.EXIT_FAILED and not uncreated.exists()

    # Never drop a '*' .gitignore at the root of an existing Git repository or worktree.
    git_dir_root = home / "repo-root"
    (git_dir_root / ".git").mkdir(parents=True)
    assert cli.command_build(_parse("build", "libero", str(git_dir_root)), run=mk_run(0)) == cli.EXIT_OK
    assert not (git_dir_root / ".gitignore").exists()

    git_file_root = home / "worktree-root"
    git_file_root.mkdir()
    (git_file_root / ".git").write_text("gitdir: /elsewhere\n", encoding="utf-8")
    assert cli.command_build(_parse("build", "libero", str(git_file_root)), run=mk_run(0)) == cli.EXIT_OK
    assert not (git_file_root / ".gitignore").exists()

    # An unwritable directory does not mask the build failure.
    readonly = home / "readonly"
    readonly.mkdir()
    orig_write_text = Path.write_text

    def fail_gitignore(self, *a, **k):
        if self == readonly / ".gitignore":
            raise PermissionError("read-only")
        return orig_write_text(self, *a, **k)

    monkeypatch.setattr(Path, "write_text", fail_gitignore)
    assert cli.command_build(_parse("build", "libero", str(readonly)), run=mk_run(2)) == cli.EXIT_FAILED
    assert "could not write" in capsys.readouterr().err


def test_build_gitignore_keeps_parent_git_repo_clean_and_nested_repo_unaffected(home, monkeypatch):
    if cli.shutil.which("git") is None:
        pytest.skip("git not installed")
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    repo = home / "outer-repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)

    target = repo / "libero"

    def run(command, env, check):
        install_dir = Path(command[2])
        (install_dir / "env").mkdir(parents=True, exist_ok=True)
        (install_dir / "benchmark-manifest.json").write_text("{}\n", encoding="utf-8")
        nested = install_dir / "LIBERO"
        nested.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q"], cwd=nested, check=True)
        (nested / "probe.txt").write_text("hi\n", encoding="utf-8")
        return SimpleNamespace(returncode=0)

    assert cli.command_build(_parse("build", "libero", str(target)), run=run) == cli.EXIT_OK
    outer_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    assert outer_status == ""
    nested_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=target / "LIBERO", check=True, capture_output=True, text=True
    ).stdout
    assert "?? probe.txt" in nested_status


def test_build_roboinf_runs_its_script_without_user_supplied_assets(home, monkeypatch):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    monkeypatch.delenv("ROBOINF_ASSETS", raising=False)
    calls = []

    def run(command, env, check):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    assert cli.command_build(_parse("build", "roboinf", str(home / "ri")), run=run) == cli.EXIT_OK
    assert Path(calls[0][1]).parent.name == "roboinf" and calls[0][2] == str(home / "ri")
    assert cli.registered_runtimes() == {"roboinf": str(home / "ri")}
    script = cli.build_script(BenchmarkName.ROBOINF).read_text(encoding="utf-8")
    robotwin = cli.build_script(BenchmarkName.ROBOTWIN).read_text(encoding="utf-8")
    archives = ("background_texture", "embodiments", "objects")
    pinned = [line for line in script.splitlines() if line.split(" ")[0] in archives]
    assert len(pinned) == 3  # The same archives and digests as the RoboTwin runtime.
    for line in pinned:
        archive, _size, sha256 = line.split()
        assert f"{archive}) expected_sha256={sha256} ;;" in robotwin
    revision = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
    assert revision in script and f'ASSETS_REVISION="{revision}"' in robotwin


def test_build_tells_the_script_where_registered_runtimes_are(home, monkeypatch):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    cli.register_runtime(BenchmarkName.ROBOTWIN, _runtime(home / "robotwin-runtime"))
    cli.register_runtime(BenchmarkName.LIBERO, home / "removed")
    seen = {}

    def run(command, env, check):
        seen.update(env)
        return SimpleNamespace(returncode=0)

    assert cli.command_build(_parse("build", "roboinf", str(home / "ri")), run=run) == cli.EXIT_OK
    assert seen["ROBOSCOPE_RUNTIME_ROBOTWIN"] == str(home / "robotwin-runtime")
    assert "ROBOSCOPE_RUNTIME_LIBERO" not in seen
    script = cli.build_script(BenchmarkName.ROBOINF).read_text(encoding="utf-8")
    assert "$ROBOSCOPE_RUNTIME_ROBOTWIN/RoboTwin/assets" in script


def test_build_scripts_read_only_the_shipped_benchmarks_tree():
    """A shipped script may reach a sibling benchmark's files, which the wheel carries too."""

    script = cli.build_script(BenchmarkName.ROBOINF)
    assert "$src/../robotwin/roboscope_robotwin_launcher.py" in script.read_text(encoding="utf-8")
    assert (script.parent.parent / "robotwin" / "roboscope_robotwin_launcher.py").is_file()


def test_every_buildable_benchmark_has_a_script():
    for benchmark in cli.BUILDABLE_BENCHMARKS:
        assert cli.build_script(benchmark).is_file()


@pytest.mark.parametrize("benchmark", sorted(cli.BUILDABLE_BENCHMARKS))
def test_buildable_benchmarks_do_not_read_the_kit_source_tree(benchmark):
    """The wheel ships ``benchmarks/`` without the rest of the repository."""

    script = cli.build_script(benchmark)
    source = script.read_text(encoding="utf-8")
    helpers = [path for path in script.parent.glob("*.py") if path.name in source]
    for path in (script, *helpers):
        text = path.read_text(encoding="utf-8")
        assert "packages/roboscope-kit" not in text, path
        assert "../.." not in text, path


@pytest.mark.parametrize("benchmark", ["metaworld", "robomimic", "robocasa365", "simpler_env", "maniskill"])
def test_build_runs_the_shipped_script_with_this_python(home, monkeypatch, benchmark):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    monkeypatch.delenv("KIT_PYTHON", raising=False)
    calls = []

    def run(command, env, check):
        calls.append((command, env["KIT_PYTHON"]))
        return SimpleNamespace(returncode=0)

    target = home / "runtime"
    assert cli.command_build(_parse("build", benchmark, str(target)), run=run) == cli.EXIT_OK
    command, kit_python = calls[0]
    assert Path(command[1]).parts[-2:] == (benchmark, "build-runtime.sh")
    assert command[2] == str(target) and kit_python == PYTHON
    assert cli.registered_runtimes() == {benchmark: str(target)}


@pytest.mark.parametrize("benchmark", sorted(set(BenchmarkName) - cli.BUILTIN_BENCHMARKS))
def test_build_scripts_do_not_require_one_uv_version(benchmark):
    text = cli.build_script(benchmark).read_text(encoding="utf-8")
    assert not re.search(r"\buv(==|\s+)\d+\.\d+", text)
    assert "== 0." not in text


OMNIVERSE_URL = (
    "https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html"
)


@pytest.fixture
def robodojo_build(home, monkeypatch):
    """Run ``roboscope build robodojo`` with its build script replaced by the license step it starts with."""

    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    target = home / "rd"
    calls = []

    def run(command, env, check):
        assert Path(command[1]).parts[-2:] == ("robodojo", "build-runtime.sh")
        calls.append((command[2:], env.get("OMNI_KIT_ACCEPT_EULA")))
        assert licenses.main(["robodojo", command[-1], *command[2:-1]]) == 0
        return SimpleNamespace(returncode=0)

    def build(*options, answer=None):
        stdin = io.StringIO(answer or "")
        stdin.isatty = lambda: answer is not None
        monkeypatch.setattr(cli.sys, "stdin", stdin)
        return cli.command_build(_parse("build", "robodojo", str(target), *options), run=run)

    return SimpleNamespace(
        build=build, target=target, calls=calls, record=target / "accepted-licenses.json",
        accepted=[["--accept-licenses", str(target)], "YES"],
    )


@pytest.mark.parametrize("argv", [
    ("--accept-licenses", "robodojo", "rt"), ("robodojo", "--accept-licenses", "rt"),
    ("robodojo", "rt", "--accept-licenses"), ("--accept-licenses", "--", "robodojo", "rt"),
])
def test_accept_licenses_may_stand_anywhere(argv):
    args = _parse("build", *argv)
    assert (args.benchmark, args.install_dir, args.accept_licenses) == ("robodojo", Path("rt"), True)


@pytest.mark.parametrize("argv", [
    ("robodojo", "rt", "--accept-licenses", "other"), ("robodojo", "--accept-licenses", "rt", "other"),
    ("robodojo", "--accept-licenses", "--accept"),
])
def test_build_refuses_arguments_it_does_not_take(argv):
    with pytest.raises(cli._ParseError, match="unrecognized arguments"):
        _parse("build", *argv)


def test_build_robodojo_without_a_terminal_names_the_terms_and_downloads_nothing(robodojo_build):
    with pytest.raises(cli.UsageError) as refused:
        robodojo_build.build()
    message = str(refused.value)
    assert "not an interactive terminal" in message
    assert OMNIVERSE_URL in message
    assert f"roboscope build robodojo --accept-licenses {robodojo_build.target}" in message
    assert "OMNI_KIT_ACCEPT_EULA=YES" in message
    assert str(robodojo_build.record) in message
    assert not robodojo_build.calls and not robodojo_build.target.exists()


def test_build_robodojo_default_dir_without_a_terminal_omits_dir_in_command(home, monkeypatch):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    stdin = io.StringIO("")
    stdin.isatty = lambda: False
    monkeypatch.setattr(cli.sys, "stdin", stdin)
    with pytest.raises(cli.UsageError) as refused:
        cli.command_build(_parse("build", "robodojo"), run=lambda *a, **kw: pytest.fail("should not run"))
    message = str(refused.value)
    assert "not an interactive terminal" in message
    assert "  roboscope build robodojo --accept-licenses\n" in message
    assert str(cli.benchmarks_dir() / "robodojo" / "accepted-licenses.json") in message


@pytest.mark.parametrize("answer", ["n\n", "\n", "", "no\n", "yeah\n"])
def test_build_robodojo_stops_when_the_terms_are_not_accepted(robodojo_build, capsys, answer):
    with pytest.raises(cli.UsageError, match="not accepted"):
        robodojo_build.build(answer=answer)
    assert not robodojo_build.calls and not robodojo_build.target.exists()
    captured = capsys.readouterr()
    assert OMNIVERSE_URL in captured.err and "Accept these terms? [y/N]: " in captured.err


@pytest.mark.parametrize("options,answer,variable", [
    ((), "y\n", None),
    ((), "YES\n", None),
    (("--accept-licenses",), None, None),
    ((), None, "YES"),
    ((), None, "y"),
])
def test_build_robodojo_accepts_once_and_remembers(robodojo_build, monkeypatch, options, answer, variable):
    if variable is not None:
        monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", variable)
    assert robodojo_build.build(*options, answer=answer) == cli.EXIT_OK
    assert list(robodojo_build.calls[0]) == robodojo_build.accepted
    (record,) = json.loads(robodojo_build.record.read_text(encoding="utf-8"))["licenses"]
    assert (record["id"], record["url"]) == ("nvidia-omniverse", OMNIVERSE_URL)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", record["accepted_at"])
    # A rebuild reads the record: no option, variable or terminal.
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    before = robodojo_build.record.read_text(encoding="utf-8")
    assert robodojo_build.build() == cli.EXIT_OK
    assert list(robodojo_build.calls[1]) == robodojo_build.accepted
    assert robodojo_build.record.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("text", [
    "", "[]", "{}", '{"licenses": [{}]}', '{"licenses": ["nvidia-omniverse"]}',
    '{"licenses": [{"id": "nvidia-omniverse", "url": "https://example.com/other-terms"}]}',
])
def test_build_robodojo_does_not_take_another_file_for_acceptance(robodojo_build, text):
    robodojo_build.target.mkdir()
    robodojo_build.record.write_text(text, encoding="utf-8")
    with pytest.raises(cli.UsageError):
        robodojo_build.build()
    assert not robodojo_build.calls


@pytest.mark.parametrize("variable", ["", "NO", "0"])
def test_build_robodojo_variable_must_say_yes(robodojo_build, monkeypatch, variable):
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", variable)
    with pytest.raises(cli.UsageError):
        robodojo_build.build()


def test_build_script_license_step_refuses_without_acceptance(home, monkeypatch, capsys):
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    target = home / "rd"
    assert licenses.main(["robodojo", str(target)]) == 3
    err = capsys.readouterr().err
    assert "does not prompt interactively" in err
    assert OMNIVERSE_URL in err
    assert f"build-runtime.sh --accept-licenses {target}" in err
    assert not target.exists()


COPPELIASIM_URL = "https://www.coppeliarobotics.com/helpFiles/en/licensing.htm"
RLBENCH_LICENSE_URL = "https://github.com/stepjam/RLBench/blob/master/LICENSE"


def test_build_rlbench_licenses_prompt_accept_and_remember(home, monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    target = home / "rl"
    calls = []

    def run(command, env, check):
        assert Path(command[1]).parts[-2:] == ("rlbench", "build-runtime.sh")
        calls.append(command[2:])
        assert licenses.main(["rlbench", command[-1], *command[2:-1]]) == 0
        return SimpleNamespace(returncode=0)

    # Non-interactive refusal names both licenses and --accept-licenses.
    stdin = io.StringIO("")
    stdin.isatty = lambda: False
    monkeypatch.setattr(cli.sys, "stdin", stdin)
    with pytest.raises(cli.UsageError) as refused:
        cli.command_build(_parse("build", "rlbench", str(target)), run=run)
    message = str(refused.value)
    assert COPPELIASIM_URL in message and RLBENCH_LICENSE_URL in message
    assert f"roboscope build rlbench --accept-licenses {target}" in message
    assert not calls and not target.exists()

    # Interactive confirmation accepts, records both licenses, and subsequent rebuilds remember them.
    tty = io.StringIO("y\n")
    tty.isatty = lambda: True
    monkeypatch.setattr(cli.sys, "stdin", tty)
    assert cli.command_build(_parse("build", "rlbench", str(target)), run=run) == cli.EXIT_OK
    assert calls == [["--accept-licenses", str(target)]]
    recorded = json.loads((target / "accepted-licenses.json").read_text(encoding="utf-8"))["licenses"]
    records = {item["id"]: item["url"] for item in recorded}
    assert records == {"coppeliasim-edu": COPPELIASIM_URL, "rlbench": RLBENCH_LICENSE_URL}

    # Rebuilding in non-interactive mode without --accept-licenses succeeds from the saved record.
    monkeypatch.setattr(cli.sys, "stdin", stdin)
    assert cli.command_build(_parse("build", "rlbench", str(target)), run=run) == cli.EXIT_OK
    assert len(calls) == 2


def _run_robodojo_preflight(tmp_path, libc, *, tools=("git", "curl", "sha256sum", "gcc")):
    """Run the RoboDojo build script up to its license step on a fake host with the given glibc."""

    bash, dirname = shutil.which("bash"), shutil.which("dirname")
    if bash is None or dirname is None:
        pytest.skip("needs bash and dirname")
    host = tmp_path / "host"
    host.mkdir()
    (host / "dirname").symlink_to(dirname)

    def stub(name, body):
        path = host / name
        path.write_text(f"#!{bash}\n{body}\n", encoding="utf-8")
        path.chmod(0o755)

    stub("uname", 'case "$1" in -s) echo Linux;; -m) echo x86_64;; esac')
    for tool in tools:
        stub(tool, "exit 0")
    stub("python3", f"""case "$*" in
  *CS_GNU_LIBC_VERSION*) printf '%s\\n' '{libc}';;
  *"import roboscope_kit.licenses"*) exit 0;;
  *) echo "license step: $*"; exit 7;;
esac""")
    target = tmp_path / "rd"
    result = subprocess.run(
        [bash, str(cli.build_script(BenchmarkName.ROBODOJO)), "--accept-licenses", str(target)],
        env={"PATH": str(host), "HOME": str(tmp_path)}, capture_output=True, text=True, check=False,
    )
    return result, target


@pytest.mark.parametrize("libc", ["glibc 2.31", "glibc 2.34", "glibc 1.99", "", "musl"])
def test_robodojo_build_script_stops_before_the_terms_on_an_old_glibc(tmp_path, libc):
    result, target = _run_robodojo_preflight(tmp_path, libc)
    assert result.returncode == 3, result.stderr
    assert "glibc 2.35 or newer" in result.stderr and "Ubuntu 22.04" in result.stderr
    assert "license step" not in result.stdout and not target.exists()


@pytest.mark.parametrize("libc", ["glibc 2.35", "glibc 2.39", "glibc 3.0"])
def test_robodojo_build_script_continues_to_the_terms_on_a_new_glibc(tmp_path, libc):
    result, target = _run_robodojo_preflight(tmp_path, libc)
    assert result.returncode == 7, result.stderr
    assert f"license step: -I -m roboscope_kit.licenses robodojo {target} --accept-licenses" in result.stdout


def test_robodojo_build_script_proceeds_without_host_gcc(tmp_path):
    result, target = _run_robodojo_preflight(tmp_path, "glibc 2.35", tools=("git", "curl", "sha256sum"))
    assert result.returncode == 7, result.stderr
    assert f"license step: -I -m roboscope_kit.licenses robodojo {target} --accept-licenses" in result.stdout


def test_rlbench_build_script_license_preflight_and_tools_guard(tmp_path):
    """Run the real RLBench build script through its license check and tools guard."""

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("needs bash")
    # Build a clean fake PATH that has all required tools (including stubbed uv) and no Xvfb.
    host = tmp_path / "host"
    host.mkdir()
    for tool in ("dirname", "install", "grep", "cat", "rm", "mkdir", "chmod", "basename", "printf"):
        found = shutil.which(tool)
        if found is not None:
            (host / tool).symlink_to(found)
    for stub_name, body in (
        ("uname", 'case "$1" in -s) echo Linux;; -m) echo x86_64;; esac'),
        ("git", "exit 0"),
        ("curl", "exit 0"),
        ("sha256sum", "exit 0"),
        ("tar", "exit 0"),
        ("xz", "exit 0"),
        ("uv", "exit 0"),
    ):
        stub = host / stub_name
        stub.write_text(f"#!{bash}\n{body}\n", encoding="utf-8")
        stub.chmod(0o755)

    target = tmp_path / "rlb"
    env = {
        "PATH": str(host),
        "HOME": str(tmp_path),
        "KIT_PYTHON": sys.executable,
        "XVFB": "",
    }
    src = Path(__file__).resolve().parents[1] / "src"
    if src.is_dir():
        env["PYTHONPATH"] = str(src)
    # Without --accept-licenses on non-interactive stdin: exits non-zero and creates nothing.
    refused = subprocess.run(
        [bash, str(cli.build_script(BenchmarkName.RLBENCH)), str(target)],
        env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    assert refused.returncode == 3, refused.stderr
    assert "coppeliarobotics.com" in refused.stderr and not target.exists()

    # Pre-existing non-conda tools/ directory is never deleted by the Xvfb installer.
    (target / "tools").mkdir(parents=True)
    sentinel = target / "tools" / "keep.txt"
    sentinel.write_text("user-data", encoding="utf-8")
    guarded = subprocess.run(
        [bash, str(cli.build_script(BenchmarkName.RLBENCH)), str(target), "--accept-licenses"],
        env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    assert guarded.returncode == 5, guarded.stderr
    assert "not a RoboScope conda tools directory" in guarded.stderr
    assert sentinel.read_text(encoding="utf-8") == "user-data"
    assert (target / "accepted-licenses.json").is_file()


def test_build_robodojo_refuses_old_glibc_before_license_prompt(home, monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(cli.os, "confstr", lambda name: "glibc 2.31")
    stdin = io.StringIO("y\n")
    stdin.isatty = lambda: True
    monkeypatch.setattr(cli.sys, "stdin", stdin)
    with pytest.raises(cli.UsageError, match="glibc 2.35 or newer"):
        cli.command_build(_parse("build", "robodojo", str(home / "rd")), run=lambda *a, **kw: pytest.fail())
    assert "Accept these terms?" not in capsys.readouterr().err
    assert not (home / "rd").exists()


def test_accept_licenses_changes_nothing_for_a_benchmark_without_terms(home, monkeypatch):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**12))
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    calls = []

    def run(command, env, check):
        calls.append(command[2:])
        assert "OMNI_KIT_ACCEPT_EULA" not in env
        return SimpleNamespace(returncode=0)

    target = str(home / "libero")
    assert cli.command_build(_parse("build", "libero", target, "--accept-licenses"), run=run) == cli.EXIT_OK
    assert calls == [[target]]


def test_merge_finds_the_runtime_and_defaults_the_output(home):
    runtime = _runtime(home / "sim" / "robotwin", "robotwin", ("demo_clean",))
    cli.register_runtime(BenchmarkName.ROBOTWIN, runtime)
    invocation = cli.plan_merge(_parse("merge", "robotwin", "demo_clean", "--shard-dir", "s0",
                                       "--shard-dir", "s1"), NOW)
    assert _flag(invocation.argv, "--benchmark-manifest") == str(runtime / "benchmark-manifest.json")
    expected = Path.cwd() / "roboscope-runs" / "robotwin-demo_clean-merged-20261127-093005"
    assert invocation.output_dir == expected
    assert invocation.argv.count("--shard-dir") == 2


def test_default_run_directory_gets_a_gitignore_and_an_explicit_one_does_not(home, monkeypatch):
    from roboscope_kit.runtime.benchmark import shard_merge

    runtime = _runtime(home / "sim")
    monkeypatch.setattr(cli, "run_runtime", lambda invocation: cli.EXIT_OK)
    monkeypatch.setattr(shard_merge, "main", lambda argv: 0)
    runs = Path.cwd() / cli.RUNS_DIR_NAME

    # --output-dir is the user's choice: nothing is written beside it and no ./roboscope-runs appears.
    explicit = home / "report"
    assert cli.command_check(_parse("check", "libero", str(runtime), "--output-dir", str(explicit))) == 0
    merge = ["merge", "libero", "libero_10", "--shard-dir", "s0", "--runtime", str(runtime)]
    assert cli.command_merge(_parse(*merge, "--output-dir", str(home / "merged"))) == 0
    assert not runs.exists() and not explicit.exists()

    for argv in (["check", "libero", str(runtime)], merge):
        if runs.exists():
            shutil.rmtree(runs)
        command = cli.command_check if argv[0] == "check" else cli.command_merge
        assert command(_parse(*argv)) == cli.EXIT_OK
        assert (runs / ".gitignore").read_text(encoding="utf-8") == cli.RUNS_GITIGNORE_TEXT

    # A .gitignore the user wrote is kept.
    (runs / ".gitignore").write_text("custom\n", encoding="utf-8")
    assert cli.command_check(_parse("check", "libero", str(runtime))) == cli.EXIT_OK
    assert (runs / ".gitignore").read_text(encoding="utf-8") == "custom\n"


def test_merge_refuses_an_unknown_suite(home, capsys):
    assert cli.main(["merge", "robotwin", "demo_nope", "--shard-dir", "s0"]) == cli.EXIT_USAGE
    assert "robotwin has no suite 'demo_nope'" in capsys.readouterr().err


def test_merge_calls_the_shard_merge(home, monkeypatch, capsys):
    from roboscope_kit.runtime.benchmark import shard_merge

    _runtime(home / "sim", "robotwin", ("demo_clean",))
    seen = []
    monkeypatch.setattr(shard_merge, "main", lambda argv: seen.append(argv) or 0)
    code = cli.main(["merge", "robotwin", "demo_clean", "--shard-dir", "s0",
                     "--runtime", str(home / "sim"), "--output-dir", "m"])
    assert code == cli.EXIT_OK and len(seen) == 1
    assert "merged into" in capsys.readouterr().out
    monkeypatch.setattr(shard_merge, "main", lambda argv: 1)
    assert cli.main(["merge", "robotwin", "demo_clean", "--shard-dir", "s0",
                     "--runtime", str(home / "sim"), "--output-dir", "m2"]) == cli.EXIT_FAILED


def test_eval_explains_a_missing_driver(home, monkeypatch, capsys):
    _runtime(home / "sim")
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    code = cli.main(["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/c",
                     "--runtime", str(home / "sim")])
    assert code == cli.EXIT_USAGE
    assert "nvidia-smi was not found" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------------
# Equivalence: the new commands hand the runtime exactly what the earlier commands passed.


def _same(parsed_new, parsed_old) -> None:
    assert vars(parsed_new) == vars(parsed_old)


def test_eval_parses_like_the_earlier_command(home):
    runtime = _runtime(home / "sim" / "libero")
    manifest = runtime / "benchmark-manifest.json"
    out = home / "runs" / "x"
    options = ["--episodes", "5", "--eval-mode", "fast", "--concurrency", "2", "--replicas", "1",
               "--run-cache", "refresh", "--autotune-strategy", "two-phase", "--cuda-mps", "--profile",
               "--shard-index", "1", "--shard-count", "2", "--shard-episodes", "50"]
    policy_config = str(cli.policy_from_args(_policy_args("p.py"), BenchmarkName.LIBERO))
    for extra in ([], ["--quick-test"], options):
        old = ["--benchmark", "libero", "--suite", "libero_10", "--checkpoint-source", "/models/c",
               "--benchmark-manifest", str(manifest), "--policy-config", policy_config,
               "--output-dir", str(out), *extra]
        new = cli.plan_eval(_parse("eval", "libero", "libero_10", "--checkpoint", "/models/c",
                                   "--runtime", str(manifest), "--policy", "p.py",
                                   "--output-dir", str(out), *extra), NOW).argv
        _same(runtime_cli.parse_args(new), runtime_cli.parse_args(old))


@pytest.mark.parametrize("benchmark", [item.value for item in BenchmarkName])
def test_check_parses_like_the_earlier_self_test(home, benchmark):
    runtime = _runtime(home / "sim" / benchmark, benchmark, ("s",))
    manifest = runtime / "benchmark-manifest.json"
    old = ["--benchmark", benchmark, "--self-test", "--benchmark-manifest", str(manifest),
           "--output-dir", str(runtime / "self-test")]
    for location in (runtime, manifest):  # what the build scripts pass, and a manifest path
        new = cli.plan_check(_parse("check", benchmark, str(location), "--output-dir",
                                    str(runtime / "self-test")), NOW).argv
        _same(runtime_cli.parse_args(new), runtime_cli.parse_args(old))


def test_merge_parses_like_the_earlier_command(home):
    from roboscope_kit.runtime.benchmark import shard_merge

    runtime = _runtime(home / "sim" / "robotwin", "robotwin", ("demo_clean",))
    manifest = runtime / "benchmark-manifest.json"
    for extra in ([], ["--episodes", "10"]):
        old = ["--benchmark", "robotwin", "--suite", "demo_clean", *extra,
               "--benchmark-manifest", str(manifest),
               "--shard-dir", "/runs/shard-0", "--shard-dir", "/runs/shard-1", "--output-dir", "/runs/merged"]
        new = cli.plan_merge(_parse("merge", "robotwin", "demo_clean", "--shard-dir", "/runs/shard-0",
                                    "--shard-dir", "/runs/shard-1", "--runtime", str(runtime),
                                    "--output-dir", "/runs/merged", *extra), NOW).argv
        _same(shard_merge.parse_args(new), shard_merge.parse_args(old))


@pytest.mark.parametrize("module", ["roboscope_kit.runtime.benchmark",
                                    "roboscope_kit.runtime.benchmark.shard_merge"])
def test_the_deprecated_module_commands_still_work(module):
    result = subprocess.run([PYTHON, "-m", module, "--help"], capture_output=True, text=True, check=False)
    assert result.returncode == 0 and "--benchmark" in result.stdout
    assert "deprecated" in result.stderr and "deprecated" not in result.stdout


def test_relative_paths_are_the_only_rewritten_values(home):
    """Absolute arguments pass through; relative ones name the same files as absolute paths."""

    _runtime(home / "work" / "sim")
    policy_config = str(cli.policy_from_args(_policy_args("p.py"), BenchmarkName.LIBERO))
    paths = ["--benchmark-manifest", "sim/benchmark-manifest.json", "--checkpoint-source", "ckpt",
             "--policy-config", policy_config, "--output-dir", "out"]
    old = ["--benchmark", "libero", "--suite", "libero_10", *paths]
    before = vars(runtime_cli.parse_args(old))
    after = vars(runtime_cli.parse_args(cli.plan_eval(_parse(
        "eval", "libero", "libero_10", "--runtime", "sim/benchmark-manifest.json",
        "--checkpoint", "ckpt", "--policy", "p.py", "--output-dir", "out"), NOW).argv))
    changed = {name for name in before if before[name] != after[name]}
    assert changed == {"benchmark_manifest", "checkpoint_source", "output_dir"}
    assert all(Path.cwd() / before[name] == after[name] for name in changed)


@pytest.mark.parametrize("benchmark", [item.value for item in BenchmarkName])
def test_shipped_suites_are_recognized_by_every_command(benchmark):
    name = BenchmarkName(benchmark)
    suites = cli.shipped_suites(name)
    assert suites
    for suite in suites:
        cli.validate_suite(name, suite)


def test_build_scripts_check_their_own_benchmark():
    """Every build script with a self-test runs it through ``roboscope_kit check <benchmark>``."""

    found = set()
    built = set(BenchmarkName) - cli.BUILTIN_BENCHMARKS
    for benchmark in built:
        text = cli.build_script(benchmark).read_text(encoding="utf-8")
        assert "runtime.benchmark --benchmark" not in text
        if "-m roboscope_kit check" in text:
            assert f"-m roboscope_kit check {benchmark.value} " in text
            found.add(benchmark)
    assert found == built


@pytest.mark.parametrize("argv", [
    ["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "c"],
    ["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "c", "--quick"],
    ["eval", "libero", "libero_10", "--poli", "p.py", "--checkpoint", "c"],
    ["check", "libero", "rt", "--output", "o"],
    ["merge", "libero", "libero_10", "--shard", "s0"],
    ["build", "libero", "--hel"],
    ["--hel"],
])
def test_options_are_not_abbreviated(home, capsys, argv):
    assert cli.main(argv) == cli.EXIT_USAGE
    assert "error: " in capsys.readouterr().err


def _run_state(directory: Path, *, complete: bool) -> None:
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps({"request": {"suite": directory.name}}))
    if complete:
        (directory / "result.json").write_text(json.dumps({
            "result": {"state": "complete", "episodes": 10, "successes": 9, "success_rate": 0.9},
        }))


def test_resume_skips_complete_suites_and_continues_the_interrupted_one(home, monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(runtime_cli, "check_resume_request", lambda argv: None)
    monkeypatch.setattr(runtime_cli, "main", lambda argv: ran.append(argv) or 0)
    argv = _eval_suites(home, "--resume")
    _run_state(Path.cwd() / "out" / "libero_spatial", complete=True)
    _run_state(Path.cwd() / "out" / "libero_goal", complete=False)
    assert cli.main(argv) == cli.EXIT_OK
    (only,) = ran
    assert _flag(only, "--suite") == "libero_goal" and "--resume" in only
    out = capsys.readouterr().out
    assert "libero_spatial: already complete, not evaluated again" in out
    assert "2 of 2 suites finished" in out.splitlines()[-1]


def test_resume_starts_the_suites_an_interrupted_command_had_not_reached(home, monkeypatch):
    ran = []
    monkeypatch.setattr(runtime_cli, "check_resume_request", lambda argv: None)
    monkeypatch.setattr(runtime_cli, "check_request", lambda argv: None)
    monkeypatch.setattr(runtime_cli, "main", lambda argv: ran.append(argv) or 0)
    argv = _eval_suites(home, "--resume")
    _run_state(Path.cwd() / "out" / "libero_spatial", complete=False)
    assert cli.main(argv) == cli.EXIT_OK
    assert [("--resume" in item, _flag(item, "--suite")) for item in ran] == [
        (True, "libero_spatial"), (False, "libero_goal"),
    ]


@pytest.mark.parametrize("states, expected", [
    ({"libero_spatial": True, "libero_goal": True}, "every suite in"),
    ({}, "holds no run to resume"),
])
def test_resume_refuses_a_command_with_nothing_to_continue(home, monkeypatch, capsys, states, expected):
    monkeypatch.setattr(runtime_cli, "check_resume_request", lambda argv: None)
    monkeypatch.setattr(runtime_cli, "check_request", lambda argv: None)
    monkeypatch.setattr(runtime_cli, "main", lambda argv: pytest.fail("a suite ran"))
    argv = _eval_suites(home, "--resume")
    (Path.cwd() / "out").mkdir()
    for suite, complete in states.items():
        _run_state(Path.cwd() / "out" / suite, complete=complete)
    assert cli.main(argv) == cli.EXIT_FAILED
    assert expected in capsys.readouterr().err


def test_resume_refuses_every_suite_before_any_runs_when_one_differs(home, monkeypatch, capsys):
    monkeypatch.setattr(runtime_cli, "check_resume_request",
                        lambda argv: "--resume: this command differs from the run in /x in episodes"
                        if _flag(argv, "--suite") == "libero_goal" else None)
    monkeypatch.setattr(runtime_cli, "main", lambda argv: pytest.fail("a suite ran"))
    argv = _eval_suites(home, "--resume")
    _run_state(Path.cwd() / "out" / "libero_spatial", complete=True)
    _run_state(Path.cwd() / "out" / "libero_goal", complete=False)
    assert cli.main(argv) == cli.EXIT_FAILED
    expected = "libero_goal: --resume: this command differs from the run in /x in episodes"
    assert expected in capsys.readouterr().err


def test_resume_needs_the_output_directory(home, capsys):
    _runtime(home / "sim")
    code = cli.main(["eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/c",
                     "--runtime", str(home / "sim"), "--resume"])
    assert code == cli.EXIT_USAGE
    assert "--resume needs --output-dir" in capsys.readouterr().err


def test_one_suite_always_passes_resume_to_the_runtime(home):
    runtime = _runtime(home / "sim")
    args = _parse("eval", "libero", "libero_10", "--policy", "p.py", "--checkpoint", "/c",
                  "--runtime", str(runtime), "--output-dir", "out", "--resume")
    assert "--resume" in cli.plan_eval(args).argv
