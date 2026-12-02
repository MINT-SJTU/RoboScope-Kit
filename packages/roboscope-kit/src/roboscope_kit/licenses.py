# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""License terms a user accepts once before a benchmark's simulator is built, and the record of it.

``roboscope build`` asks for them, the benchmark's build script records them in the runtime directory, and the
benchmark's Workers read that record, so an evaluation needs no setting of its own.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from roboscope_kit.benchmark_specs import BenchmarkName

ACCEPT_OPTION = "--accept-licenses"
ACCEPTED_NAME = "accepted-licenses.json"


@dataclass(frozen=True)
class License:
    """Terms to accept; ``accept_env`` is the vendor's own variable that accepts them, set to Y or YES."""

    id: str
    name: str
    url: str
    accept_env: str | None = None


BENCHMARK_LICENSES: dict[BenchmarkName, tuple[License, ...]] = {
    BenchmarkName.BEHAVIOR: (
        License(
            id="nvidia-omniverse",
            name="NVIDIA Omniverse License Agreement (Isaac Sim)",
            url="https://docs.isaacsim.omniverse.nvidia.com/latest/common/"
            "NVIDIA_Omniverse_License_Agreement.html",
            accept_env="OMNI_KIT_ACCEPT_EULA",
        ),
        License(
            id="behavior-data-bundle",
            name="BEHAVIOR Data Bundle License Agreement (non-commercial academic use)",
            url="https://behavior.stanford.edu/",
        ),
    ),
    BenchmarkName.RLBENCH: (
        License(
            id="coppeliasim-edu",
            name="CoppeliaSim Edu License (educational and non-commercial use)",
            url="https://www.coppeliarobotics.com/helpFiles/en/licensing.htm",
        ),
        License(
            id="rlbench",
            name="RLBench License (Imperial College London, non-commercial research)",
            url="https://github.com/stepjam/RLBench/blob/master/LICENSE",
        ),
    ),
    BenchmarkName.ROBODOJO: (
        License(
            id="nvidia-omniverse",
            name="NVIDIA Omniverse License Agreement (Isaac Sim)",
            url="https://docs.isaacsim.omniverse.nvidia.com/latest/common/"
            "NVIDIA_Omniverse_License_Agreement.html",
            accept_env="OMNI_KIT_ACCEPT_EULA",
        ),
    ),
}


def _recorded(install_dir: Path) -> dict[str, dict]:
    """The records by license id; none when the file is absent or is not one this module wrote."""

    try:
        value = json.loads((install_dir / ACCEPTED_NAME).read_text(encoding="utf-8"))
        return {item["id"]: item for item in value["licenses"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def pending_licenses(
    benchmark: BenchmarkName, install_dir: Path, environ: Mapping[str, str] | None = None
) -> list[License]:
    """The benchmark's licenses accepted neither in ``install_dir`` nor through their variable."""

    environ = os.environ if environ is None else environ
    recorded = _recorded(install_dir)
    return [
        item for item in BENCHMARK_LICENSES.get(benchmark, ())
        if recorded.get(item.id, {}).get("url") != item.url
        and not (item.accept_env and environ.get(item.accept_env, "").upper() in {"Y", "YES"})
    ]


def record_licenses(benchmark: BenchmarkName, install_dir: Path) -> None:
    """Record every license of ``benchmark`` as accepted, keeping the time of an earlier acceptance."""

    recorded = _recorded(install_dir)
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for item in BENCHMARK_LICENSES.get(benchmark, ()):
        if recorded.get(item.id, {}).get("url") != item.url:
            recorded[item.id] = {"id": item.id, "name": item.name, "url": item.url, "accepted_at": now}
    install_dir.mkdir(parents=True, exist_ok=True)
    path = install_dir / ACCEPTED_NAME
    staging = path.with_name(f".{path.name}.{os.getpid()}")
    staging.write_text(json.dumps({"licenses": list(recorded.values())}, indent=2) + "\n", encoding="utf-8")
    os.replace(staging, path)


def accept_environment(benchmark: BenchmarkName) -> dict[str, str]:
    """The variables that tell the vendor's software about licenses the user has accepted."""

    return {item.accept_env: "YES" for item in BENCHMARK_LICENSES.get(benchmark, ()) if item.accept_env}


def describe(licenses: Sequence[License]) -> str:
    return "\n".join(f"  {item.name}:\n  {item.url}" for item in licenses)


def how_to_accept(
    licenses: Sequence[License],
    command: str,
    target: Path | str | None = None,
    *,
    interactive_hint: bool = False,
    accepted_file: Path | None = None,
) -> str:
    """The terms and the ways to accept them; ``command`` takes ``--accept-licenses`` before ``target``."""

    variables = " ".join(f"{item.accept_env}=YES" for item in licenses if item.accept_env)
    suffix = f" {shlex.quote(str(target))}" if target is not None else ""
    full_command = f"{command} {ACCEPT_OPTION}{suffix}"
    alternatives = []
    if variables:
        alternatives.append(f"set {variables}")
    if interactive_hint:
        alternatives.append("re-run in an interactive terminal to confirm")
    tail = f"\nor {', or '.join(alternatives)}." if alternatives else "."
    saved = (
        f" Acceptance is saved in {accepted_file} for future builds and evaluations."
        if accepted_file else ""
    )
    return (
        f"Read these license terms:\n{describe(licenses)}\n"
        f"To accept them, run:\n  {full_command}{tail}{saved}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """For build scripts: record the licenses when they are accepted, refuse otherwise."""

    parser = argparse.ArgumentParser(prog="python -m roboscope_kit.licenses", allow_abbrev=False)
    parser.add_argument("benchmark", type=BenchmarkName)
    parser.add_argument("install_dir", type=Path)
    parser.add_argument(ACCEPT_OPTION, action="store_true", dest="accept")
    args = parser.parse_args(argv)
    pending = [] if args.accept else pending_licenses(args.benchmark, args.install_dir)
    if pending:
        message = how_to_accept(
            pending, "build-runtime.sh", args.install_dir, accepted_file=args.install_dir / ACCEPTED_NAME,
        )
        name = args.benchmark.value
        print(
            f"{name}: building {name} requires accepting third-party license terms "
            f"(build-runtime.sh does not prompt interactively). Nothing was downloaded.\n{message}",
            file=sys.stderr,
        )
        return 3
    record_licenses(args.benchmark, args.install_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
