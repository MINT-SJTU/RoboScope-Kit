# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the official LIBERO-Max paired benchmark adapter."""

from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.selection import Selection, select

from .adapter import LiberoMaxBenchmarkAdapter, LiberoMaxRuntimeConfig
from .protocol import (
    LIBERO_MAX_DEFAULT_QUERY_INTERVAL,
    LIBERO_MAX_TRACKS,
    LIBERO_MAX_WARMUP_STEPS,
    load_track,
    verify_pro_dataset,
    verify_substrate_revisions,
    verify_upstream_tree,
)
from .worker import substrate_environment

RUNTIME_PATHS = (
    "upstream_root",
    "upstream_checksums",
    "plus_python",
    "pro_python",
    "libero_plus_root",
    "libero_pro_root",
    "plus_config_dir",
    "pro_config_dir",
    "pro_data_root",
    "pro_checksums",
)

# Imported in each substrate by `roboscope check`: the source overlay must resolve `libero` to the pinned
# substrate tree and every upstream module the Worker runs must import there.
SUBSTRATE_IMPORT_CHECK = """
import json, libero, libero.libero
from libero.libero import benchmark, get_libero_path
from libero_max.cosmos_integration import CosmosInterventionEnv
from libero_max.env_factory import create_libero_env_with_retry
from libero_max.pro_runtime import wrap_case_env
from libero_max.substrate import load_case_task
import robosuite, mujoco
print(json.dumps({"libero": list(libero.__path__), "bddl_files": get_libero_path("bddl_files")}))
"""


def load_cases(manifest: BenchmarkManifest, suite: str) -> list[dict[str, Any]]:
    return load_track(manifest.runtime_path("upstream_root"), suite)


class LiberoMaxBenchmarkFactory:
    @staticmethod
    def validate_suite(suite: str) -> None:
        if suite not in LIBERO_MAX_TRACKS:
            supported = ", ".join(sorted(LIBERO_MAX_TRACKS))
            raise ValueError(f"libero_max does not support suite {suite!r}; supported suites: {supported}")

    def create(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
    ) -> LiberoMaxBenchmarkAdapter:
        remaining = dict(self.selection(request, manifest).counts)
        rows = []
        for row in load_cases(manifest, request.suite):
            event = str(row["scenario"]["change_type"])
            if remaining.get(event, 0):
                remaining[event] -= 1
                rows.append(row)
        return self._adapter(request.suite, manifest, rows)

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        counts = Counter(str(row["scenario"]["change_type"]) for row in load_cases(manifest, request.suite))
        return select(request, counts)

    def create_probe(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        concurrency: int,
    ) -> LiberoMaxBenchmarkAdapter:
        self.validate_suite(request.suite)
        rows = load_cases(manifest, request.suite)
        items_per_worker = probe_items_per_worker(manifest.defaults)
        count = max(concurrency, items_per_worker * concurrency) if items_per_worker > 0 else concurrency
        return self._adapter(request.suite, manifest, rows[: min(count, len(rows))])

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        runtime = self._runtime(manifest)
        missing = [str(path) for path in runtime.values() if not path.exists()]
        if missing:
            raise RuntimeError(f"LIBERO-Max runtime paths are missing: {', '.join(missing)}")

        verified_files = verify_upstream_tree(runtime["upstream_root"], runtime["upstream_checksums"])
        verified_pro_files = verify_pro_dataset(runtime["pro_data_root"], runtime["pro_checksums"])
        substrates = verify_substrate_revisions(
            {"plus": runtime["libero_plus_root"], "pro": runtime["libero_pro_root"]}
        )
        verified_tracks = {name: len(load_cases(manifest, name)) for name in sorted(LIBERO_MAX_TRACKS)}

        imports: dict[str, Any] = {}
        for source, python, root, config in (
            ("plus", "plus_python", "libero_plus_root", "plus_config_dir"),
            ("pro", "pro_python", "libero_pro_root", "pro_config_dir"),
        ):
            env = substrate_environment(
                upstream_root=runtime["upstream_root"],
                source_root=runtime[root],
                config_dir=runtime[config],
                kit_root=kit_import_root(),
                base=dict(os.environ),
            )
            result = subprocess.run(
                [str(runtime[python]), "-c", SUBSTRATE_IMPORT_CHECK],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            imports[source] = json.loads(result.stdout.strip().splitlines()[-1])
            expected = str((runtime[root] / "libero").resolve())
            if [str(Path(path).resolve()) for path in imports[source]["libero"]] != [expected]:
                raise RuntimeError(
                    f"LIBERO-Max {source} imports libero from {imports[source]['libero']}, not {expected}"
                )

        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "benchmark": "libero_max",
            "paths": [str(path) for path in runtime.values()],
            "verified_tracks": verified_tracks,
            "verified_upstream_files": verified_files,
            "verified_pro_files": verified_pro_files,
            "substrate_revisions": substrates,
            "substrate_imports": imports,
        }

    def _adapter(
        self,
        suite: str,
        manifest: BenchmarkManifest,
        rows: list[dict[str, Any]],
    ) -> LiberoMaxBenchmarkAdapter:
        runtime = self._runtime(manifest)
        defaults = manifest.defaults
        return LiberoMaxBenchmarkAdapter(
            LiberoMaxRuntimeConfig(
                **runtime,
                suite=suite,
                query_interval=int(defaults.get("query_interval", LIBERO_MAX_DEFAULT_QUERY_INTERVAL)),
                render_backend=str(defaults.get("render_backend", "egl")),
                cpu_threads=int(defaults.get("client_cpu_threads", 1)),
                policy_encoding=str(defaults.get("policy_encoding", "msgpack")),
                settle_steps=int(defaults.get("settle_steps", LIBERO_MAX_WARMUP_STEPS)),
            ),
            rows,
        )

    @staticmethod
    def _runtime(manifest: BenchmarkManifest) -> dict[str, Path]:
        return {name: manifest.runtime_path(name) for name in RUNTIME_PATHS}


__all__ = ["LiberoMaxBenchmarkFactory", "load_cases"]
