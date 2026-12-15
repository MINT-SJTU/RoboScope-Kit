# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Factory for the official LIBERO-Max paired benchmark adapter."""

from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.selection import Selection, select

from .adapter import LiberoMaxBenchmarkAdapter, LiberoMaxRuntimeConfig
from .protocol import LIBERO_MAX_TRACKS, load_track, verify_substrate_revisions, verify_upstream_tree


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
        required = (
            runtime["upstream_root"],
            runtime["plus_python"],
            runtime["pro_python"],
            runtime["libero_plus_root"],
            runtime["libero_pro_root"],
            runtime["upstream_checksums"],
        )
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"LIBERO-Max runtime paths are missing: {', '.join(missing)}")
        verified_files = verify_upstream_tree(runtime["upstream_root"], runtime["upstream_checksums"])
        substrates = verify_substrate_revisions(
            {"plus": runtime["libero_plus_root"], "pro": runtime["libero_pro_root"]}
        )

        verified_tracks: dict[str, int] = {}
        for track_name in sorted(LIBERO_MAX_TRACKS):
            verified_tracks[track_name] = len(load_cases(manifest, track_name))

        for label, py_key, root_key in (
            ("plus", "plus_python", "libero_plus_root"),
            ("pro", "pro_python", "libero_pro_root"),
        ):
            subprocess.run(
                [
                    str(runtime[py_key]),
                    "-c",
                    "import robosuite, mujoco, libero.libero; print('ok')",
                ],
                check=True,
                env={
                    "PYTHONPATH": str(runtime[root_key]),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
                },
            )
            _ = label

        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "benchmark": "libero_max",
            "paths": [str(path) for path in required],
            "verified_tracks": verified_tracks,
            "verified_upstream_files": verified_files,
            "substrate_revisions": substrates,
        }

    def _adapter(
        self,
        suite: str,
        manifest: BenchmarkManifest,
        rows: list[dict[str, Any]],
    ) -> LiberoMaxBenchmarkAdapter:
        runtime = self._runtime(manifest)
        return LiberoMaxBenchmarkAdapter(
            LiberoMaxRuntimeConfig(
                upstream_root=runtime["upstream_root"],
                upstream_checksums=runtime["upstream_checksums"],
                plus_python=runtime["plus_python"],
                pro_python=runtime["pro_python"],
                libero_plus_root=runtime["libero_plus_root"],
                libero_pro_root=runtime["libero_pro_root"],
                suite=suite,
                render_backend=str(manifest.defaults.get("render_backend", "egl")),
                cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
                policy_encoding=str(manifest.defaults.get("policy_encoding", "msgpack")),
                settle_steps=int(manifest.defaults.get("settle_steps", 10)),
            ),
            rows,
        )

    @staticmethod
    def _runtime(manifest: BenchmarkManifest) -> dict[str, Path]:
        return {
            name: manifest.runtime_path(name)
            for name in (
                "upstream_root",
                "plus_python",
                "pro_python",
                "libero_plus_root",
                "libero_pro_root",
                "upstream_checksums",
            )
        }


__all__ = ["LiberoMaxBenchmarkFactory", "load_cases"]
