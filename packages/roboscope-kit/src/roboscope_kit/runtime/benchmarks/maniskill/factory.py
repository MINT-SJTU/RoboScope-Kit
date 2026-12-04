# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0
"""Factory for manifest-configured ManiSkill task suites."""

from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
from roboscope_kit.runtime.benchmark.rerun import RerunAdapter, select_rerun
from roboscope_kit.runtime.benchmark.selection import Selection, select
from roboscope_kit.runtime.benchmark.vulkan import nvidia_vulkan_icd_env

from .adapter import ManiSkillBenchmarkAdapter, ManiSkillRuntimeConfig, ensure_maniskill_assets
from .profile import self_test_profiles, validate_profiles, vector_envs


class ManiSkillBenchmarkFactory:
    def __init__(self) -> None:
        self._prepared_assets: set[tuple[Path, frozenset[str]]] = set()

    @staticmethod
    def validate_suite(suite: str) -> None:
        # Manifest validation owns the task list; custom manifests need no SDK edit.
        if not isinstance(suite, str) or not suite:
            raise ValueError("ManiSkill requires a nonempty suite name")

    def prepare_runtime(
        self,
        request: BenchmarkRunRequest,
        manifest: BenchmarkManifest,
        *,
        all_suite_profiles: bool = False,
    ) -> None:
        """Prepare missing task assets once before Policy loading, probing, or timing."""

        profiles = self._profiles(request, manifest)
        if not all_suite_profiles:
            counts = self.selection(request, manifest).counts
            profiles = tuple(profile for profile in profiles if profile["profile_id"] in counts)
            if request.quick_test and profiles:
                profiles = (profiles[0],)
        task_ids = frozenset(profile["task_id"] for profile in profiles)
        key = (manifest.path.resolve(), task_ids)
        if key in self._prepared_assets:
            return
        ensure_maniskill_assets(
            python=manifest.runtime_path("python"),
            manifest_path=manifest.path,
            runtime_home=manifest.runtime_path("home"),
            asset_dir=manifest.runtime_path("asset_dir"),
            profiles=profiles,
            stream_progress=True,
        )
        self._prepared_assets.add(key)

    def create_rerun(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest,
        failed_record_ids: tuple[str, ...],
    ) -> RerunAdapter:
        adapter = self.create(request, manifest)
        rerun = select_rerun(adapter, failed_record_ids, lambda item: [
            (f"{item.group_id}-episode-{item.payload['episode_start'] + lane:06d}-seed-{seed}",
             dict(item.payload))
            for lane, seed in enumerate(item.payload["seeds"])
        ], granularity="vector_group")
        chosen = {item.group_id for item in rerun.items}
        profiles = tuple(
            {**profile, "seeds": [
                seed for item in rerun.items if item.group_id == profile["profile_id"]
                for seed in item.payload["seeds"]
            ]}
            for profile in adapter.config.profiles if profile["profile_id"] in chosen
        )
        if profiles:
            adapter.config = replace(adapter.config, profiles=profiles, rerun_items=rerun.items)
        return rerun

    def prepare_rerun_runtime(self, request, manifest, failed_record_ids):
        adapter = self.create_rerun(request, manifest, failed_record_ids)
        if adapter.items:
            adapter.adapter._ensure_assets()
            key = (manifest.path.resolve(), frozenset(
                profile["task_id"] for profile in adapter.config.profiles
            ))
            self._prepared_assets.add(key)

    def create(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest,
    ) -> ManiSkillBenchmarkAdapter:
        profiles = self._profiles(request, manifest)
        expected_ids = tuple(profile["profile_id"] for profile in profiles)
        width = vector_envs(self._protocol(manifest))
        counts = self.selection(request, manifest).counts
        profiles = tuple(profile for profile in profiles if profile["profile_id"] in counts)
        if request.quick_test:
            # One original vector group, preserving states from the full workload.
            profiles = ({**profiles[0], "seeds": profiles[0]["seeds"][:width]},)
        else:
            profiles = tuple(
                self._limit(profile, counts[profile["profile_id"]], width) for profile in profiles
            )
        return self._adapter(request, manifest, profiles, expected_ids)

    def selection(self, request: BenchmarkRunRequest, manifest: BenchmarkManifest) -> Selection:
        self.validate_suite(request.suite)
        profiles = self._profiles(request, manifest)
        full = {profile["profile_id"]: int(profile["episodes_per_task"]) for profile in profiles}
        width = vector_envs(self._protocol(manifest))
        return select(request, full, quick_episodes=width, multiple=width)

    def create_probe(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest, concurrency: int,
    ) -> ManiSkillBenchmarkAdapter:
        profiles = self._profiles(request, manifest)
        expected_ids = tuple(profile["profile_id"] for profile in profiles)
        vector_size = vector_envs(self._protocol(manifest))
        groups = max(len(profiles), concurrency * max(1, probe_items_per_worker(manifest.defaults)))
        count = max(
            int(manifest.defaults.get("probe_episodes_per_task", 1)),
            vector_size * math.ceil(groups / len(profiles)),
        )
        count = vector_size * math.ceil(count / vector_size)
        # Probes run every profile, also one that --tasks leaves out and that has fewer episodes.
        limited = tuple(
            self._limit(
                profile,
                request.episodes if request.tasks is None or request.episodes is None
                else min(request.episodes, profile["episodes_per_task"]),
                vector_size,
            )
            for profile in profiles
        )
        probes = tuple({**profile, "seeds": profile["seeds"][:count]} for profile in limited)
        return self._adapter(request, manifest, probes, expected_ids)

    def self_test(self, manifest: BenchmarkManifest, output_dir: Path) -> dict[str, Any]:
        self_test_profiles(self._protocol(manifest))
        python = manifest.runtime_path("python")
        if not python.is_file():
            raise FileNotFoundError(f"ManiSkill runtime Python is missing: {python}")
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / "runtime-validation.json"
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(kit_import_root())
        environment["PYTHONNOUSERSITE"] = "1"
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["HOME"] = str(manifest.runtime_path("home"))
        environment["MS_ASSET_DIR"] = str(manifest.runtime_path("asset_dir"))
        environment.update(nvidia_vulkan_icd_env(environment))
        log = output_dir / "runtime-validation.log"
        try:
            result = subprocess.run(
                [
                    str(python), "-P", "-m", "roboscope_kit.runtime.benchmarks.maniskill.worker",
                    "--benchmark-manifest", str(manifest.path),
                    "--self-test", "--self-test-output", str(destination),
                ],
                capture_output=True, text=True, env=environment, timeout=300, check=False,
            )
        except subprocess.TimeoutExpired as error:
            log.write_bytes(b"".join(
                part.encode("utf-8") if isinstance(part, str) else part or b""
                for part in (error.stdout, error.stderr)
            ))
            raise RuntimeError(f"ManiSkill simulator self-test timed out; see {log}") from error
        log.write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"ManiSkill simulator self-test failed; see {log}: "
                               + (result.stderr or result.stdout)[-3000:])
        if not destination.is_file():
            raise RuntimeError(f"ManiSkill simulator produced no self-test result; see {log}")
        return json.loads(destination.read_text(encoding="utf-8"))

    @staticmethod
    def _protocol(manifest: BenchmarkManifest) -> dict[str, Any]:
        if "envs_per_worker" in manifest.defaults:
            raise ValueError("ManiSkill vector width belongs in protocol.vector_envs, not defaults")
        return manifest.benchmark_protocols.get(BenchmarkName.MANISKILL, {})

    def _profiles(
        self, request: BenchmarkRunRequest, manifest: BenchmarkManifest,
    ) -> tuple[dict[str, Any], ...]:
        self.validate_suite(request.suite)
        manifest.validate_request(BenchmarkName.MANISKILL, request.suite)
        return validate_profiles(self._protocol(manifest), request.suite)

    @staticmethod
    def _limit(profile: dict[str, Any], count: int | None, width: int) -> dict[str, Any]:
        count = profile["episodes_per_task"] if count is None else count
        if not 1 <= count <= int(profile["episodes_per_task"]):
            raise ValueError(f"ManiSkill episode count exceeds profile {profile['profile_id']!r}")
        if count % width:
            raise ValueError("ManiSkill reduced episodes must preserve complete protocol vector groups")
        return {**profile, "seeds": profile["seeds"][:count]}

    def _adapter(
        self,
        request: BenchmarkRunRequest, manifest: BenchmarkManifest,
        profiles: tuple[dict[str, Any], ...], expected_ids: tuple[str, ...],
    ) -> ManiSkillBenchmarkAdapter:
        manifest_key = manifest.path.resolve()
        task_ids = frozenset(profile["task_id"] for profile in profiles)
        prepared = any(
            path == manifest_key and task_ids.issubset(covered)
            for path, covered in self._prepared_assets
        )
        return ManiSkillBenchmarkAdapter(ManiSkillRuntimeConfig(
            python=manifest.runtime_path("python"), manifest_path=manifest.path,
            runtime_home=manifest.runtime_path("home"), asset_dir=manifest.runtime_path("asset_dir"),
            suite=request.suite, profiles=profiles, expected_profile_ids=expected_ids,
            envs_per_worker=vector_envs(manifest.benchmark_protocols[BenchmarkName.MANISKILL]),
            policy_batch_size=int(manifest.defaults.get("policy_batch_size", 1)),
            cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
            assets_prepared=prepared,
        ))
