# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Official LIBERO-Max paired work manifest and SDK-native evaluator process adapter."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roboscope_kit.policy import PolicyExecutionContract
from roboscope_kit.protocol import ENCODINGS
from roboscope_kit.runtime.benchmark import ProcessSpec, WorkerContext, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root

from .protocol import (
    LIBERO_MAX_BASE_SUITES,
    LIBERO_MAX_DEFAULT_QUERY_INTERVAL,
    LIBERO_MAX_EVENTS,
    LIBERO_MAX_MAX_STEPS,
    LIBERO_MAX_SOURCES,
    LIBERO_MAX_TRACKS,
    LIBERO_MAX_WARMUP_STEPS,
    aggregate_paired_cells,
    case_source,
)

LIBERO_MAX_ENV_RESOLUTION = 256


@dataclass(frozen=True)
class LiberoMaxRuntimeConfig:
    upstream_root: Path
    upstream_checksums: Path
    plus_python: Path
    pro_python: Path
    libero_plus_root: Path
    libero_pro_root: Path
    plus_config_dir: Path
    pro_config_dir: Path
    pro_data_root: Path
    pro_checksums: Path
    suite: str
    query_interval: int = LIBERO_MAX_DEFAULT_QUERY_INTERVAL
    render_backend: str = "egl"
    cpu_threads: int = 1
    policy_encoding: str = "msgpack"
    settle_steps: int = LIBERO_MAX_WARMUP_STEPS

    def __post_init__(self) -> None:
        if self.suite not in LIBERO_MAX_TRACKS:
            raise ValueError(f"unsupported LIBERO-Max track: {self.suite!r}")
        if self.render_backend not in {"egl", "osmesa"}:
            raise ValueError(f"unsupported LIBERO-Max render backend: {self.render_backend}")
        if self.cpu_threads < 1:
            raise ValueError("LIBERO-Max cpu_threads must be positive")
        if self.settle_steps != LIBERO_MAX_WARMUP_STEPS:
            raise ValueError(f"LIBERO-Max settle_steps is fixed at {LIBERO_MAX_WARMUP_STEPS} warmup steps")
        if type(self.query_interval) is not int or self.query_interval < 1:
            raise ValueError("LIBERO-Max query_interval must be a positive integer")
        if self.policy_encoding not in ENCODINGS:
            raise ValueError(f"LIBERO-Max policy_encoding must be one of {ENCODINGS}")


def env_resolution(image_sizes: Mapping[str, tuple[int, int]]) -> int:
    """Upstream renders both cameras at one square resolution; refuse any other negotiated size."""

    sizes = {
        image_sizes.get(feature, (LIBERO_MAX_ENV_RESOLUTION, LIBERO_MAX_ENV_RESOLUTION))
        for feature in (
            "images.primary",
            "images.wrist",
        )
    }
    if len(sizes) != 1 or (size := next(iter(sizes)))[0] != size[1]:
        raise ValueError(f"LIBERO-Max renders both cameras at one square resolution; got {sorted(sizes)}")
    return int(size[0])


class LiberoMaxBenchmarkAdapter:
    """Run paired Base/Dynamic LIBERO-Max cases against an SDK Policy process."""

    def __init__(self, config: LiberoMaxRuntimeConfig, rows: Sequence[Mapping[str, Any]]) -> None:
        self.config = config
        self.track = LIBERO_MAX_TRACKS[config.suite]
        self.rows = [dict(row) for row in rows]
        self._negotiated_query_interval: int | None = None

    def _resolve_query_interval(self, contract: PolicyExecutionContract) -> int:
        """Select the open-loop query interval from PolicyCapabilities, falling back to manifest default."""

        supported = getattr(contract, "action_chunk_sizes", ())
        if not supported:
            return self.config.query_interval
        if len(supported) == 1:
            return int(supported[0])
        if self.config.query_interval in supported:
            return self.config.query_interval
        return int(supported[-1])

    @property
    def active_query_interval(self) -> int:
        return (
            self._negotiated_query_interval
            if self._negotiated_query_interval is not None
            else self.config.query_interval
        )

    def work_items(self) -> Sequence[WorkItem]:
        # Longest-horizon base suites first so sharded multi-GPU runs stay balanced.
        ordered = sorted(
            self.rows,
            key=lambda r: (
                -LIBERO_MAX_MAX_STEPS.get(str(r["task_suite_name"]), 300),
                case_source(r),
                str(r["case_id"]),
            ),
        )
        items: list[WorkItem] = []
        for ordinal, row in enumerate(ordered):
            cid = str(row["case_id"])
            event = str(row["scenario"]["change_type"])
            items.append(
                WorkItem(
                    ordinal=ordinal,
                    item_id=cid,
                    group_id=event,
                    payload={
                        "case_id": cid,
                        "source": case_source(row),
                        "task_suite_name": str(row["task_suite_name"]),
                        "change_type": event,
                    },
                    expected_results=1,
                )
            )
        return items

    def worker_process(self, context: WorkerContext) -> ProcessSpec:
        c = self.config
        query_interval = self._resolve_query_interval(context.execution_contract)
        if self._negotiated_query_interval is None:
            self._negotiated_query_interval = query_interval
        elif self._negotiated_query_interval != query_interval:
            raise ValueError(
                f"LIBERO-Max workers negotiated conflicting query intervals: "
                f"{self._negotiated_query_interval} vs {query_interval}"
            )
        command = (
            sys.executable,
            "-m",
            "roboscope_kit.runtime.benchmarks.libero_max.worker",
            "--worker-id",
            str(context.worker_id),
            "--policy-socket",
            str(context.replica_socket),
            "--track",
            c.suite,
            "--upstream-root",
            str(c.upstream_root),
            "--upstream-checksums",
            str(c.upstream_checksums),
            "--plus-python",
            str(c.plus_python),
            "--pro-python",
            str(c.pro_python),
            "--libero-plus-root",
            str(c.libero_plus_root),
            "--libero-pro-root",
            str(c.libero_pro_root),
            "--plus-config-dir",
            str(c.plus_config_dir),
            "--pro-config-dir",
            str(c.pro_config_dir),
            "--pro-data-root",
            str(c.pro_data_root),
            "--pro-checksums",
            str(c.pro_checksums),
            "--settle-steps",
            str(c.settle_steps),
            "--query-interval",
            str(query_interval),
            "--resolution",
            str(env_resolution(context.execution_contract.image_sizes)),
            "--action-representation",
            context.execution_contract.action_representation,
            "--queue-dir",
            str(context.queue_dir),
            "--worker-state-dir",
            str(context.state_dir),
        )
        threads = str(c.cpu_threads)
        env = {
            "PYTHONPATH": str(kit_import_root()),
            "MUJOCO_GL": c.render_backend,
            "PYOPENGL_PLATFORM": c.render_backend,
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "ROBOSCOPE_POLICY_ENCODING": c.policy_encoding,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if c.render_backend == "egl":
            env["CUDA_VISIBLE_DEVICES"] = str(context.gpu_device)
        return ProcessSpec(command=command, env=env)

    def _collect_cells(
        self, results: Sequence[WorkResult]
    ) -> tuple[dict[str, tuple[str, str, str]], set[str], dict[tuple[str, str, str], list[int]]]:
        expected = {
            str(row["case_id"]): (
                case_source(row),
                str(row["task_suite_name"]),
                str(row["scenario"]["change_type"]),
            )
            for row in self.rows
        }
        seen: set[str] = set()
        cells: dict[tuple[str, str, str], list[int]] = {}
        for result in results:
            for record in result.records:
                cid = record.record_id
                meta = record.metadata
                if cid not in expected or cid in seen:
                    raise ValueError(f"unexpected or duplicate LIBERO-Max case: {cid!r}")
                exp_source, exp_suite, exp_event = expected[cid]
                if (
                    meta.get("case_id") != cid
                    or meta.get("source") != exp_source
                    or meta.get("task_suite_name") != exp_suite
                    or meta.get("change_type") != exp_event
                    or meta.get("paired_audit_passed") is not True
                    or meta.get("query_interval") != self.active_query_interval
                ):
                    raise ValueError(f"invalid paired audit metadata for LIBERO-Max case {cid!r}")
                base_ok = meta.get("control_success")
                dyn_ok = meta.get("intervention_success")
                trig = meta.get("trigger_reached")
                resp = meta.get("response_query_reached")
                if (
                    type(record.success) is not bool
                    or type(base_ok) is not bool
                    or type(dyn_ok) is not bool
                    or type(trig) is not bool
                    or type(resp) is not bool
                    or record.success != dyn_ok
                    or (resp and not trig)
                ):
                    raise ValueError(f"invalid paired outcome booleans for LIBERO-Max case {cid!r}")
                if (
                    exp_source not in LIBERO_MAX_SOURCES
                    or exp_suite not in LIBERO_MAX_BASE_SUITES
                    or exp_event not in LIBERO_MAX_EVENTS
                ):
                    raise ValueError(f"out-of-protocol dimensions for LIBERO-Max case {cid!r}")
                seen.add(cid)
                acc = cells.setdefault((exp_source, exp_suite, exp_event), [0, 0, 0, 0, 0, 0])
                acc[0] += 1
                acc[1] += int(base_ok)
                acc[2] += int(dyn_ok)
                acc[3] += int(base_ok and not dyn_ok)
                acc[4] += int(trig)
                acc[5] += int(resp)
        return expected, seen, cells

    def aggregate(self, results: Sequence[WorkResult]) -> dict[str, Any]:
        expected, seen, cells = self._collect_cells(results)
        if seen != expected.keys():
            raise ValueError(
                f"incomplete LIBERO-Max workload: completed {len(seen)}/{len(expected)} paired cases"
            )
        return aggregate_paired_cells(cells, formal_target=self.track.expected_cases)

    def aggregate_partial(self, results: Sequence[WorkResult]) -> dict[str, Any]:
        """Report one shard's validated paired cell counts; rates are computed after shard merge."""

        expected, _seen, cells = self._collect_cells(results)
        serialized = {
            f"{src}|{suite}|{event}": {
                "source": src,
                "task_suite_name": suite,
                "change_type": event,
                "cases": vals[0],
                "base_success": vals[1],
                "dynamic_success": vals[2],
                "regressed": vals[3],
                "triggered": vals[4],
                "response_reached": vals[5],
            }
            for (src, suite, event), vals in sorted(cells.items())
        }
        return {
            "partial": True,
            "formal": False,
            "track": self.config.suite,
            "expected_cases": len(expected),
            "formal_target": self.track.expected_cases,
            "cells": serialized,
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "adapter": type(self).__name__,
            "benchmark": "libero_max",
            "suite": self.config.suite,
            "protocol": "libero-max-v1",
            "bound_hint": "gpu_infer",
            "formal": len(self.rows) == self.track.expected_cases,
            "planned_cases": len(self.rows),
            "render_backend": self.config.render_backend,
            "policy_encoding": self.config.policy_encoding,
            "query_interval": self.active_query_interval,
            "warmup_steps": self.config.settle_steps,
        }


__all__ = ["LiberoMaxBenchmarkAdapter", "LiberoMaxRuntimeConfig"]
