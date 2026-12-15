# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Official LIBERO-Max paired work manifest and SDK-native evaluator process adapter."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roboscope_kit.protocol import ENCODINGS
from roboscope_kit.runtime.benchmark import ProcessSpec, WorkerContext, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root

from .protocol import (
    LIBERO_MAX_BASE_SUITES,
    LIBERO_MAX_EVENTS,
    LIBERO_MAX_MAX_STEPS,
    LIBERO_MAX_SOURCES,
    LIBERO_MAX_TRACKS,
    aggregate_paired_cells,
    case_source,
)


@dataclass(frozen=True)
class LiberoMaxRuntimeConfig:
    upstream_root: Path
    upstream_checksums: Path
    plus_python: Path
    pro_python: Path
    libero_plus_root: Path
    libero_pro_root: Path
    suite: str
    render_backend: str = "egl"
    cpu_threads: int = 1
    policy_encoding: str = "msgpack"
    settle_steps: int = 10

    def __post_init__(self) -> None:
        if self.suite not in LIBERO_MAX_TRACKS:
            raise ValueError(f"unsupported LIBERO-Max track: {self.suite!r}")
        if self.render_backend not in {"egl", "osmesa"}:
            raise ValueError(f"unsupported LIBERO-Max render backend: {self.render_backend}")
        if self.cpu_threads < 1:
            raise ValueError("LIBERO-Max cpu_threads must be positive")
        if self.settle_steps < 0:
            raise ValueError("LIBERO-Max settle_steps cannot be negative")
        if self.policy_encoding not in ENCODINGS:
            raise ValueError(f"LIBERO-Max policy_encoding must be one of {ENCODINGS}")


class LiberoMaxBenchmarkAdapter:
    """Run paired Base/Dynamic LIBERO-Max cases against an SDK Policy process."""

    def __init__(self, config: LiberoMaxRuntimeConfig, rows: Sequence[Mapping[str, Any]]) -> None:
        self.config = config
        self.track = LIBERO_MAX_TRACKS[config.suite]
        self.rows = [dict(row) for row in rows]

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
        command = (
            sys.executable,
            "-m",
            "roboscope_kit.runtime.benchmarks.libero_max.worker",
            "--worker-id",
            str(context.worker_id),
            "--policy-socket",
            str(context.replica_socket),
            "--track",
            self.config.suite,
            "--upstream-root",
            str(self.config.upstream_root),
            "--upstream-checksums",
            str(self.config.upstream_checksums),
            "--plus-python",
            str(self.config.plus_python),
            "--pro-python",
            str(self.config.pro_python),
            "--libero-plus-root",
            str(self.config.libero_plus_root),
            "--libero-pro-root",
            str(self.config.libero_pro_root),
            "--settle-steps",
            str(self.config.settle_steps),
            "--action-representation",
            context.execution_contract.action_representation,
            "--queue-dir",
            str(context.queue_dir),
            "--worker-state-dir",
            str(context.state_dir),
        )
        threads = str(self.config.cpu_threads)
        env = {
            "PYTHONPATH": os.pathsep.join([str(kit_import_root()), str(self.config.upstream_root / "src")]),
            "MUJOCO_GL": self.config.render_backend,
            "PYOPENGL_PLATFORM": self.config.render_backend,
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "ROBOSCOPE_POLICY_ENCODING": self.config.policy_encoding,
            "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if self.config.render_backend == "egl":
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
        }


__all__ = ["LiberoMaxBenchmarkAdapter", "LiberoMaxRuntimeConfig"]
