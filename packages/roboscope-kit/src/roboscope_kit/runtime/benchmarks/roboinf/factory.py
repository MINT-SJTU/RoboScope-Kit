"""RoboInF v1.0.0 clear suite factory and per-case accounting."""

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from statistics import mean

from roboscope_kit.runtime.benchmark import ProcessSpec, WorkItem
from roboscope_kit.runtime.benchmark.autotune import probe_items_per_worker
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root
from roboscope_kit.runtime.benchmark.selection import select


def cases(manifest):
    data = manifest.runtime_path("data")
    raw = (data / "evaluation/test-cases.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "9a88101906acce3ecc55011121bd012e85047ba4a9b75f9e7a670309d7d0951b":
        raise ValueError("RoboInF test cases do not match the release")
    return list(map(json.loads, raw.splitlines()))


class Adapter:
    def __init__(self, manifest, rows, suite):
        self.manifest = manifest
        self.rows = rows
        self.suite = suite

    def work_items(self):
        budgets = self.manifest.benchmark_protocols["roboinf"]["task_budgets"]
        # Select cases in release order first. Change only their dispatch order.
        rows = sorted(self.rows, key=lambda r: -budgets[r["task"]])
        return [WorkItem(i, r["case_id"], r["task"], {}, 1) for i, r in enumerate(rows)]

    def metadata(self):
        return {
            "adapter": type(self).__name__,
            "benchmark": "roboinf",
            "suite": self.suite,
            "protocol": "roboinf-test-v1",
            "formal": len(self.rows) == 861,
        }

    def worker_process(self, context):
        m = self.manifest
        args = {
            "python": m.runtime_path("python"),
            "sim": m.runtime_path("launcher"),
            "robotwin": m.runtime_path("robotwin"),
            "data": m.runtime_path("data"),
            "policy-socket": context.replica_socket,
            "worker-id": context.worker_id,
            "state-dir": context.state_dir,
            "output": context.output_dir,
            "queue-dir": context.queue_dir,
            "method": context.execution_contract.policy_name or "policy",
            "domain": self.suite,
            "action-spec": context.execution_contract.action_representation.removeprefix("roboinf."),
        }
        return ProcessSpec(
            command=(
                sys.executable,
                "-m",
                "roboscope_kit.runtime.benchmarks.roboinf.worker",
                *(arg for k, v in args.items() for arg in ("--" + k, str(v))),
            ),
            env={
                "CUDA_VISIBLE_DEVICES": str(context.gpu_device),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": os.pathsep.join([str(kit_import_root()), str(m.runtime_path("source"))]),
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            },
        )

    def _collect_by_task(self, results):
        expected = {r["case_id"]: r["task"] for r in self.rows}
        seen = set()
        by_task = defaultdict(list)
        for result in results:
            for r in result.records:
                task = r.metadata["task"]
                if (
                    expected.get(r.record_id) != task
                    or r.record_id in seen
                    or r.metadata["domain"] != self.suite
                    or r.metadata["case_id"] != r.record_id
                    or type(r.success) is not bool
                    or r.success != r.metadata["task_success"]
                    or type(r.metadata["instruction_success"]) is not bool
                ):
                    raise ValueError("Invalid or repeated RoboInF case")
                seen.add(r.record_id)
                by_task[task].append((r.success, r.success and r.metadata["instruction_success"]))
        return expected, seen, by_task

    def aggregate(self, results):
        expected, seen, by_task = self._collect_by_task(results)
        if seen != expected.keys():
            raise ValueError("Incomplete RoboInF workload")
        tasks = {
            k: {"cases": len(v), "TR": mean(p[0] for p in v), "JR": mean(p[1] for p in v)}
            for k, v in sorted(by_task.items())
        }
        return {
            "tasks": tasks,
            "formal": len(seen) == 861,
            **{"macro_" + k: mean(r[k] for r in tasks.values()) for k in ("TR", "JR")},
        }

    def aggregate_partial(self, results):
        """Report one shard's validated case counts; macro rates wait until every shard is merged."""
        expected, _seen, by_task = self._collect_by_task(results)
        tasks = {
            k: {
                "cases": len(v),
                "successes": sum(p[0] for p in v),
                "joint_successes": sum(p[1] for p in v),
            }
            for k, v in sorted(by_task.items())
        }
        return {
            "partial": True,
            "formal": False,
            "expected_cases": len(expected),
            "tasks": tasks,
        }


class Factory:
    @staticmethod
    def validate_suite(suite):
        if suite not in ("test", "test_random"):
            raise ValueError("Expected test or test_random")

    def create(self, request, manifest):
        remaining = dict(self.selection(request, manifest).counts)
        rows = []
        for row in cases(manifest):
            if remaining.get(row["task"], 0):
                remaining[row["task"]] -= 1
                rows.append(row)
        return Adapter(manifest, rows, request.suite)

    def selection(self, request, manifest):
        self.validate_suite(request.suite)
        return select(request, Counter(row["task"] for row in cases(manifest)))

    def create_probe(self, request, manifest, concurrency):
        self.validate_suite(request.suite)
        rows = cases(manifest)
        items_per_worker = probe_items_per_worker(manifest.defaults)
        count = max(concurrency, items_per_worker * concurrency) if items_per_worker > 0 else concurrency
        return Adapter(manifest, rows[: min(count, len(rows))], request.suite)

    def self_test(self, manifest, output_dir):
        row = cases(manifest)[0]
        args = [
            str(manifest.runtime_path("python")),
            str(manifest.runtime_path("launcher")),
            "--self-test",
            "--case",
            row["case_id"],
            "--data",
            str(manifest.runtime_path("data")),
            "--robotwin",
            str(manifest.runtime_path("robotwin")),
        ]
        for domain in ("test", "test_random"):
            subprocess.run(
                [*args, "--domain", domain],
                check=True,
                env={**os.environ, "PYTHONPATH": str(manifest.runtime_path("source"))},
            )
        return {
            "benchmark": "roboinf",
            "reset_and_render": {d: row["case_id"] for d in ("test", "test_random")},
        }
