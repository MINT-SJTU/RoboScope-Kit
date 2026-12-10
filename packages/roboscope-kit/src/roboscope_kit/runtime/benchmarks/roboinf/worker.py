"""Bind a prediction to physics evidence collected during that same rollout."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from roboscope_kit.client import PolicyClient
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkResult

from .rollout import run_case, simulator


def check_receipt(receipt, cid, domain, digest, task, steps):
    flags = ("task_success", "instruction_success")
    counters = ("action_count", "passive_steps", "physics_steps", "samples")
    if (
        (receipt["case_id"], receipt["domain"], receipt["prediction_sha256"]) != (cid, domain, digest)
        or any(type(receipt[k]) is not bool for k in flags)
        or (receipt["instruction_success"] and not receipt["task_success"])
        or receipt["task"] != task
        or receipt["protocol"] != "roboinf.paper_table.origin_archive.v2"
        or any(type(receipt[k]) is not int for k in counters)
        or steps <= 0
        or receipt["action_count"] != steps
        or receipt["passive_steps"] != 250
        or receipt["physics_steps"] <= 250
        or receipt["samples"] != receipt["physics_steps"] + 1
    ):
        raise ValueError(f"Invalid rollout scoring receipt for {cid}")


def main():
    p = argparse.ArgumentParser()
    for name in (
        "python",
        "sim",
        "data",
        "robotwin",
        "policy-socket",
        "queue-dir",
        "state-dir",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--worker-id", type=int, required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--domain", choices=("test", "test_random"), required=True)
    p.add_argument("--action-spec", choices=("joint14_absolute",), required=True)
    args = p.parse_args()
    predictions = args.output / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    receipts = args.output / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    command = (str(args.python), str(args.sim))
    with PolicyClient(args.policy_socket) as client, simulator(command) as channel:

        def evaluate(item):
            started = time.monotonic()
            cid, task = item.item_id, item.group_id
            output = predictions / f"{cid}.jsonl"
            receipt_path = receipts / f"{cid}.json"
            steps = run_case(
                client, channel,
                [
                    "--case", cid, "--domain", args.domain, "--action-spec", args.action_spec,
                    "--data", str(args.data), "--robotwin", str(args.robotwin), "--method", args.method,
                    "--output", str(output), "--shadow-receipt", str(receipt_path),
                ],
                task,
            )
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
            decision = json.loads(receipt_path.read_bytes())
            check_receipt(decision, cid, args.domain, digest, task, steps)
            tr = decision["task_success"]
            record = EvaluationRecord(cid, tr, steps, time.monotonic() - started, {"task": task, **decision})
            return WorkResult(cid, task, args.worker_id, (record,))

        WorkerLoop(
            worker_id=args.worker_id,
            queue_dir=args.queue_dir,
            state_dir=args.state_dir,
            poll_interval_s=0.05,
            prefer_previous_group=False,
        ).run(evaluate)


if __name__ == "__main__":
    main()
