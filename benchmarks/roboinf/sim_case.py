"""Simulator subprocess: run one native case; communicate only policy inputs.

The simulator interpreter does not import the Kit.
"""

import argparse
import gc
import hashlib
import json
import socket
import sys
from contextlib import nullcontext
from multiprocessing.connection import Connection
from pathlib import Path

import msgpack
import numpy as np
from roboinf_benchmark.contracts import JOINT, ActionChunk, PolicyDescription
from roboinf_benchmark.robotwin import environment_factory
from roboinf_benchmark.runner import run_case
from roboinf_benchmark.suite import load_suite


def main(argv=None, channel=None):
    parser = argparse.ArgumentParser()
    for name in ("data", "robotwin", "case"):
        parser.add_argument("--" + name, required=True)
    for name in ("output", "method"):
        parser.add_argument("--" + name)
    parser.add_argument("--fd", type=int)
    parser.add_argument("--domain", choices=("test", "test_random"), required=True)
    parser.add_argument("--action-spec", choices=(JOINT.name,), default=JOINT.name)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--shadow-receipt", type=Path)
    args = parser.parse_args(argv)
    scenes, cases = load_suite(args.data, args.domain, verify_release=True)
    case = cases[args.case]
    root = Path(args.robotwin).resolve()
    factory = environment_factory(root)
    from joint_runtime import install

    install(root)
    if args.self_test:
        env = factory(scenes[case["task"], case["scene_id"]], case, args.domain)
        try:
            env.observe().checked_copy()
        finally:
            env.close()
        return
    out = Path(args.output).resolve()
    receipt_path = args.shadow_receipt.resolve() if args.shadow_receipt else None
    with (
        nullcontext(channel) if channel is not None else Connection(args.fd)
    ) as channel:

        class Policy:
            def describe(self):
                return PolicyDescription(args.method, args.action_spec)

            def reset(self, ctx):
                channel.send_bytes(msgpack.packb(["reset", ctx.instruction, ctx.seed]))
                if channel.recv_bytes() != b"ok":
                    raise RuntimeError("Policy reset failed")

            def predict(self, obs):
                images = {k: (v.shape, v.tobytes()) for k, v in obs.images.items()}
                channel.send_bytes(
                    msgpack.packb(
                        [
                            "act",
                            obs.action_step,
                            obs.time_sec,
                            images,
                            obs.joint_state.tolist(),
                            None,  # Reserved field in the v1 simulator message.
                        ]
                    )
                )
                return ActionChunk(
                    np.asarray(msgpack.unpackb(channel.recv_bytes())), args.action_spec
                )

        inputs = (
            case,
            scenes[case["task"], case["scene_id"]],
            args.domain,
            factory,
            Policy(),
        )
        if receipt_path:
            from shadow import run_with_recorder

            row, receipt = run_with_recorder(*inputs, seed=0)
        else:
            row = run_case(*inputs, seed=0)
        raw = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
        with out.open("xb") as stream:
            stream.write(raw)
        if receipt_path:
            receipt["prediction_sha256"] = hashlib.sha256(raw).hexdigest()
            with receipt_path.open("x", encoding="utf-8") as stream:
                print(json.dumps(receipt, allow_nan=False), file=stream)
        channel.send_bytes(msgpack.packb(["done", row["action_count"]]))


def serve(fd):
    with Connection(socket.socket(fileno=fd).detach()) as channel:
        while True:
            try:
                args = msgpack.unpackb(channel.recv_bytes(), raw=False)
            except EOFError:
                return
            main(args, channel)
            gc.collect()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve-fd"]:
        serve(int(sys.argv[2]))
    else:
        main()
