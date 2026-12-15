# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Run paired Base/Dynamic LIBERO-Max cases with source-isolated plus/pro substrates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from roboscope_kit import EpisodeContext, Observation, PolicyClient
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.kit_path import kit_import_root

from ..mujoco_egl import select_mujoco_egl_device
from .protocol import (
    LIBERO_MAX_MAX_STEPS,
    LIBERO_MAX_QUERY_INTERVAL,
    case_source,
    load_track,
    verify_upstream_tree,
)

LIBERO_MAX_DELTA_ACTION = "libero.delta-eef-v1"
LIBERO_MAX_ABSOLUTE_ACTION = "libero.absolute-eef-v1"
LIBERO_DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def _build_observation(
    episode_id: str,
    step: int,
    raw_obs: dict[str, Any],
    instruction: str,
) -> Observation:
    primary = np.ascontiguousarray(raw_obs["agentview_image"], dtype=np.uint8)
    wrist = np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"], dtype=np.uint8)
    proprio = np.concatenate(
        [
            np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32).reshape(3),
            np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float32).reshape(4),
            np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2),
            np.asarray(raw_obs["robot0_joint_pos"], dtype=np.float32).reshape(7),
        ]
    ).astype(np.float32, copy=False)
    return Observation(
        episode_id=episode_id,
        step=step,
        timestamp_s=time.time(),
        features={
            "images.primary": primary,
            "images.wrist": wrist,
            "state.proprioception": proprio,
            "language.instruction": instruction,
        },
    )


def _execute_pair_in_substrate(
    case: dict[str, Any],
    *,
    policy_socket: Path,
    settle_steps: int,
    action_representation: str,
) -> dict[str, Any]:
    """Execute one paired (control + intervention) case inside an isolated plus/pro substrate."""

    if os.environ.get("MUJOCO_GL") == "egl":
        select_mujoco_egl_device()

    from libero_max.events import build_event_controller  # type: ignore[import-not-found]
    from libero_max.scenarios import create_case_env  # type: ignore[import-not-found]

    cid = str(case["case_id"])
    suite = str(case["task_suite_name"])
    src = case_source(case)
    max_steps = LIBERO_MAX_MAX_STEPS[suite]
    query_interval = LIBERO_MAX_QUERY_INTERVAL[suite]

    def run_arm(arm: str) -> dict[str, Any]:
        env, init_state, instruction = create_case_env(case)
        event_ctrl = build_event_controller(case["scenario"]) if arm == "intervention" else None
        ep_id = f"{cid}--{arm}"
        executed_actions: list[list[float]] = []
        query_digests: dict[int, str] = {}
        success = False
        trigger_step: int | None = None
        response_reached = False
        pending: np.ndarray = np.empty((0, 7), dtype=np.float32)

        try:
            with PolicyClient(policy_socket, timeout_s=300.0) as client:
                client.reset(
                    EpisodeContext(
                        episode_id=ep_id,
                        task_id=f"{suite}/{cid}",
                        metadata={"arm": arm, "case_id": cid, "source": src},
                    )
                )
                try:
                    env.reset()
                    obs = env.set_init_state(init_state)
                    for _ in range(settle_steps):
                        obs, _rew, _done, _info = env.step(LIBERO_DUMMY_ACTION)

                    if action_representation == LIBERO_MAX_ABSOLUTE_ACTION:
                        ctrl = getattr(env.env.robots[0], "controller", None)
                        if ctrl is not None and hasattr(ctrl, "use_delta"):
                            ctrl.use_delta = False

                    for step in range(max_steps):
                        if (
                            event_ctrl is not None
                            and trigger_step is None
                            and event_ctrl.should_trigger(env, obs, step)
                        ):
                            event_ctrl.apply(env, obs, step)
                            trigger_step = step

                        if not pending.size or step % query_interval == 0:
                            req = _build_observation(ep_id, step, obs, instruction)
                            chunk = np.asarray(client.act(req).actions, dtype=np.float32)
                            chunk = chunk.reshape(1, -1) if chunk.ndim == 1 else chunk
                            pending = chunk[:query_interval]
                            query_digests[step] = hashlib.sha256(pending.tobytes()).hexdigest()
                            if trigger_step is not None and step >= trigger_step:
                                response_reached = True

                        act = pending[0].astype(np.float64).tolist()
                        pending = pending[1:]
                        executed_actions.append(act)
                        obs, _rew, done, info = env.step(act)
                        if done:
                            success = bool(info.get("success", True)) if isinstance(info, dict) else True
                            break
                finally:
                    client.end_episode(ep_id)
        finally:
            env.close()

        return {
            "arm": arm,
            "success": success,
            "steps": len(executed_actions),
            "executed_actions": executed_actions,
            "query_digests": query_digests,
            "trigger_step": trigger_step,
            "response_reached": response_reached,
        }

    t0 = time.perf_counter()
    control = run_arm("control")
    dynamic = run_arm("intervention")
    elapsed_s = time.perf_counter() - t0

    trigger_step = dynamic["trigger_step"]
    trigger_reached = trigger_step is not None
    cutoff = trigger_step if trigger_reached else dynamic["steps"]
    prefix_match = control["executed_actions"][:cutoff] == dynamic["executed_actions"][:cutoff] and all(
        control["query_digests"].get(s) == digest
        for s, digest in dynamic["query_digests"].items()
        if s < cutoff
    )
    return {
        "case_id": cid,
        "source": src,
        "task_suite_name": suite,
        "change_type": str(case["scenario"]["change_type"]),
        "control_success": bool(control["success"]),
        "intervention_success": bool(dynamic["success"]),
        "trigger_reached": bool(trigger_reached),
        "response_query_reached": bool(dynamic["response_reached"]),
        "prefix_steps": int(cutoff),
        "paired_audit_passed": bool(prefix_match),
        "steps": int(control["steps"] + dynamic["steps"]),
        "elapsed_s": float(elapsed_s),
    }


def _run_case_subprocess(
    case: dict[str, Any],
    *,
    python_bin: Path,
    libero_root: Path,
    upstream_root: Path,
    policy_socket: Path,
    settle_steps: int,
    action_representation: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="libero-max-case-") as tmpdir:
        case_file = Path(tmpdir) / "case.json"
        out_file = Path(tmpdir) / "result.json"
        case_file.write_text(json.dumps(case), encoding="utf-8")
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                [str(libero_root), str(upstream_root / "src"), str(kit_import_root())]
            ),
            "LIBERO_HOME": str(libero_root),
            "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        subprocess.run(
            [
                str(python_bin),
                "-m",
                "roboscope_kit.runtime.benchmarks.libero_max.worker",
                "--run-single-case",
                str(case_file),
                "--single-output",
                str(out_file),
                "--policy-socket",
                str(policy_socket),
                "--settle-steps",
                str(settle_steps),
                "--action-representation",
                action_representation,
            ],
            check=True,
            env=env,
        )
        return json.loads(out_file.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-single-case", type=Path)
    parser.add_argument("--single-output", type=Path)
    parser.add_argument("--worker-id", type=int)
    parser.add_argument("--policy-socket", type=Path, required=True)
    parser.add_argument("--track")
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--upstream-checksums", type=Path)
    parser.add_argument("--plus-python", type=Path)
    parser.add_argument("--pro-python", type=Path)
    parser.add_argument("--libero-plus-root", type=Path)
    parser.add_argument("--libero-pro-root", type=Path)
    parser.add_argument("--settle-steps", type=int, default=10)
    parser.add_argument(
        "--action-representation",
        choices=(LIBERO_MAX_DELTA_ACTION, LIBERO_MAX_ABSOLUTE_ACTION),
        default=LIBERO_MAX_DELTA_ACTION,
    )
    parser.add_argument("--queue-dir", type=Path)
    parser.add_argument("--worker-state-dir", type=Path)
    parser.add_argument("--poll-interval", type=float, default=0.05)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.run_single_case is not None:
        if args.single_output is None:
            raise SystemExit("--run-single-case requires --single-output")
        case = json.loads(args.run_single_case.read_text(encoding="utf-8"))
        outcome = _execute_pair_in_substrate(
            case,
            policy_socket=args.policy_socket,
            settle_steps=args.settle_steps,
            action_representation=args.action_representation,
        )
        args.single_output.write_text(json.dumps(outcome), encoding="utf-8")
        return 0

    if (
        args.worker_id is None
        or args.queue_dir is None
        or args.upstream_root is None
        or args.upstream_checksums is None
        or args.track is None
        or args.plus_python is None
        or args.pro_python is None
        or args.libero_plus_root is None
        or args.libero_pro_root is None
    ):
        raise SystemExit("missing required worker arguments for LIBERO-Max")

    verify_upstream_tree(args.upstream_root, args.upstream_checksums)
    by_id = {str(c["case_id"]): c for c in load_track(args.upstream_root, args.track)}

    def run_item(item: WorkItem) -> WorkResult:
        cid = str(item.payload["case_id"])
        case = by_id[cid]
        src = case_source(case)
        outcome = _run_case_subprocess(
            case,
            python_bin=args.plus_python if src == "plus" else args.pro_python,
            libero_root=args.libero_plus_root if src == "plus" else args.libero_pro_root,
            upstream_root=args.upstream_root,
            policy_socket=args.policy_socket,
            settle_steps=args.settle_steps,
            action_representation=args.action_representation,
        )
        record = EvaluationRecord(
            record_id=cid,
            success=bool(outcome["intervention_success"]),
            steps=int(outcome["steps"]),
            elapsed_s=float(outcome["elapsed_s"]),
            metadata={
                "case_id": cid,
                "source": outcome["source"],
                "task_suite_name": outcome["task_suite_name"],
                "change_type": outcome["change_type"],
                "control_success": bool(outcome["control_success"]),
                "intervention_success": bool(outcome["intervention_success"]),
                "trigger_reached": bool(outcome["trigger_reached"]),
                "response_query_reached": bool(outcome["response_query_reached"]),
                "prefix_steps": int(outcome["prefix_steps"]),
                "paired_audit_passed": bool(outcome["paired_audit_passed"]),
            },
        )
        return WorkResult(
            item_id=item.item_id,
            group_id=item.group_id,
            worker_id=args.worker_id,
            records=(record,),
            metadata={"case_id": cid, "source": src},
        )

    WorkerLoop(
        args.queue_dir,
        worker_id=args.worker_id,
        run_item=run_item,
        poll_interval_s=args.poll_interval,
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
