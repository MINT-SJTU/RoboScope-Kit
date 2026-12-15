# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Run paired Base/Dynamic LIBERO-Max cases with upstream LIBERO-MAX code in source-isolated substrates.

The Worker mirrors upstream's model shard runners (``scripts/run_*_persistent_shard.py`` at the pinned
commit) with an SDK Policy in place of the in-process model:

- the Worker process (Kit Python) takes cases from the queue and sends each one to a persistent child process
  that runs inside the case's own substrate (the LIBERO-plus or LIBERO-PRO interpreter and source tree), as
  upstream requires; the child imports only upstream modules covered by ``upstream-files.sha256``;
- each arm gets a fresh environment from ``create_libero_env_with_retry`` and ``wrap_case_env`` seeded with
  the case's ``policy_seed``, restores the frozen ``init_state_index`` and runs inside upstream's
  ``CosmosInterventionEnv``, which owns the warmup, trigger detection, the change and the trace;
- the intervention arm replays the control arm's recorded action chunks exactly until the change is applied,
  then queries the Policy;
- the pair is checked with upstream's ``classify_persistent_pair`` and the official aggregator's terminal
  trace rules (render QA required); only trigger-unreached and response-query-unreached remain valid outcomes.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import IO, Any

from .protocol import (
    LIBERO_MAX_DUMMY_ACTION,
    LIBERO_MAX_MAX_STEPS,
    case_source,
    load_track,
    verify_pro_dataset,
    verify_substrate_revisions,
    verify_upstream_tree,
)

LIBERO_MAX_DELTA_ACTION = "libero.delta-eef-v1"
LIBERO_MAX_ABSOLUTE_ACTION = "libero.absolute-eef-v1"
VALID_TERMINAL_REASONS = frozenset({"trigger_unreached", "response_query_unreached"})
POLICY_TIMEOUT_S = 300.0


# --------------------------------------------------------------------------------------------------------
# Substrate child: runs in the LIBERO-plus or LIBERO-PRO interpreter.


def _load_script(upstream_root: Path, name: str) -> Any:
    path = upstream_root / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"libero_max_scripts_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load upstream script {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _policy_observation(episode_id: str, step: int, raw_obs: dict[str, Any], instruction: str) -> Any:
    import numpy as np

    from roboscope_kit import Observation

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
            # robosuite renders upside down and mirrored; like the shared LIBERO worker, hand Policies
            # upright frames (rotated 180 degrees), so LIBERO Policies run unchanged.
            "images.primary": np.ascontiguousarray(raw_obs["agentview_image"][::-1, ::-1], dtype=np.uint8),
            "images.wrist": np.ascontiguousarray(
                raw_obs["robot0_eye_in_hand_image"][::-1, ::-1], dtype=np.uint8
            ),
            "state.proprioception": proprio,
            "language.instruction": instruction,
        },
    )


class _SubstrateRunner:
    """Execute paired cases with upstream LIBERO-MAX code inside one substrate interpreter."""

    def __init__(self, args: argparse.Namespace) -> None:
        if os.environ.get("MUJOCO_GL") == "egl":
            from ..mujoco_egl import select_mujoco_egl_device

            select_mujoco_egl_device()

        import numpy as np

        # Upstream runners keep this alias for LIBERO assets that still reference it.
        if not hasattr(np, "float_"):
            np.float_ = np.float64  # type: ignore[attr-defined]

        from libero.libero import benchmark, get_libero_path  # type: ignore[import-not-found]
        from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
        from libero_max.cosmos_integration import CosmosInterventionEnv  # type: ignore[import-not-found]
        from libero_max.env_factory import create_libero_env_with_retry  # type: ignore[import-not-found]
        from libero_max.pro_runtime import wrap_case_env  # type: ignore[import-not-found]
        from libero_max.substrate import load_case_task  # type: ignore[import-not-found]

        self.np = np
        self.benchmark = benchmark
        self.get_libero_path = get_libero_path
        self.env_type = OffScreenRenderEnv
        self.intervention_env = CosmosInterventionEnv
        self.create_env = create_libero_env_with_retry
        self.wrap_case_env = wrap_case_env
        self.load_case_task = load_case_task
        self.classify_pair = _load_script(
            args.upstream_root, "summarize_cosmos_paired_smoke"
        ).classify_persistent_pair
        self.terminal_reasons = _load_script(
            args.upstream_root, "aggregate_cosmos_benchmark"
        )._terminal_trace_reasons
        self.args = args
        self.suite_cache: dict[str, Any] = {}

    def _make_env(self, task: Any, seed: int) -> Any:
        bddl_path = Path(self.get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = self.env_type(
            bddl_file_name=str(bddl_path),
            camera_heights=self.args.resolution,
            camera_widths=self.args.resolution,
        )
        env.seed(seed)
        return env, task.language

    def run_case(self, case: dict[str, Any], case_dir: Path) -> dict[str, Any]:
        from roboscope_kit import EpisodeContext, PolicyClient

        np = self.np
        args = self.args
        started = time.perf_counter()
        case_id = str(case["case_id"])
        suite = str(case["task_suite_name"])
        max_steps = LIBERO_MAX_MAX_STEPS[suite]
        seed = int(case["policy_seed"])
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "scenario.json").write_text(
            json.dumps(case["scenario"], sort_keys=True), encoding="utf-8"
        )
        task, initial_states = self.load_case_task(case, self.benchmark, self.suite_cache)
        initial_state = initial_states[case["init_state_index"]]

        def reseed(value: int) -> None:
            np.random.seed(value)

        rows: dict[str, dict[str, Any]] = {}
        for arm in ("control", "intervention"):
            trace_path = case_dir / arm / "trace.jsonl"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text("", encoding="utf-8")
            env, task_description = self.create_env(
                lambda: self._make_env(task, seed), policy_seed=seed, reseed=reseed
            )
            env = self.wrap_case_env(env, case)
            env.seed(seed)
            wrapped = self.intervention_env(
                env=env,
                task_description=task_description,
                scenario=case["scenario"],
                arm=arm,
                trace_path=trace_path,
                original_task_index=case["task_index"],
                init_state_index=case["init_state_index"],
                warmup_steps=args.settle_steps,
            )
            wrapped.configure_episode(
                task_suite_name=suite,
                policy_seed=seed,
                query_interval=args.query_interval,
                max_policy_steps=max_steps,
            )
            control_queries = {
                query["policy_step"]: query["actions"]
                for query in rows.get("control", {}).get("policy_queries", [])
            }
            episode_id = f"{case_id}--{arm}"
            success = False
            try:
                with PolicyClient(args.policy_socket, timeout_s=args.policy_timeout) as client:
                    client.reset(
                        EpisodeContext(
                            episode_id=episode_id,
                            task_id=f"libero_max/{case_id}",
                            metadata={
                                "case_id": case_id,
                                "arm": arm,
                                "source": case_source(case),
                                "task_suite_name": suite,
                                "policy_seed": seed,
                                "query_interval": args.query_interval,
                            },
                        )
                    )
                    try:
                        wrapped.reset()
                        observation = wrapped.set_init_state(initial_state)
                        action_plan: collections.deque[Any] = collections.deque()
                        for total_step in range(max_steps + wrapped.warmup_steps):
                            if total_step < wrapped.warmup_steps:
                                observation, _, _, _ = wrapped.step(list(LIBERO_MAX_DUMMY_ACTION))
                                continue
                            if total_step == wrapped.warmup_steps and args.action_representation == (
                                LIBERO_MAX_ABSOLUTE_ACTION
                            ):
                                # Settling actions are deltas; switch only after warmup, as upstream does.
                                for robot in env.robots:
                                    robot.controller.use_delta = False
                            if not action_plan:
                                instruction = wrapped.runtime.current_instruction
                                policy_step = max(0, wrapped.total_env_steps - wrapped.warmup_steps)
                                replay = (
                                    arm == "intervention"
                                    and not wrapped.runtime.applied
                                    and bool(control_queries)
                                )
                                if replay:
                                    if policy_step not in control_queries:
                                        raise RuntimeError(f"control trace missing query step {policy_step}")
                                    actions = np.asarray(control_queries[policy_step], dtype=np.float32)
                                    source = "control_replay"
                                else:
                                    request = _policy_observation(
                                        episode_id, policy_step, observation, instruction
                                    )
                                    actions = np.asarray(client.act(request).actions, dtype=np.float32)
                                    if actions.ndim == 1:
                                        actions = actions.reshape(1, -1)
                                    source = "model"
                                if actions.ndim != 2 or len(actions) < args.query_interval:
                                    raise ValueError(
                                        f"the Policy returned {actions.shape} actions; LIBERO-Max executes "
                                        f"query_interval={args.query_interval} actions per query"
                                    )
                                actions = actions[: args.query_interval]
                                wrapped.record_policy_query(actions, instruction=instruction, source=source)
                                action_plan.extend(actions)
                            observation, _, done, _ = wrapped.step(np.asarray(action_plan.popleft()).tolist())
                            if done:
                                success = True
                                break
                        rows[arm] = wrapped.record_outcome(success)
                    finally:
                        client.end_episode(episode_id)
            finally:
                env.close()

        control, intervention = rows["control"], rows["intervention"]
        summary, terminal = self.classify_pair(control, intervention)
        reasons = self.terminal_reasons(
            control, intervention, {"query_interval": args.query_interval}, require_render_qa=True
        )
        invalid = sorted(set(reasons) - VALID_TERMINAL_REASONS)
        status: dict[str, Any] = {"case_id": case_id, "terminal_reasons": reasons}
        if summary is not None:
            (case_dir / "paired_summary.json").write_text(
                json.dumps(summary, sort_keys=True), encoding="utf-8"
            )
        if terminal is not None:
            status.update(terminal)
        (case_dir / "status.json").write_text(json.dumps(status, sort_keys=True), encoding="utf-8")
        if invalid:
            raise ValueError(f"LIBERO-Max case {case_id} is not a valid pair: {invalid}")
        trigger_reached = intervention["intervention_event_count"] == 1
        return {
            "case_id": case_id,
            "source": case_source(case),
            "task_suite_name": suite,
            "change_type": str(case["scenario"]["change_type"]),
            "control_success": bool(control["success"]),
            "intervention_success": bool(intervention["success"]),
            "trigger_reached": trigger_reached,
            "response_query_reached": trigger_reached and "response_query_unreached" not in reasons,
            "paired_audit_passed": True,
            "terminal_status": "paired" if trigger_reached else "trigger_unreached",
            "query_interval": args.query_interval,
            "policy_seed": seed,
            "init_state_sha256": control["init_state_sha256"],
            "steps": int(control["total_env_steps"]) + int(intervention["total_env_steps"]),
            "elapsed_s": time.perf_counter() - started,
        }


def _serve_substrate(args: argparse.Namespace) -> int:
    """Answer one JSON request per line on stdin; reply on the original stdout only."""

    protocol_out: IO[str] = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)  # anything LIBERO or MuJoCo prints goes to stderr, never into the protocol stream
    sys.stdout = sys.stderr
    runner = _SubstrateRunner(args)
    protocol_out.write(json.dumps({"ready": True}) + "\n")
    for line in sys.stdin:
        request = json.loads(line)
        try:
            result = runner.run_case(request["case"], Path(request["case_dir"]))
            reply: dict[str, Any] = {"ok": True, "result": result}
        except Exception as exc:  # reported to the Worker, which fails this item
            reply = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        protocol_out.write(json.dumps(reply) + "\n")
    return 0


# --------------------------------------------------------------------------------------------------------
# Worker: runs in the Kit interpreter and routes each case to its substrate child.


class _SubstrateChild:
    def __init__(self, command: list[str], env: dict[str, str]) -> None:
        self.command = command
        self.env = env
        self.process: subprocess.Popen[str] | None = None

    def _start(self) -> subprocess.Popen[str]:
        process = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=self.env, text=True, bufsize=1
        )
        assert process.stdout is not None
        try:
            ready = process.stdout.readline()
            parsed = json.loads(ready) if ready else None
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict) or not parsed.get("ready"):
            process.kill()
            process.wait()
            raise RuntimeError(f"LIBERO-Max substrate child failed to start: {' '.join(self.command)}")
        return process

    def run(self, case: dict[str, Any], case_dir: Path) -> dict[str, Any]:
        if self.process is None or self.process.poll() is not None:
            self.process = self._start()
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(json.dumps({"case": case, "case_dir": str(case_dir)}) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            code = self.process.wait()
            self.process = None
            raise RuntimeError(f"LIBERO-Max substrate child exited with {code} on case {case['case_id']}")
        reply = json.loads(line)
        if not reply["ok"]:
            raise RuntimeError(f"{reply['error']}\n{reply['traceback']}")
        return dict(reply["result"])

    def close(self) -> None:
        process = self.process
        if process is None:
            return
        self.process = None
        if process.poll() is not None:
            return
        try:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            process.wait(timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def substrate_environment(
    *,
    upstream_root: Path,
    source_root: Path,
    config_dir: Path,
    kit_root: Path,
    base: dict[str, str],
) -> dict[str, str]:
    """Environment upstream's launchers give a substrate process (docs/RUNTIME_INTEGRATION.md)."""

    env = {key: value for key, value in base.items() if key != "PYTHONPATH"}
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(
                [
                    str(upstream_root / "scripts" / "libero_source_overlay"),
                    str(upstream_root / "src"),
                    str(kit_root),
                ]
            ),
            "LIBERO_SOURCE_PACKAGE_ROOT": str(source_root / "libero"),
            "LIBERO_CONFIG_PATH": str(config_dir),
            "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--substrate-child", action="store_true")
    parser.add_argument("--worker-id", type=int)
    parser.add_argument("--policy-socket", type=Path, required=True)
    parser.add_argument("--track")
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--upstream-checksums", type=Path)
    parser.add_argument("--plus-python", type=Path)
    parser.add_argument("--pro-python", type=Path)
    parser.add_argument("--libero-plus-root", type=Path)
    parser.add_argument("--libero-pro-root", type=Path)
    parser.add_argument("--plus-config-dir", type=Path)
    parser.add_argument("--pro-config-dir", type=Path)
    parser.add_argument("--pro-data-root", type=Path)
    parser.add_argument("--pro-checksums", type=Path)
    parser.add_argument("--settle-steps", type=int, required=True)
    parser.add_argument("--query-interval", type=int, required=True)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--policy-timeout", type=float, default=POLICY_TIMEOUT_S)
    parser.add_argument(
        "--action-representation",
        choices=(LIBERO_MAX_DELTA_ACTION, LIBERO_MAX_ABSOLUTE_ACTION),
        default=LIBERO_MAX_DELTA_ACTION,
    )
    parser.add_argument("--queue-dir", type=Path)
    parser.add_argument("--worker-state-dir", type=Path)
    parser.add_argument("--poll-interval", type=float, default=0.05)
    return parser.parse_args(argv)


def _child_command(args: argparse.Namespace, python: Path) -> list[str]:
    return [
        str(python),
        "-m",
        "roboscope_kit.runtime.benchmarks.libero_max.worker",
        "--substrate-child",
        "--policy-socket",
        str(args.policy_socket),
        "--upstream-root",
        str(args.upstream_root),
        "--settle-steps",
        str(args.settle_steps),
        "--query-interval",
        str(args.query_interval),
        "--resolution",
        str(args.resolution),
        "--policy-timeout",
        str(args.policy_timeout),
        "--action-representation",
        args.action_representation,
    ]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.substrate_child:
        return _serve_substrate(args)

    from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkItem, WorkResult
    from roboscope_kit.runtime.benchmark.kit_path import kit_import_root

    required = (
        "worker_id",
        "track",
        "upstream_checksums",
        "plus_python",
        "pro_python",
        "libero_plus_root",
        "libero_pro_root",
        "plus_config_dir",
        "pro_config_dir",
        "pro_data_root",
        "pro_checksums",
        "queue_dir",
        "worker_state_dir",
    )
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        raise SystemExit(f"missing LIBERO-Max Worker arguments: {', '.join(missing)}")

    verify_upstream_tree(args.upstream_root, args.upstream_checksums)
    verify_pro_dataset(args.pro_data_root, args.pro_checksums)
    verify_substrate_revisions({"plus": args.libero_plus_root, "pro": args.libero_pro_root})
    by_id = {str(case["case_id"]): case for case in load_track(args.upstream_root, args.track)}
    base_env = dict(os.environ)
    children = {
        source: _SubstrateChild(
            _child_command(args, python),
            substrate_environment(
                upstream_root=args.upstream_root,
                source_root=root,
                config_dir=config,
                kit_root=kit_import_root(),
                base=base_env,
            ),
        )
        for source, python, root, config in (
            ("plus", args.plus_python, args.libero_plus_root, args.plus_config_dir),
            ("pro", args.pro_python, args.libero_pro_root, args.pro_config_dir),
        )
    }

    def run_item(item: WorkItem) -> WorkResult:
        case_id = str(item.payload["case_id"])
        case = by_id[case_id]
        source = case_source(case)
        outcome = children[source].run(case, args.worker_state_dir / "cases" / case_id)
        record = EvaluationRecord(
            record_id=case_id,
            success=bool(outcome["intervention_success"]),
            steps=int(outcome["steps"]),
            elapsed_s=float(outcome["elapsed_s"]),
            metadata={
                key: outcome[key]
                for key in (
                    "case_id",
                    "source",
                    "task_suite_name",
                    "change_type",
                    "control_success",
                    "intervention_success",
                    "trigger_reached",
                    "response_query_reached",
                    "paired_audit_passed",
                    "terminal_status",
                    "query_interval",
                    "policy_seed",
                    "init_state_sha256",
                )
            },
        )
        return WorkResult(
            item_id=item.item_id,
            group_id=item.group_id,
            worker_id=args.worker_id,
            records=(record,),
            metadata={"case_id": case_id, "source": source},
        )

    try:
        WorkerLoop(
            worker_id=args.worker_id,
            queue_dir=args.queue_dir,
            state_dir=args.worker_state_dir,
            poll_interval_s=args.poll_interval,
        ).run(run_item)
    finally:
        for child in children.values():
            child.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
