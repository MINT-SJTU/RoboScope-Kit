# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""RoboDojo episode loop, observation stride, layout retries, start gate, and headless experience."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from roboscope_kit import Observation

REPO_ROOT = Path(__file__).parents[3]


def _load(relative_path: str) -> ModuleType:
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TaskEnv:
    task_name = "align_blocks"
    env_seeds = (0,)

    def __init__(self, steps: int) -> None:
        self.steps = steps
        self.take_action_cnt = [0]
        self.rendered = 0

    def is_episode_end(self) -> bool:
        return self.take_action_cnt[0] >= self.steps

    def take_action(self, action: dict) -> None:
        self.take_action_cnt[0] += 1

    def get_obs(self) -> dict:
        self.rendered += 1
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        arm = {
            f"{side}_{name}": np.zeros(size, dtype=np.float32)
            for side in ("left", "right")
            for name, size in (("arm_joint_state", 6), ("ee_joint_state", 1), ("ee_pose", 7))
        }
        return {
            "vision": {
                name: {"color": image}
                for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
            },
            "state": arm,
            "instruction": "",
        }


class _ModelClient:
    episode_id = ""

    def __init__(self, chunk: int) -> None:
        self.chunk = chunk
        self.acted: list[int] = []
        self.observed: list[int] = []

    def begin_episode(self, task: str, layout_id: int) -> str:
        self.episode_id = f"{task}-{layout_id}"
        return self.episode_id

    def end_episode(self) -> None:
        self.episode_id = ""

    def act(self, observation: Observation) -> np.ndarray:
        self.acted.append(observation.step)
        return np.zeros((self.chunk, 14), dtype=np.float32)

    def observe(self, observation: Observation) -> None:
        self.observed.append(observation.step)


def _run_episode(
    monkeypatch: pytest.MonkeyPatch, stride: str | None, chunk: int
) -> tuple[_TaskEnv, _ModelClient]:
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION", "robodojo.x5-joint-v1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_STEP_UPDATES", "1")
    if stride is None:
        monkeypatch.delenv("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", raising=False)
    else:
        monkeypatch.setenv("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", stride)
    env, client = _TaskEnv(steps=2 * chunk), _ModelClient(chunk)
    _load("benchmarks/robodojo/roboscope_policy/deploy.py").eval_one_episode(env, client)
    return env, client


def test_default_stride_delivers_every_step(monkeypatch: pytest.MonkeyPatch) -> None:
    env, client = _run_episode(monkeypatch, None, chunk=4)

    assert client.acted == [0, 4]
    assert client.observed == [1, 2, 3, 5, 6, 7]
    assert env.rendered == 8


def test_stride_skips_delivery_but_renders_every_step(monkeypatch: pytest.MonkeyPatch) -> None:
    env, client = _run_episode(monkeypatch, "2", chunk=4)

    assert client.acted == [0, 4]
    assert client.observed == [2, 6]
    assert env.rendered == 8


def test_chunk_sized_stride_leaves_only_act_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    env, client = _run_episode(monkeypatch, "4", chunk=4)

    assert client.acted == [0, 4]
    assert client.observed == []
    assert env.rendered == 8


def test_stride_renders_via_obs_manager_without_readback_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ObsManager:
        def __init__(self) -> None:
            self.renders = 0

        def render_for_capture(self) -> None:
            self.renders += 1

    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION", "robodojo.x5-joint-v1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_STEP_UPDATES", "1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", "4")
    env, client = _TaskEnv(steps=8), _ModelClient(chunk=4)
    env.obs_manager = _ObsManager()
    _load("benchmarks/robodojo/roboscope_policy/deploy.py").eval_one_episode(env, client)

    assert client.acted == [0, 4]
    assert client.observed == []
    assert env.rendered == 2
    assert env.obs_manager.renders == 6


def test_xpolicylab_stride_rescales_history_interval() -> None:
    interval = _load("examples/xpolicylab/xpolicylab_policy.py")._strided_history_interval

    assert interval({"exec_chunk_size": 10, "history_interval": 20}, 10) == 2


@pytest.mark.parametrize(
    "config",
    [
        {"exec_chunk_size": 10, "history_interval": 25},
        {"exec_chunk_size": 12, "history_interval": 20},
        {"history_interval": 20},
    ],
)
def test_xpolicylab_stride_refuses_a_model_that_reads_skipped_observations(config: dict) -> None:
    interval = _load("examples/xpolicylab/xpolicylab_policy.py")._strided_history_interval

    with pytest.raises(ValueError, match="observation-stride 10"):
        interval(config, 10)


_FAKE_EVALUATOR = '''
import json, os, sys
from pathlib import Path

calls = Path(os.environ["FAKE_CALLS"])
calls.write_text(calls.read_text() + os.environ["ROBODOJO_LAYOUT_IDS"] + "\\n")
drops = json.loads(os.environ["FAKE_DROPS"])
call = len(calls.read_text().splitlines()) - 1
dropped = drops[call] if call < len(drops) else []
dropped = dropped if isinstance(dropped, list) else [dropped]
layouts = [x for x in json.loads(os.environ["ROBODOJO_LAYOUT_IDS"]) if x not in dropped]
if not layouts:
    sys.exit(0)  # Like RoboDojo, exit 0 without a result file when no layout was evaluated.
task = sys.argv[sys.argv.index("--task_name") + 1]
out = Path("eval_result/RoboDojo", task, "RoboScopeKit/arx_x5/1_roboscope", os.environ["ROBODOJO_RUN_ID"])
out.mkdir(parents=True)
details = {
    str(i): {"layout_id": x, "success": False, "score": 0.0, "roboscope_steps": 5, "roboscope_elapsed_s": 1.0}
    for i, x in enumerate(layouts)
}
(out / "_result.json").write_text(json.dumps({"eval_time": len(details), "details": details}))
'''


def _run_shard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    drops: list,
    *,
    headless_experience: bool = False,
):
    from roboscope_kit.runtime.benchmark import WorkItem
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    root = tmp_path / "RoboDojo"
    (root / "src/eval_client").mkdir(parents=True)
    (root / "src/eval_client/main.py").write_text(_FAKE_EVALUATOR)
    calls = tmp_path / "calls"
    calls.write_text("")
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")
    monkeypatch.setenv("FAKE_CALLS", str(calls))
    monkeypatch.setenv("FAKE_DROPS", json.dumps(drops))
    args = argparse.Namespace(
        worker_id=0, gpu_id="0", policy_socket=tmp_path / "policy.sock",
        action_representation="robodojo.x5-joint-v1", benchmark_python=Path(sys.executable),
        benchmark_root=root, output_dir=tmp_path / "out", unpaced_render=False,
        control_state_reuse=False, physics_threads=None, step_observation_updates=True,
        observation_stride=1, observation_queue_size=0, camera_size=[],
        headless_experience=headless_experience,
    )
    item = WorkItem(
        ordinal=0, item_id="arx_x5-align_blocks-layouts-0000-0003", group_id="g",
        payload={"task": "align_blocks", "seed": 1, "start": 0, "count": 3}, expected_results=3,
    )
    return lambda: worker.run_item(args, item), calls


def test_shard_evaluates_abandoned_layouts_again(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    run, calls = _run_shard(monkeypatch, tmp_path, drops=[1])

    result = run()

    assert [record.metadata["layout_id"] for record in result.records] == [0, 1, 2]
    assert calls.read_text().splitlines() == ["[0, 1, 2]", "[1]"]
    assert len(result.metadata["result_paths"]) == 2


def test_simulator_inherits_the_cuda_mps_client_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    run, _ = _run_shard(monkeypatch, tmp_path, drops=[])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", str(tmp_path / "mps"))
    seen, evaluate = [], worker._run_evaluator

    def record(command, root, env, *rest):
        seen.append((env["CUDA_VISIBLE_DEVICES"], env["CUDA_MPS_PIPE_DIRECTORY"]))
        return evaluate(command, root, env, *rest)

    monkeypatch.setattr(worker, "_run_evaluator", record)
    run()
    assert seen == [("1", str(tmp_path / "mps"))]


def test_shard_excludes_a_layout_robodojo_never_evaluates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from roboscope_kit.runtime.benchmark import WorkItem
    from roboscope_kit.runtime.benchmark.queue import WorkQueue

    run, calls = _run_shard(monkeypatch, tmp_path, drops=[2, 2, 2])

    result = run()

    assert calls.read_text().splitlines() == ["[0, 1, 2]", "[2]", "[2]"]
    assert [record.metadata["layout_id"] for record in result.records] == [0, 1]
    assert len(result.metadata["result_paths"]) == 1
    assert result.metadata["excluded_layouts"] == [2]
    assert result.excluded == ({
        "record_id": "align_blocks-1-0002", "task": "align_blocks", "layout_id": 2,
        "reason": "not_evaluated_by_robodojo",
    },)
    queue = WorkQueue(tmp_path / "queue")
    item = WorkItem(
        ordinal=0, item_id=result.item_id, group_id="g",
        payload={"task": "align_blocks", "seed": 1, "start": 0, "count": 3}, expected_results=3,
    )
    queue.initialize([item])
    claimed = queue.claim(0)
    assert claimed is not None
    queue.complete(claimed, result)
    assert queue.completed_results() == [result]


def test_shard_completes_when_every_layout_is_excluded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run, calls = _run_shard(monkeypatch, tmp_path, drops=[[0, 1, 2]] * 3)

    result = run()

    assert calls.read_text().splitlines() == ["[0, 1, 2]"] * 3
    assert result.records == ()
    assert result.metadata["result_paths"] == []
    assert [episode["layout_id"] for episode in result.excluded] == [0, 1, 2]


def test_shard_stops_a_simulator_that_reports_a_vulkan_oom(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from roboscope_kit.runtime.benchmark.processes import OOM_PATTERNS
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    run, _calls = _run_shard(monkeypatch, tmp_path, drops=[])
    child = tmp_path / "child.pid"
    (tmp_path / "RoboDojo/src/eval_client/main.py").write_text(
        "import subprocess, sys, time\n"
        "print('[Error] [gpu.foundation] VkResult: ERROR_OUT_OF_DEVICE_MEMORY', flush=True)\n"
        f"open({str(child)!r}, 'w').write(str(subprocess.Popen(['sleep', '60']).pid))\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(worker, "OOM_POLL_S", 0.1)

    with pytest.raises(RuntimeError, match="ran out of GPU memory") as raised:
        run()

    assert any(pattern.search(str(raised.value).lower()) for pattern in OOM_PATTERNS)
    pid = int(child.read_text())
    with pytest.raises(ProcessLookupError):
        for _ in range(50):
            os.kill(pid, 0)
            time.sleep(0.05)


def test_start_gate_holds_a_simulator_until_a_slot_and_gpu_memory_are_free(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    monkeypatch.setattr(worker, "START_POLL_S", 0.02)
    monkeypatch.setattr(worker, "START_MEMORY_POLL_S", 0.02)
    free = [100]
    monkeypatch.setattr(worker, "gpu_free_mib", lambda _gpu_id: free[0])

    first = worker.StartGate(tmp_path / "one", 1)
    second = worker.StartGate(tmp_path / "one", 1, free_gpu_mib=500)
    first.acquire()
    waiting = threading.Thread(target=second.acquire)
    waiting.start()
    waiting.join(timeout=0.3)
    assert waiting.is_alive() and not second.held
    first.release()
    waiting.join(timeout=0.3)
    assert waiting.is_alive() and second.held
    free[0] = 500
    waiting.join(timeout=5)
    assert not waiting.is_alive()
    second.release()

    gates = [worker.StartGate(tmp_path / "two", 2, free_gpu_mib=500) for _ in range(2)]
    threads = [threading.Thread(target=gate.acquire) for gate in gates]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=0.3)
    assert sorted(thread.is_alive() for thread in threads) == [False, True]
    free[0] = 1000
    for thread in threads:
        thread.join(timeout=5)
    assert not any(thread.is_alive() for thread in threads)
    for gate in gates:
        gate.release()


def test_start_gate_scopes_directories_per_gpu(tmp_path: Path) -> None:
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    gpu0 = worker._gpu_slot_dir(tmp_path, "0")
    gpu1 = worker._gpu_slot_dir(tmp_path, "1")
    assert gpu0 != gpu1
    first = worker.StartGate(gpu0, 1, gpu_id="0")
    second = worker.StartGate(gpu1, 1, gpu_id="1")
    first.acquire()
    try:
        second.acquire()
        assert second.held
    finally:
        second.release()
        first.release()


def test_work_items_order_longer_horizon_tasks_first() -> None:
    from roboscope_kit.runtime.benchmarks.robodojo.adapter import (
        RoboDojoBenchmarkAdapter,
        RoboDojoRuntimeConfig,
    )
    from roboscope_kit.runtime.benchmarks.robodojo.tasks import TASK_EPISODES, TASK_STEP_LIMITS

    assert set(TASK_STEP_LIMITS) == set(TASK_EPISODES)
    adapter = RoboDojoBenchmarkAdapter(RoboDojoRuntimeConfig(
        python=Path("/py"),
        benchmark_root=Path("/rd"),
        suite="arx_x5",
        tasks=("align_blocks", "fasten_screws", "cover_blocks"),
        episodes={"align_blocks": 5, "fasten_screws": 5, "cover_blocks": 5},
        episode_shard_size=5,
        seed=1,
        cpu_threads=2,
    ))
    assert [item.payload["task"] for item in adapter.work_items()] == [
        "fasten_screws",
        "cover_blocks",
        "align_blocks",
    ]


@pytest.mark.parametrize("enabled", [True, False])
def test_worker_honors_headless_experience_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool
) -> None:
    run, _calls = _run_shard(monkeypatch, tmp_path, drops=[], headless_experience=enabled)
    experience = tmp_path / "RoboDojo/third_party/IsaacLab/apps/roboscope.headless.exact.kit"
    experience.parent.mkdir(parents=True, exist_ok=True)
    experience.write_text("", encoding="utf-8")
    argv_log = tmp_path / "argv.json"
    main_py = tmp_path / "RoboDojo/src/eval_client/main.py"
    main_py.write_text(
        "import json, sys\nfrom pathlib import Path\n"
        f"Path({str(argv_log)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        + _FAKE_EVALUATOR,
        encoding="utf-8",
    )

    run()
    argv = json.loads(argv_log.read_text(encoding="utf-8"))
    if enabled:
        assert "--experience" in argv
        assert argv[argv.index("--experience") + 1] == str(experience)
    else:
        assert "--experience" not in argv


def test_warmup_frames_limits_skipped_step_renders(monkeypatch: pytest.MonkeyPatch) -> None:
    class _ObsManager:
        def __init__(self) -> None:
            self.renders = 0

        def render_for_capture(self) -> None:
            self.renders += 1

    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION", "robodojo.x5-joint-v1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_STEP_UPDATES", "1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", "10")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES", "1")
    env, client = _TaskEnv(steps=20), _ModelClient(chunk=10)
    env.obs_manager = _ObsManager()
    _load("benchmarks/robodojo/roboscope_policy/deploy.py").eval_one_episode(env, client)

    assert client.acted == [0, 10]
    assert client.observed == []
    assert env.rendered == 2
    # 2 chunks x 1 warmup render at steps 9 and 19 (step 20 ends the episode).
    assert env.obs_manager.renders == 2


def test_eval_one_episode_batch_handles_staggered_termination_and_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ObsManager:
        def __init__(self) -> None:
            self.renders = 0

        def render_for_capture(self) -> None:
            self.renders += 1

    class _BatchTaskEnv:
        task_name = "cover_blocks"
        env_seeds = (0, 1, 2)

        def __init__(self) -> None:
            self.limits = [4, 8, 8]
            self.take_action_cnt = [0, 0, 0]
            self.end_flag = [False, False, False]
            self.obs_manager = _ObsManager()
            self.obs_batch_calls: list[list[int]] = []

        def get_running_env_idx_list(self) -> list[int]:
            return [i for i, done in enumerate(self.end_flag) if not done]

        def get_obs_batch(self, env_idx_list=None) -> list[dict]:
            self.obs_batch_calls.append(list(env_idx_list))
            image = np.zeros((2, 2, 3), dtype=np.uint8)
            arm = {
                f"{side}_{name}": np.zeros(size, dtype=np.float32)
                for side in ("left", "right")
                for name, size in (("arm_joint_state", 6), ("ee_joint_state", 1), ("ee_pose", 7))
            }
            return [
                {
                    "env_idx": idx,
                    "vision": {
                        name: {"color": image}
                        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                    },
                    "state": arm,
                    "instruction": "",
                }
                for idx in env_idx_list
            ]

        def take_action_batch(self, actions_list, env_idx_list=None) -> None:
            assert len(actions_list) == len(env_idx_list)
            for idx in env_idx_list:
                self.take_action_cnt[idx] += 1
                if self.take_action_cnt[idx] >= self.limits[idx]:
                    self.end_flag[idx] = True

    class _BatchClient:
        def __init__(self) -> None:
            self.started: list[tuple[int, int]] = []
            self.ended: list[int] = []
            self.acted: list[tuple[str, int]] = []

        def begin_episode_for_env(self, env_idx: int, task: str, layout_id: int) -> str:
            self.started.append((env_idx, layout_id))
            return f"{task}-{env_idx}-{layout_id}"

        def act_many(self, observations: list[Observation]) -> list[np.ndarray]:
            for obs in observations:
                self.acted.append((obs.episode_id, obs.step))
            return [np.zeros((4, 14), dtype=np.float32) for _ in observations]

        def observe(self, observation: Observation) -> None:
            raise AssertionError("stride=4 should not call observe")

        def end_episode_for_env(self, env_idx: int) -> None:
            self.ended.append(env_idx)

        def end_all_episodes(self) -> None:
            pass

    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION", "robodojo.x5-joint-v1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_STEP_UPDATES", "1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", "4")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES", "1")
    env, client = _BatchTaskEnv(), _BatchClient()
    _load("benchmarks/robodojo/roboscope_policy/deploy.py").eval_one_episode_batch(env, client)

    assert client.started == [(0, 0), (1, 1), (2, 2)]
    assert client.ended == [0, 1, 2]
    assert env.obs_batch_calls == [[0, 1, 2], [1, 2]]
    assert env.obs_manager.renders == 2  # steps 3 and 7 only
    assert set(env._roboscope_episode_elapsed_s_by_env) == {0, 1, 2}


def test_worker_batch_retries_dropped_layout_single_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from roboscope_kit.runtime.benchmark import WorkItem
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    root = tmp_path / "RoboDojo"
    (root / "src/eval_client").mkdir(parents=True)
    calls = tmp_path / "calls"
    calls.write_text("")
    invocations = tmp_path / "invocations.jsonl"
    (root / "src/eval_client/main.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        f"with Path({str(invocations)!r}).open('a') as f:\n"
        "    f.write(json.dumps({'num_envs': sys.argv[sys.argv.index('--num_envs') + 1], "
        "'eval_batch': os.environ.get('ROBODOJO_EVAL_BATCH')}) + '\\n')\n"
        + _FAKE_EVALUATOR,
        encoding="utf-8",
    )
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")
    monkeypatch.setenv("FAKE_CALLS", str(calls))
    monkeypatch.setenv("FAKE_DROPS", json.dumps([1]))
    args = argparse.Namespace(
        worker_id=0, gpu_id="0", policy_socket=tmp_path / "policy.sock",
        action_representation="robodojo.x5-joint-v1", benchmark_python=Path(sys.executable),
        benchmark_root=root, output_dir=tmp_path / "out", unpaced_render=False,
        control_state_reuse=False, physics_threads=None, step_observation_updates=True,
        observation_stride=10, observation_queue_size=0, camera_size=[],
        headless_experience=False, envs_per_worker=3,
        fast_reset=True, render_warmup_frames=1,
    )
    item = WorkItem(
        ordinal=0, item_id="arx_x5-cover_blocks-layouts-0000-0003", group_id="g",
        payload={"task": "cover_blocks", "seed": 1, "start": 0, "count": 3}, expected_results=3,
    )
    result = worker.run_item(args, item)

    assert [record.metadata["layout_id"] for record in result.records] == [0, 1, 2]
    rows = [json.loads(line) for line in invocations.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {"num_envs": "3", "eval_batch": "1"},
        {"num_envs": "1", "eval_batch": None},
    ]


def test_adapter_only_passes_fast_flags_in_fast_eval_mode(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from roboscope_kit.runtime.benchmarks.robodojo.adapter import (
        RoboDojoBenchmarkAdapter,
        RoboDojoRuntimeConfig,
    )

    adapter = RoboDojoBenchmarkAdapter(RoboDojoRuntimeConfig(
        python=Path("/py"), benchmark_root=Path("/rd"), suite="arx_x5",
        tasks=("cover_blocks",), episodes={"cover_blocks": 3}, episode_shard_size=25,
        seed=1, cpu_threads=2, fast_envs_per_worker=3,
        fast_reset=True, fast_render_warmup_frames=1,
    ))
    base_ctx = dict(
        worker_id=0, gpu_slot=0, gpu_device="0", replica_id=0, replica_port=1,
        replica_socket=tmp_path / "s.sock", queue_dir=tmp_path / "q", state_dir=tmp_path / "st",
        output_dir=tmp_path / "out",
    )
    strict_cmd = adapter.worker_process(SimpleNamespace(
        **base_ctx,
        execution_contract=SimpleNamespace(
            action_representation="robodojo.x5-joint-v1", image_sizes={},
            step_observation_updates=True, observation_stride=10, eval_mode="strict",
        ),
    )).command
    fast_cmd = adapter.worker_process(SimpleNamespace(
        **base_ctx,
        execution_contract=SimpleNamespace(
            action_representation="robodojo.x5-joint-v1", image_sizes={},
            step_observation_updates=True, observation_stride=10, eval_mode="fast",
        ),
    )).command

    for flag in ("--envs-per-worker", "--fast-reset", "--render-warmup-frames"):
        assert flag not in strict_cmd
    assert "--envs-per-worker" in fast_cmd and fast_cmd[fast_cmd.index("--envs-per-worker") + 1] == "3"
    assert "--fast-reset" in fast_cmd
    assert "--render-warmup-frames" in fast_cmd
    assert fast_cmd[fast_cmd.index("--render-warmup-frames") + 1] == "1"


def test_xpolicylab_policy_tf32_flag() -> None:
    module = _load("examples/xpolicylab/xpolicylab_policy.py")

    assert module.XPolicyLabPolicy("Simate_beta", None).allow_tf32 is True
    assert module.XPolicyLabPolicy("Simate_beta", None, allow_tf32=False).allow_tf32 is False


@pytest.mark.parametrize(
    ("stride", "chunk", "warmup", "expected_obs_renders", "expected_warmup_renders"),
    [
        # High-frequency models (stride <= warmup + 1): every step renders automatically.
        (1, 10, 3, 20, 0),
        (2, 10, 3, 10, 10),
        (3, 10, 3, 8, 12),
        (4, 10, 3, 6, 14),
        # Intermediate stride=5: 4/5 frames rendered per observation cycle (1 skipped, 3 warmup, 1 observed).
        (5, 10, 3, 4, 12),
        # Standard stride=10: 4/10 frames rendered per observation cycle (6 skipped, 3 warmup, 1 observed).
        (10, 10, 3, 2, 6),
        # Short action chunk (replanning every 2 steps even when stride=10): every step renders automatically.
        (10, 2, 3, 2, 2),
        # Full-frame override (warmup=-1) renders every step at stride=10.
        (10, 10, -1, 2, 18),
    ],
)
def test_render_warmup_adapts_automatically_to_model_observation_rate(
    monkeypatch: pytest.MonkeyPatch,
    stride: int,
    chunk: int,
    warmup: int,
    expected_obs_renders: int,
    expected_warmup_renders: int,
) -> None:
    class _ObsManager:
        def __init__(self) -> None:
            self.renders = 0

        def render_for_capture(self) -> None:
            self.renders += 1

    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION", "robodojo.x5-joint-v1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_STEP_UPDATES", "1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", str(stride))
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES", str(warmup))
    env, client = _TaskEnv(steps=2 * chunk), _ModelClient(chunk=chunk)
    env.obs_manager = _ObsManager()
    _load("benchmarks/robodojo/roboscope_policy/deploy.py").eval_one_episode(env, client)

    assert env.rendered == expected_obs_renders
    assert env.obs_manager.renders == expected_warmup_renders


def test_eval_one_episode_batch_high_rate_stride2_and_staggered_chunks_no_double_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ObsManager:
        def __init__(self, owner: _BatchTaskEnv) -> None:
            self._owner = owner
            self.renders: list[tuple[int, ...]] = []

        def render_for_capture(self) -> None:
            self.renders.append(tuple(self._owner.take_action_cnt))

    class _BatchTaskEnv:
        task_name = "cover_blocks"
        env_seeds = (0, 1)

        def __init__(self) -> None:
            self.take_action_cnt = [0, 0]
            self.end_flag = [False, False]
            self.obs_manager = _ObsManager(self)
            self.obs_steps: list[tuple[list[int], tuple[int, ...]]] = []

        def get_running_env_idx_list(self) -> list[int]:
            return [i for i, done in enumerate(self.end_flag) if not done]

        def get_obs_batch(self, env_idx_list=None) -> list[dict]:
            self.obs_steps.append((list(env_idx_list), tuple(self.take_action_cnt)))
            image = np.zeros((2, 2, 3), dtype=np.uint8)
            arm = {
                f"{side}_{name}": np.zeros(size, dtype=np.float32)
                for side in ("left", "right")
                for name, size in (("arm_joint_state", 6), ("ee_joint_state", 1), ("ee_pose", 7))
            }
            return [
                {
                    "env_idx": idx,
                    "vision": {
                        name: {"color": image}
                        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                    },
                    "state": arm,
                    "instruction": "",
                }
                for idx in env_idx_list
            ]

        def take_action_batch(self, actions_list, env_idx_list=None) -> None:
            for idx in env_idx_list:
                self.take_action_cnt[idx] += 1
                if self.take_action_cnt[idx] >= 6:
                    self.end_flag[idx] = True

    class _StaggeredClient:
        def __init__(self) -> None:
            self.observed: list[tuple[str, int]] = []

        def begin_episode_for_env(self, env_idx: int, task: str, layout_id: int) -> str:
            return f"{task}-{env_idx}-{layout_id}"

        def act_many(self, observations: list[Observation]) -> list[np.ndarray]:
            # Env 0 returns chunk=2, env 1 returns chunk=6 so env 0 needs act while env 1 is mid-chunk.
            return [
                np.zeros((2 if obs.episode_id.endswith("-0-0") else 6, 14), dtype=np.float32)
                for obs in observations
            ]

        def observe(self, observation: Observation) -> None:
            self.observed.append((observation.episode_id, observation.step))

        def end_episode_for_env(self, env_idx: int) -> None:
            pass

        def end_all_episodes(self) -> None:
            pass

    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION", "robodojo.x5-joint-v1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_STEP_UPDATES", "1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", "2")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES", "3")
    env, client = _BatchTaskEnv(), _StaggeredClient()
    _load("benchmarks/robodojo/roboscope_policy/deploy.py").eval_one_episode_batch(env, client)

    # Every odd step (1, 3, 5) renders via warmup; every even step (0, 2, 4) renders via get_obs_batch.
    assert env.obs_manager.renders == [(1, 1), (3, 3), (5, 5)]
    # Step 2 and 4 must render exactly once (combined need_act + need_observe in one get_obs_batch call).
    rendered_steps = [step for _, step in env.obs_steps] + env.obs_manager.renders
    assert sorted(rendered_steps) == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]
    assert client.observed == [("cover_blocks-1-1", 2), ("cover_blocks-1-1", 4)]

    # With stride=10 and staggered chunks (2 vs 6), steps 2 and 4 have observed_envs=[] while env 0
    # immediately calls get_obs_batch on the next loop iteration; warmup must not double-render them.
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_OBSERVATION_STRIDE", "10")
    env2, client2 = _BatchTaskEnv(), _StaggeredClient()
    _load("benchmarks/robodojo/roboscope_policy/deploy.py").eval_one_episode_batch(env2, client2)
    assert env2.obs_manager.renders == [(1, 1), (3, 3), (5, 5)]
    assert [step for _, step in env2.obs_steps] == [(0, 0), (2, 2), (4, 4)]


def test_act_many_waits_for_all_futures_before_raising(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client_mod = _load("benchmarks/robodojo/roboscope_policy/client.py")
    monkeypatch.setenv("ROBOSCOPE_INFERENCE_SOCKET", str(tmp_path / "policy.sock"))
    second_finished = threading.Event()

    class _FakePolicyClient:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            pass

        def act(self, observation: Observation):
            if observation.episode_id == "ep-0":
                raise RuntimeError("boom on ep-0")
            time.sleep(0.1)
            second_finished.set()
            return argparse.Namespace(actions=np.zeros((1, 14), dtype=np.float32))

    monkeypatch.setattr(client_mod, "PolicyClient", _FakePolicyClient)
    ws = client_mod.WsModelClient()
    try:
        obs0 = Observation(episode_id="ep-0", step=0, features={}, timestamp_s=None)
        obs1 = Observation(episode_id="ep-1", step=0, features={}, timestamp_s=None)
        with pytest.raises(RuntimeError, match="boom on ep-0"):
            ws.act_many([obs0, obs1])
        assert second_finished.is_set()
    finally:
        ws.close()


def test_shard_stops_a_simulator_that_hangs_after_cuda_mps_teardown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from roboscope_kit.runtime.benchmark.processes import OOM_PATTERNS
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    run, _calls = _run_shard(monkeypatch, tmp_path, drops=[])
    (tmp_path / "RoboDojo/src/eval_client/main.py").write_text(
        "import time\n"
        "print('[Error] [gpu.foundation.plugin] Wait for external semaphore failed in CUDA', flush=True)\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(worker, "OOM_POLL_S", 0.1)

    with pytest.raises(RuntimeError, match="Wait for external semaphore failed") as raised:
        run()
    assert any(pattern.search(str(raised.value).lower()) for pattern in OOM_PATTERNS)


def test_shard_retry_ignores_fatal_marker_from_previous_attempt_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    run, _calls = _run_shard(monkeypatch, tmp_path, drops=[])
    log_path = tmp_path / "out/native-logs/worker-000-arx_x5-align_blocks-layouts-0000-0003.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("[Error] [gpu.foundation] VkResult: ERROR_OUT_OF_DEVICE_MEMORY\n", encoding="utf-8")
    main_py = tmp_path / "RoboDojo/src/eval_client/main.py"
    main_py.write_text("import time\ntime.sleep(0.25)\n" + main_py.read_text(encoding="utf-8"))
    monkeypatch.setattr(worker, "OOM_POLL_S", 0.05)

    result = run()
    assert [record.metadata["layout_id"] for record in result.records] == [0, 1, 2]


def test_create_probe_aligns_shard_size_to_fast_envs_per_worker(tmp_path: Path) -> None:
    from roboscope_kit.benchmark_specs import BenchmarkName
    from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
    from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
    from roboscope_kit.runtime.benchmarks.robodojo.factory import RoboDojoBenchmarkFactory

    manifest = load_benchmark_manifest(REPO_ROOT / "benchmarks/robodojo/benchmark-manifest.json")
    factory = RoboDojoBenchmarkFactory()

    strict_req = BenchmarkRunRequest(
        benchmark=BenchmarkName.ROBODOJO,
        suite="arx_x5",
        checkpoint_path=tmp_path,
        output_dir=tmp_path,
        episodes=None,
        quick_test=False,
        eval_mode="strict",
    )
    strict_probe = factory.create_probe(strict_req, manifest, concurrency=4)
    assert strict_probe.config.episode_shard_size == 1
    assert all(item.expected_results == 1 for item in strict_probe.work_items())

    fast_req = BenchmarkRunRequest(
        benchmark=BenchmarkName.ROBODOJO,
        suite="arx_x5",
        checkpoint_path=tmp_path,
        output_dir=tmp_path,
        episodes=None,
        quick_test=False,
        eval_mode="fast",
    )
    fast_probe = factory.create_probe(fast_req, manifest, concurrency=4)
    assert fast_probe.config.episode_shard_size == 10
    assert all(item.expected_results == 10 for item in fast_probe.work_items())

    small_fast_req = BenchmarkRunRequest(
        benchmark=BenchmarkName.ROBODOJO,
        suite="arx_x5",
        checkpoint_path=tmp_path,
        output_dir=tmp_path,
        episodes=3,
        quick_test=False,
        eval_mode="fast",
    )
    small_fast_probe = factory.create_probe(small_fast_req, manifest, concurrency=4)
    assert small_fast_probe.config.episode_shard_size == 3
    assert all(item.expected_results == 3 for item in small_fast_probe.work_items())


def test_run_batch_coalesces_single_episode_items_into_one_simulator_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from roboscope_kit.runtime.benchmark.schema import WorkItem
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    root = tmp_path / "RoboDojo"
    main_py = root / "src/eval_client/main.py"
    main_py.parent.mkdir(parents=True)
    calls_path = tmp_path / "batch_calls.jsonl"
    main_py.write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        f"with Path({str(calls_path)!r}).open('a') as fh:\n"
        "    row = {'argv': sys.argv[1:], 'layouts': json.loads(os.environ['ROBODOJO_LAYOUT_IDS'])}\n"
        "    fh.write(json.dumps(row) + '\\n')\n"
        + _FAKE_EVALUATOR,
        encoding="utf-8",
    )
    monkeypatch.setattr(worker, "pending_licenses", lambda *_: ())
    fake_calls = tmp_path / "fake_calls.jsonl"
    fake_calls.write_text("", encoding="utf-8")
    monkeypatch.setenv("FAKE_CALLS", str(fake_calls))
    monkeypatch.setenv("FAKE_DROPS", "[]")
    items = [
        WorkItem(
            ordinal=idx,
            item_id=f"arx_x5-cover_blocks-layouts-{idx:04d}-{idx + 1:04d}",
            group_id="cover_blocks",
            payload={"task": "cover_blocks", "seed": 1, "start": idx, "count": 1},
            expected_results=1,
        )
        for idx in range(3)
    ]
    args = SimpleNamespace(
        worker_id=0, gpu_id="0", policy_socket=tmp_path / "policy.sock",
        action_representation="robodojo.x5-joint-v1", benchmark_python=Path(sys.executable),
        benchmark_root=root, queue_dir=tmp_path / "q", worker_state_dir=tmp_path / "s",
        output_dir=tmp_path / "out", unpaced_render=False, control_state_reuse=False,
        physics_threads=None, deferred_batch_planner=False, compact_physx_buffers=False,
        headless_experience=False, simulator_start_slots=0, simulator_start_free_gpu_mib=0,
        envs_per_worker=3, fast_reset=False, render_warmup_frames=-1, max_batch_size=6,
        step_observation_updates=False, observation_stride=1, observation_queue_size=0, camera_size=[],
    )
    results = worker.run_batch(args, items)
    calls = [json.loads(line) for line in calls_path.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 1
    assert calls[0]["layouts"] == [0, 1, 2]
    assert "--num_envs" in calls[0]["argv"]
    assert calls[0]["argv"][calls[0]["argv"].index("--num_envs") + 1] == "3"
    assert [r.item_id for r in results] == [item.item_id for item in items]
    assert [r.records[0].metadata["layout_id"] for r in results] == [0, 1, 2]


def test_run_evaluator_ignores_stale_oom_marker_from_prior_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from roboscope_kit.runtime.benchmark.processes import OOM_PATTERNS
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    log_path = tmp_path / "attempt.log"
    log_path.write_text("[Error] [gpu.foundation] VkResult: ERROR_OUT_OF_DEVICE_MEMORY\n", encoding="utf-8")

    def _fake_run_once(_command, _root, _env, log, _log_path, _gate):
        log.write("ValueError: unrelated policy bug\n")
        return 1

    monkeypatch.setattr(worker, "_run_once", _fake_run_once)
    with log_path.open("a", encoding="utf-8") as log_handle, pytest.raises(RuntimeError) as raised:
        worker._run_evaluator(
            ("unused",),
            tmp_path,
            {},
            log_handle,
            log_path,
            gate=None,
            gpu_id="0",
        )
    assert "ValueError: unrelated policy bug" in str(raised.value)
    assert not any(pattern.search(str(raised.value).lower()) for pattern in OOM_PATTERNS)


def test_prepare_worker_shader_cache_isolates_and_seeds_from_canonical(tmp_path: Path) -> None:
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    env_root = tmp_path / "env"
    fake_py = env_root / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("", encoding="utf-8")
    gl_dir = (
        env_root / "lib" / "python3.11" / "site-packages" / "isaacsim" / "kit" / "cache"
        / "nv_shadercache" / "GLCache" / "drv" / "gpu"
    )
    gl_dir.mkdir(parents=True)
    payload = b"x" * (2 * 1024 * 1024)
    (gl_dir / "abc.bin").write_bytes(payload)
    (gl_dir / "abc.toc").write_bytes(b"toc-data")

    w0 = worker._prepare_worker_shader_cache(fake_py, 0)
    w1 = worker._prepare_worker_shader_cache(fake_py, 1)
    assert w0 is not None and w1 is not None
    assert w0.name == "nv_shadercache"
    assert w1.name == "nv_shadercache-worker-001"
    assert (w1 / "GLCache" / "drv" / "gpu" / "abc.bin").read_bytes() == payload
    assert (w1 / "GLCache" / "drv" / "gpu" / "abc.toc").read_bytes() == b"toc-data"


def test_fast_rigid_physics_gated_on_fast_eval_mode(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from roboscope_kit.runtime.benchmarks.robodojo.adapter import (
        RoboDojoBenchmarkAdapter,
        RoboDojoRuntimeConfig,
    )

    cfg = RoboDojoRuntimeConfig(
        python=tmp_path / "python",
        benchmark_root=tmp_path / "RoboDojo",
        suite="arx_x5",
        tasks=("cover_blocks",),
        episodes={"cover_blocks": 1},
        episode_shard_size=1,
        seed=1,
        cpu_threads=2,
        fast_rigid_physics=True,
        persistent_simulator=True,
    )
    adapter = RoboDojoBenchmarkAdapter(cfg)

    def _ctx(eval_mode: str):
        return SimpleNamespace(
            worker_id=0,
            gpu_device="0",
            replica_socket=tmp_path / "p.sock",
            queue_dir=tmp_path / "q",
            state_dir=tmp_path / "s",
            output_dir=tmp_path / "o",
            execution_contract=SimpleNamespace(
                action_representation="robodojo.x5-joint-v1",
                image_sizes={},
                step_observation_updates=False,
                observation_stride=1,
                interactive=True,
                eval_mode=eval_mode,
                max_workers_per_replica=1,
            ),
        )

    strict_cmd = adapter.worker_process(_ctx("strict")).command
    fast_cmd = adapter.worker_process(_ctx("fast")).command
    assert "--persistent-simulator" in strict_cmd
    assert "--fast-rigid-physics" not in strict_cmd
    assert "--persistent-simulator" in fast_cmd
    assert "--fast-rigid-physics" in fast_cmd


def test_persistent_simulator_reuses_single_process_across_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from roboscope_kit.runtime.benchmark import WorkItem
    from roboscope_kit.runtime.benchmarks.robodojo import worker

    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "YES")

    root = tmp_path / "RoboDojo"
    main_py = root / "src/eval_client/main.py"
    main_py.parent.mkdir(parents=True)
    pids_path = tmp_path / "pids.jsonl"
    main_py.write_text(
        "import argparse, json, os, socket\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--control_socket', required=True)\n"
        "args, _ = p.parse_known_args()\n"
        "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
        "s.connect(args.control_socket)\n"
        "r, w = s.makefile('r', encoding='utf-8'), s.makefile('w', encoding='utf-8')\n"
        "w.write(json.dumps({'status': 'ready', 'pid': os.getpid()}) + '\\n'); w.flush()\n"
        "for line in r:\n"
        "    req = json.loads(line)\n"
        "    if req['cmd'] == 'shutdown':\n"
        "        w.write(json.dumps({'status': 'bye'}) + '\\n'); w.flush(); break\n"
        "    task, seed, run_id = req['task_name'], req['seed'], req['run_id']\n"
        "    layouts = req['layout_ids']\n"
        "    if req.get('first_observation'):\n"
        "        Path(req['first_observation']).write_text('', encoding='utf-8')\n"
        "    out = (\n"
        "        Path('eval_result/RoboDojo') / task / 'RoboScopeKit/arx_x5'\n"
        "        / f'{seed}_roboscope' / run_id / '_result.json'\n"
        "    )\n"
        "    out.parent.mkdir(parents=True, exist_ok=True)\n"
        "    details = {\n"
        "        str(i): {\n"
        "            'layout_id': lid, 'success': True, 'score': 1.0,\n"
        "            'roboscope_steps': 5, 'roboscope_elapsed_s': 0.1,\n"
        "        }\n"
        "        for i, lid in enumerate(layouts)\n"
        "    }\n"
        "    out.write_text(json.dumps({'eval_time': len(details), 'details': details}), encoding='utf-8')\n"
        f"    with open({str(pids_path)!r}, 'a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps({'pid': os.getpid(), 'task': task, 'layouts': layouts}) + '\\n')\n"
        "    w.write(json.dumps({'status': 'ok', 'timings': {}}) + '\\n'); w.flush()\n",
        encoding="utf-8",
    )
    (tmp_path / "licenses.json").write_text(
        json.dumps({"robodojo": {"accepted": True, "terms": []}}),
        encoding="utf-8",
    )

    gate = worker.StartGate(tmp_path / "slots", 0)
    log_path = tmp_path / "out/native-logs/worker-000-persistent.log"
    psim = worker.PersistentSimulator(0, tmp_path / "state", log_path, gate)
    args = SimpleNamespace(
        worker_id=0, gpu_id="0", policy_socket=tmp_path / "policy.sock",
        action_representation="robodojo.x5-joint-v1", benchmark_python=Path(sys.executable),
        benchmark_root=root, queue_dir=tmp_path / "q", worker_state_dir=tmp_path / "state",
        output_dir=tmp_path / "out", unpaced_render=False, control_state_reuse=False,
        physics_threads=None, deferred_batch_planner=False, compact_physx_buffers=False,
        headless_experience=False, simulator_start_slots=0, simulator_start_free_gpu_mib=0,
        envs_per_worker=1, fast_reset=False, render_warmup_frames=-1, max_batch_size=1,
        persistent_simulator=True, step_observation_updates=False, interactive_policy=True,
        observation_stride=1, observation_queue_size=0, camera_size=[],
    )
    item1 = WorkItem(0, "t1", "cover_blocks", {"task": "cover_blocks", "seed": 1, "start": 0, "count": 1}, 1)
    item2 = WorkItem(1, "t2", "make_toast", {"task": "make_toast", "seed": 1, "start": 0, "count": 1}, 1)
    try:
        r1 = worker.run_batch(args, [item1], persistent_sim=psim)
        r2 = worker.run_batch(args, [item2], persistent_sim=psim)
    finally:
        psim.close()
    assert r1[0].records[0].record_id == "cover_blocks-1-0000"
    assert r2[0].records[0].record_id == "make_toast-1-0000"
    calls = [json.loads(line) for line in pids_path.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2
    assert calls[0]["pid"] == calls[1]["pid"]
    assert [c["task"] for c in calls] == ["cover_blocks", "make_toast"]
