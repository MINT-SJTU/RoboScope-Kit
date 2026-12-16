# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Tests for interactive policy protocol, RoboDojo interactive loop, autotune cap, and PyRUA helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from roboscope_kit import (
    ANY_SIZE,
    ActionChunk,
    BenchmarkName,
    EpisodeContext,
    EpisodeControl,
    Observation,
    Policy,
    PolicyCapabilities,
    PolicyClient,
    PolicyServer,
    PolicyState,
    SessionContext,
    get_benchmark_spec,
)
from roboscope_kit.benchmark_specs import benchmark_camera_support
from roboscope_kit.client import PolicyRemoteError
from roboscope_kit.policy import PolicyExecutionContract, negotiate_policy_action_contract
from roboscope_kit.runtime.benchmark.adapters import WorkerContext
from roboscope_kit.runtime.benchmark.autotune import (
    AutotuneBounds,
    AutotuneLimits,
    BenchmarkAutotuneController,
)
from roboscope_kit.runtime.benchmark.policy_process import PolicyProcessAdapter
from roboscope_kit.runtime.benchmarks.robodojo.adapter import (
    RoboDojoBenchmarkAdapter,
    RoboDojoRuntimeConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_module(relative_path: str, name: str | None = None) -> ModuleType:
    path = REPO_ROOT / relative_path
    mod_name = name or f"_test_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _robodojo_obs(episode_id: str = "ep-1", step: int = 0) -> Observation:
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    return Observation(
        episode_id=episode_id,
        step=step,
        features={
            "images.head": img,
            "images.left_wrist": img,
            "images.right_wrist": img,
            "state.joints": np.zeros(14, dtype=np.float32),
            "state.ee_pose": np.zeros(14, dtype=np.float32),
            "language.instruction": "stack blocks",
        },
        metadata={"robodojo_native": {"state": {}, "vision": {}, "other": {}}},
    )


class _DummyInteractivePolicy(Policy):
    def __init__(self) -> None:
        self.polls = 0
        self.outcomes: list[tuple[str, dict[str, Any]]] = []

    def load(self, context: SessionContext) -> PolicyCapabilities:
        return PolicyCapabilities(
            supported_benchmarks=("robodojo",),
            supported_suites={"robodojo": ("arx_x5",)},
            required_features=(
                "images.head",
                "images.left_wrist",
                "images.right_wrist",
                "state.joints",
                "state.ee_pose",
                "language.instruction",
            ),
            supported_action_chunk_sizes=(1, 2, 3),
            action_representations={"robodojo": "robodojo.x5-joint-v1"},
            interactive_benchmarks=("robodojo",),
            max_workers_per_replica=1,
        )

    def act(self, observation: Observation) -> ActionChunk | EpisodeControl:
        return EpisodeControl("wait")

    def poll(self, episode_id: str) -> ActionChunk | EpisodeControl:
        self.polls += 1
        if self.polls == 1:
            return ActionChunk(np.zeros((3, 14), dtype=np.float32), observe_images=False)
        if self.polls == 2:
            return EpisodeControl("observe")
        return EpisodeControl("finish")

    def episode_outcome(self, episode_id: str, outcome: dict[str, Any]) -> None:
        self.outcomes.append((episode_id, dict(outcome)))


def test_episode_control_and_capabilities_validation() -> None:
    assert EpisodeControl("wait").to_dict() == {"kind": "wait"}
    assert EpisodeControl("finish").to_dict() == {"kind": "finish"}
    assert EpisodeControl("observe").to_dict() == {"kind": "observe"}
    with pytest.raises(ValueError, match="'wait', 'finish', or 'observe'"):
        EpisodeControl("pause")
    c_no_img = ActionChunk(np.zeros(14, dtype=np.float32), observe_images=False)
    assert c_no_img.to_dict()["observe_images"] is False
    assert ActionChunk.from_dict(c_no_img.to_dict()).observe_images is False
    assert "observe_images" not in ActionChunk(np.zeros(14, dtype=np.float32)).to_dict()

    for bench in ("robodojo", "libero", "libero_plus", "libero_pro"):
        caps = PolicyCapabilities(
            supported_benchmarks=(bench,),
            required_features=("state.proprioception",),
            interactive_benchmarks=(bench,),
        )
        assert caps.interactive_benchmarks == (bench,)

    with pytest.raises(ValueError, match="interactive benchmarks"):
        PolicyCapabilities(
            supported_benchmarks=("toy",),
            required_features=("state.proprioception",),
            interactive_benchmarks=("toy",),
        )
    with pytest.raises(ValueError, match="cannot combine"):
        PolicyCapabilities(
            supported_benchmarks=("robodojo",),
            required_features=("state.joints",),
            interactive_benchmarks=("robodojo",),
            max_batch_size=2,
        )
    with pytest.raises(ValueError, match="max_workers_per_replica"):
        PolicyCapabilities(
            supported_benchmarks=("robodojo",),
            required_features=("state.joints",),
            max_workers_per_replica=0,
        )


def test_interactive_policy_server_client_roundtrip() -> None:
    policy = _DummyInteractivePolicy()
    with tempfile.TemporaryDirectory() as td:
        sock = Path(td) / "policy.sock"
        server = PolicyServer(policy, sock)
        thread = threading.Thread(target=server.serve, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5.0
            while not sock.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            with PolicyClient(sock, timeout_s=10.0) as client:
                client.wait_until_ready(timeout_s=5.0)
                spec = get_benchmark_spec(BenchmarkName.ROBODOJO, "arx_x5")
                caps = client.load(SessionContext(session_id="s1", benchmark=spec, checkpoint_path="ckpt"))
                assert caps.interactive_benchmarks == ("robodojo",)
                assert caps.max_workers_per_replica == 1
                client.reset(EpisodeContext(episode_id="ep-1", task_id="cover_blocks"))
                ans1 = client.act(_robodojo_obs("ep-1", 0))
                assert ans1 == EpisodeControl("wait")
                ans2 = client.poll("ep-1")
                assert isinstance(ans2, ActionChunk)
                assert ans2.actions.shape == (3, 14)
                assert ans2.observe_images is False
                state_only_obs = Observation(
                    episode_id="ep-1",
                    step=3,
                    features={
                        "state.joints": np.zeros(14, dtype=np.float32),
                        "state.ee_pose": np.zeros(14, dtype=np.float32),
                        "language.instruction": "stack blocks",
                    },
                    metadata={"images_omitted": True},
                )
                assert client.act(state_only_obs) == EpisodeControl("wait")
                ans3 = client.poll("ep-1")
                assert ans3 == EpisodeControl("observe")
                ans4 = client.poll("ep-1")
                assert ans4 == EpisodeControl("finish")
                client.episode_outcome("ep-1", {"success": True, "step": 3})
                assert policy.outcomes == [("ep-1", {"success": True, "step": 3})]
                with pytest.raises(PolicyRemoteError, match="act_batch"):
                    client.act_batch((_robodojo_obs("ep-1", 1),))
                client.end_episode("ep-1")
                client.unload()
        finally:
            server.state = PolicyState.CLOSED
            thread.join(timeout=5.0)


def test_robodojo_adapter_interactive_fast_mode_forces_single_env(tmp_path: Path) -> None:
    cfg = RoboDojoRuntimeConfig(
        python=tmp_path / "python",
        benchmark_root=tmp_path / "RoboDojo",
        suite="arx_x5",
        tasks=("cover_blocks",),
        episodes={"cover_blocks": 2},
        episode_shard_size=1,
        seed=1,
        cpu_threads=2,
        fast_envs_per_worker=10,
        fast_reset=True,
        fast_render_warmup_frames=3,
    )
    adapter = RoboDojoBenchmarkAdapter(cfg)
    contract = PolicyExecutionContract(
        benchmark="robodojo",
        action_representation="robodojo.x5-joint-v1",
        interactive=True,
        eval_mode="fast",
    )
    ctx = WorkerContext(
        worker_id=0,
        gpu_slot=0,
        gpu_device="0",
        replica_id=0,
        replica_port=8000,
        replica_socket=tmp_path / "policy.sock",
        queue_dir=tmp_path / "queue",
        state_dir=tmp_path / "state",
        output_dir=tmp_path / "out",
        execution_contract=contract,
    )
    spec = adapter.worker_process(ctx)
    assert "--interactive-policy" in spec.command
    assert "--envs-per-worker" not in spec.command
    assert "--fast-reset" in spec.command
    assert "--render-warmup-frames" in spec.command


def test_deploy_interactive_chunk_and_warmup_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    deploy = _load_module("benchmarks/robodojo/roboscope_policy/deploy.py")

    class _FakeObsManager:
        def __init__(self) -> None:
            self.skipped_renders = 0

        def render_for_capture(self) -> None:
            self.skipped_renders += 1

    class _FakeEnv:
        task_name = "cover_blocks"
        env_seeds = (0,)
        num_envs = 1
        step_lim = 50
        eval_seed = 0

        def __init__(self) -> None:
            self.take_action_cnt = [0]
            self.success = [False]
            self.obs_manager = _FakeObsManager()
            self.obs_calls = 0

        def is_episode_end(self) -> bool:
            return self.take_action_cnt[0] >= self.step_lim

        def get_running_env_idx_list(self) -> list[int]:
            return [0]

        def get_obs(self) -> dict[str, Any]:
            self.obs_calls += 1
            img = np.zeros((2, 2, 3), dtype=np.uint8)
            arm = {
                f"{side}_{name}": np.zeros(size, dtype=np.float32)
                for side in ("left", "right")
                for name, size in (("arm_joint_state", 6), ("ee_joint_state", 1), ("ee_pose", 7))
            }
            return {
                "vision": {c: {"color": img} for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
                "state": arm,
                "instruction": "cover",
            }

        def take_action(self, action: dict[str, Any]) -> None:
            self.take_action_cnt[0] += 1

    class _FakeClient:
        def __init__(self) -> None:
            self.episode_id = ""
            self.acts = 0
            self.polls = 0
            self.outcomes: list[tuple[str, dict[str, Any]]] = []
            self.ended: list[str | None] = []

        def begin_episode(self, task: str, layout_id: int) -> str:
            self.episode_id = "ep-1"
            return self.episode_id

        def act(self, obs: Observation) -> Any:
            self.acts += 1
            if self.acts == 1:
                return EpisodeControl("wait")
            return EpisodeControl("finish")

        def poll(self, episode_id: str) -> Any:
            self.polls += 1
            return np.zeros((10, 14), dtype=np.float32)

        def episode_outcome(self, episode_id: str, outcome: dict[str, Any]) -> None:
            self.outcomes.append((episode_id, outcome))

        def end_episode(self, episode_id: str | None = None) -> None:
            self.ended.append(episode_id)
            self.episode_id = ""

    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION", "robodojo.x5-joint-v1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_STEP_UPDATES", "0")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_INTERACTIVE", "1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES", "3")

    env = _FakeEnv()
    client = _FakeClient()
    deploy.eval_one_episode(env, client)

    # 10-step chunk -> 9 intermediate steps, only last 3 warmup frames rendered, plus 2 get_obs() calls.
    assert env.take_action_cnt[0] == 10
    assert env.obs_calls == 2
    assert env.obs_manager.skipped_renders == 3
    assert client.polls == 1
    assert len(client.outcomes) == 1
    assert client.outcomes[0][1]["step"] == 10
    assert client.ended == ["ep-1"]


def test_policy_process_maximum_workers_per_replica(tmp_path: Path) -> None:
    adapter = PolicyProcessAdapter(
        benchmark=BenchmarkName.ROBODOJO,
        suite="arx_x5",
        benchmark_spec=get_benchmark_spec(BenchmarkName.ROBODOJO, "arx_x5"),
        checkpoint_path=tmp_path / "ckpt",
        command=("python", "policy.py"),
        cwd=tmp_path,
    )
    assert adapter.maximum_workers_per_replica() is None
    adapter.capabilities[0] = PolicyCapabilities(
        supported_benchmarks=("robodojo",),
        required_features=("state.joints",),
        max_workers_per_replica=1,
    )
    assert adapter.maximum_workers_per_replica() == 1


def test_diagonal_autotune_respects_max_workers_per_replica(tmp_path: Path) -> None:
    seen: list[tuple[int, int]] = []

    def measure(k: int, g: int, probe_limits: Any, progress_cb: Any) -> tuple[dict[str, Any], int]:
        seen.append((k, g))
        assert k <= g, f"exceeded max_workers_per_replica=1 with K={k}, g={g}"
        rate = 10.0 * k
        output = {
            "benchmark": {"bound_hint": "gpu_infer"},
            "result": {
                "steps_per_s": rate,
                "steady_steps_per_s": rate,
                "episodes": k * 2,
                "total_episodes": k * 2,
                "successes": k * 2,
                "success_rate": 1.0,
            },
            "resources": {
                "cpu": {"cpu_cores": float(k), "throttle_time_ratio": 0.0},
                "gpu": {
                    "mean_utilization": 0.4,
                    "peak_memory_bytes": 4 * 1024**3 * g,
                },
            },
            "recovery": {
                "initial_workers_per_gpu": {"0": k},
                "final_workers_per_gpu": {"0": k},
                "worker_failures": [],
                "oom_events": 0,
            },
            "server": {
                "replicas": {
                    str(i): {"max_workers_per_replica": 1} for i in range(g)
                }
            },
        }
        return output, 2 * 1024**3

    bounds = AutotuneBounds(
        gpu_count=1,
        cpu_cores=12.0,
        max_workers=8,
        max_replicas=2,
        worker_cpu_cores=1.0,
        vram_per_gpu_bytes=24 * 1024**3,
        max_workers_hard=8,
        host_memory_bytes=32 * 1024**3,
    )
    controller = BenchmarkAutotuneController(
        measure=measure,
        output_dir=tmp_path / "autotune",
        bounds=bounds,
        limits=AutotuneLimits(strategy="diagonal"),
    )
    selected = controller.run()
    assert seen == [(1, 1), (2, 2)]
    assert selected["k"] == 2
    assert selected["g"] == 2


def test_deploy_on_demand_visual_capture_and_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    deploy = _load_module("benchmarks/robodojo/roboscope_policy/deploy.py")

    class _FakeObsManager:
        def __init__(self) -> None:
            self.capture_manager = object()
            self.skipped_renders = 0
            self.state_only_reads = 0
            self.cached_full_reads = 0

        def render_for_capture(self) -> None:
            self.skipped_renders += 1

        def get_obs(self, env_idx_list: list[int] | None = None) -> dict[int, dict[str, Any]]:
            del env_idx_list
            arm = {
                f"{side}_{name}": np.zeros(size, dtype=np.float32)
                for side in ("left", "right")
                for name, size in (("arm_joint_state", 6), ("ee_joint_state", 1), ("ee_pose", 7))
            }
            if self.capture_manager is None:
                self.state_only_reads += 1
                return {0: {"vision": {}, "state": arm, "instruction": "cover"}}
            self.cached_full_reads += 1
            img = np.zeros((2, 2, 3), dtype=np.uint8)
            return {
                0: {
                    "vision": {c: {"color": img} for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
                    "state": arm,
                    "instruction": "cover",
                }
            }

    class _FakeEnv:
        task_name = "cover_blocks"
        env_seeds = (0,)
        num_envs = 1
        step_lim = 50
        eval_seed = 0

        def __init__(self) -> None:
            self.take_action_cnt = [0]
            self.success = [False]
            self.obs_manager = _FakeObsManager()
            self.full_obs_calls = 0

        def is_episode_end(self) -> bool:
            return self.take_action_cnt[0] >= self.step_lim

        def get_running_env_idx_list(self) -> list[int]:
            return [0]

        def get_obs(self) -> dict[str, Any]:
            self.full_obs_calls += 1
            img = np.zeros((2, 2, 3), dtype=np.uint8)
            arm = {
                f"{side}_{name}": np.zeros(size, dtype=np.float32)
                for side in ("left", "right")
                for name, size in (("arm_joint_state", 6), ("ee_joint_state", 1), ("ee_pose", 7))
            }
            return {
                "vision": {c: {"color": img} for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
                "state": arm,
                "instruction": "cover",
            }

        def take_action(self, action: dict[str, Any]) -> None:
            del action
            self.take_action_cnt[0] += 1

    class _FakeClient:
        def __init__(self) -> None:
            self.episode_id = ""
            self.seen_images_omitted: list[bool] = []
            self.step = 0

        def begin_episode(self, task: str, layout_id: int) -> str:
            del task, layout_id
            self.episode_id = "ep-ondemand"
            return self.episode_id

        def act(self, obs: Observation) -> Any:
            self.seen_images_omitted.append(bool(obs.metadata.get("images_omitted")))
            self.step += 1
            # 5 closed-loop state-only steps, then on-demand visual capture, then finish.
            if self.step <= 5:
                return ActionChunk(np.zeros(14, dtype=np.float32), observe_images=False)
            if self.step == 6:
                return EpisodeControl("observe")
            return EpisodeControl("finish")

        def poll(self, episode_id: str) -> Any:
            del episode_id
            return EpisodeControl("finish")

        def episode_outcome(self, episode_id: str, outcome: dict[str, Any]) -> None:
            del episode_id, outcome

        def end_episode(self, episode_id: str | None = None) -> None:
            del episode_id
            self.episode_id = ""

    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION", "robodojo.x5-joint-v1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_STEP_UPDATES", "0")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_INTERACTIVE", "1")

    # fast mode (warmup=3): 5 unrendered state-only steps, then observe flushes 3 warmup renders + 1 get_obs.
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES", "3")
    env_fast = _FakeEnv()
    cli_fast = _FakeClient()
    deploy.eval_one_episode(env_fast, cli_fast)
    assert env_fast.take_action_cnt[0] == 5
    assert env_fast.full_obs_calls == 2  # initial step 0 + on-demand observe after step 5
    assert env_fast.obs_manager.state_only_reads == 5
    assert env_fast.obs_manager.skipped_renders == 3
    assert cli_fast.seen_images_omitted == [False, True, True, True, True, True, False]

    # strict mode (warmup=-1): renders every step once for RTX equivalence, reuses rendered buffer on observe.
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES", "-1")
    env_strict = _FakeEnv()
    cli_strict = _FakeClient()
    deploy.eval_one_episode(env_strict, cli_strict)
    assert env_strict.take_action_cnt[0] == 5
    assert env_strict.full_obs_calls == 1
    assert env_strict.obs_manager.cached_full_reads == 1
    assert env_strict.obs_manager.state_only_reads == 5
    assert env_strict.obs_manager.skipped_renders == 5


def test_agentic_example_helpers(tmp_path: Path) -> None:
    pyrua = _load_module("examples/pyrua_lean/pyrua_lean_policy.py", "pyrua_lean_policy_test")
    agy = _load_module("examples/pyrua_lean/agy_runtime.py", "agy_runtime_test")
    hexa = _load_module("examples/hexashell/hexashell_policy.py", "hexashell_policy_test")

    # PyRUA-Lean action_or_control handles finish, wait, observe, single action, and multi-step chunks.
    assert pyrua.action_or_control([]) == EpisodeControl("finish")
    assert pyrua.action_or_control([{"pyrualean": "wait"}]) == EpisodeControl("wait")
    assert pyrua.action_or_control([{"pyrualean": "observe"}]) == EpisodeControl("observe")
    one = {
        "left_arm_joint_state": [0.0] * 6,
        "left_ee_joint_state": [1.0],
        "right_arm_joint_state": [0.1] * 6,
        "right_ee_joint_state": [0.0],
    }
    c1 = pyrua.action_or_control([one], observe_images=False)
    assert isinstance(c1, ActionChunk) and c1.actions.shape == (14,) and c1.observe_images is False
    c3 = pyrua.action_or_control([one, one, one])
    assert isinstance(c3, ActionChunk) and c3.actions.shape == (3, 14) and c3.observe_images is True

    # HexaShell vector & observation reconstruction (full and state-only).
    vec = hexa.action_dict_to_vector(one)
    assert vec.shape == (14,) and vec[6] == 1.0
    obs_state_only = Observation(
        episode_id="ep-h",
        step=4,
        features={
            "state.joints": np.zeros(14, dtype=np.float32),
            "state.ee_pose": np.zeros(14, dtype=np.float32),
            "language.instruction": "cover blocks",
        },
        metadata={"images_omitted": True, "robodojo_status": {"step": 4, "step_limit": 500}},
    )
    hx = hexa.observation_to_hexashell(obs_state_only)
    assert hx["vision"] == {}
    assert hx["additional_info"]["hexashell"]["step"] == 4

    # agy_runtime event parser and MCP config writer.
    cfg = agy._write_mcp_config(tmp_path, "http://127.0.0.1:12345/mcp/")
    assert json.loads(cfg.read_text(encoding="utf-8")) == {
        "mcpServers": {"pyrualean": {"url": "http://127.0.0.1:12345/mcp/"}}
    }
    ev_path = tmp_path / "agy_events.jsonl"
    ev_path.write_text(
        "\n".join([
            json.dumps({"event": "init", "conversation_id": "conv-1"}),
            json.dumps({
                "event": "step_update",
                "step_update": {
                    "state": "DONE",
                    "step_type": "tool",
                    "tool_name": "call_mcp_tool",
                    "duration_seconds": 0.4,
                    "tool_info": {"parameters": {"ServerName": "pyrualean", "ToolName": "python"}},
                },
            }),
            json.dumps({
                "event": "result",
                "result": {
                    "status": "SUCCESS",
                    "duration_seconds": 5.2,
                    "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 50},
                },
            }),
        ])
        + "\n",
        encoding="utf-8",
    )
    audit = agy._parse_agy_events(ev_path)
    assert audit["mcp_calls"] == 1
    assert audit["tool_calls"] == {"pyrualean:python": 1}
    assert audit["input_tokens"] == 100
    assert audit["cached_input_tokens"] == 50
    assert audit["schema_read_calls"] == 0


def test_deploy_maybe_disable_video(monkeypatch: pytest.MonkeyPatch) -> None:
    deploy = _load_module("benchmarks/robodojo/roboscope_policy/deploy.py")

    class _FakeEnv:
        def __init__(self) -> None:
            self.enable_video = True
            self.stream_calls = 0

        def _stream_vision(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.stream_calls += 1

    monkeypatch.delenv("ROBOSCOPE_ROBODOJO_SKIP_VIDEO", raising=False)
    env_keep = _FakeEnv()
    deploy._maybe_disable_video(env_keep)
    env_keep._stream_vision()
    assert env_keep.enable_video is True
    assert env_keep.stream_calls == 1

    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_SKIP_VIDEO", "1")
    env_skip = _FakeEnv()
    deploy._maybe_disable_video(env_skip)
    env_skip._stream_vision()
    assert env_skip.stream_calls == 0


def test_inference_pool_cuda_mps_skips_attach_check_for_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from roboscope_kit.runtime.benchmark import processes as proc_mod
    from roboscope_kit.runtime.benchmark.adapters import ProcessSpec, ReplicaContext

    class _FakeProc:
        pid = 42424

        def poll(self) -> int | None:
            return None

    class _FakeManaged:
        def __init__(self, spec: ProcessSpec) -> None:
            self.spec = spec
            self.process = _FakeProc()

        def stop(self) -> None:
            pass

    class _FakeMps:
        def __init__(self) -> None:
            self.attached_pids: list[int] = []

        def client_env(self, gpu_slot: int) -> dict[str, str]:
            return {"CUDA_MPS_PIPE_DIRECTORY": f"/tmp/mps-{gpu_slot}"}

        def require_attached(self, pid: int) -> None:
            self.attached_pids.append(pid)

        def terminate_clients(self, pid: int) -> None:
            del pid

    class _FakeAdapter:
        def __init__(self, interactive: bool) -> None:
            self._interactive = interactive
            self.seen_env: dict[str, str] = {}

        def replica_process(self, context: ReplicaContext) -> ProcessSpec:
            del context
            return ProcessSpec(command=("python3", "-c", "pass"), env={})

        def initialize_replica(self, context: ReplicaContext) -> None:
            del context

        def execution_contract(self) -> PolicyExecutionContract:
            return PolicyExecutionContract(
                benchmark="robodojo",
                action_representation="robodojo.x5-joint-v1",
                action_representation_source="policy",
                interactive=self._interactive,
            )

        def healthcheck_replica(self, context: ReplicaContext) -> None:
            del context

        def release_replica(self, context: ReplicaContext) -> None:
            del context

    started_envs: list[dict[str, str]] = []

    def _fake_start(spec: ProcessSpec, log_path: Path, ready_timeout_s: float, **kwargs: Any) -> Any:
        del log_path, ready_timeout_s, kwargs
        started_envs.append(dict(spec.env))
        return _FakeManaged(spec)

    monkeypatch.setattr(proc_mod, "start_process", _fake_start)

    for interactive, expected_pids in ((True, []), (False, [42424])):
        mps = _FakeMps()
        pool = proc_mod.InferencePool(
            adapter=_FakeAdapter(interactive=interactive),
            output_dir=tmp_path / f"pool-{interactive}",
            gpu_devices=("0",),
            base_port=18000,
            ready_timeout_s=5.0,
            cuda_mps=mps,
        )
        ctx = ReplicaContext(
            replica_id=0,
            gpu_slot=0,
            gpu_device="0",
            port=18000,
            socket_path=tmp_path / f"sock-{interactive}.sock",
            output_dir=tmp_path,
        )
        pool._launch_replica(ctx, ready_timeout_s=5.0)
        assert mps.attached_pids == expected_pids
    assert all("CUDA_MPS_PIPE_DIRECTORY" in env for env in started_envs)


def test_strict_on_demand_observe_does_not_double_render(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    deploy_path = Path(__file__).resolve().parents[3] / "benchmarks/robodojo/roboscope_policy/deploy.py"
    spec = importlib.util.spec_from_file_location("_robodojo_deploy_test", deploy_path)
    assert spec is not None and spec.loader is not None
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)

    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_ACTION_REPRESENTATION", "robodojo.x5-joint-v1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_INTERACTIVE", "1")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_STEP_UPDATES", "0")
    monkeypatch.setenv("ROBOSCOPE_ROBODOJO_RENDER_WARMUP_FRAMES", "-1")

    img = np.zeros((4, 4, 3), dtype=np.uint8)
    arm = {
        f"{side}_{name}": np.zeros(size, dtype=np.float32)
        for side in ("left", "right")
        for name, size in (("arm_joint_state", 6), ("ee_joint_state", 1), ("ee_pose", 7))
    }
    raw_full = {
        "instruction": "test",
        "state": arm,
        "vision": {c: {"color": img} for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
    }

    class _ObsMgr:
        def __init__(self) -> None:
            self.capture_manager = object()
            self.render_calls = 0
            self.obs_calls = 0

        def render_for_capture(self) -> None:
            self.render_calls += 1

        def get_obs(self, env_idx_list=None):
            del env_idx_list
            self.obs_calls += 1
            if self.capture_manager is None:
                return {0: {k: v for k, v in raw_full.items() if k != "vision"}}
            return {0: raw_full}

    class _FakeEnv:
        task_name = "cover_blocks"
        env_seeds = [0]
        step_lim = 10
        eval_seed = 1
        success = [False]
        end_flag = [False]

        def __init__(self) -> None:
            self.take_action_cnt = [0]
            self.obs_manager = _ObsMgr()

        def is_episode_end(self) -> bool:
            return self.take_action_cnt[0] >= 3

        def get_obs(self):
            self.obs_manager.render_for_capture()
            return self.obs_manager.get_obs([0])[0]

        def take_action(self, _action) -> None:
            self.take_action_cnt[0] += 1

    class _FakeClient:
        episode_id = "ep-1"

        def __init__(self) -> None:
            self.answers = iter([
                ActionChunk(actions=np.zeros((1, 14), dtype=np.float32), observe_images=False),
                ActionChunk(actions=np.zeros((1, 14), dtype=np.float32), observe_images=False),
                EpisodeControl("observe"),
                EpisodeControl("finish"),
            ])
            self.seen_images: list[bool] = []

        def begin_episode(self, task: str, layout_id: int) -> str:
            del task, layout_id
            return self.episode_id

        def act(self, observation: Observation):
            self.seen_images.append("images.head" in observation.features)
            return next(self.answers)

        def episode_outcome(self, episode_id: str, outcome: dict[str, Any]) -> None:
            del episode_id, outcome

        def end_episode(self, episode_id: str | None = None) -> None:
            del episode_id
            self.episode_id = None

    env = _FakeEnv()
    client = _FakeClient()
    deploy.eval_one_episode(env, client)
    # 1 initial render at step 0 + 1 render per step (steps 1 and 2) = 3 total (no extra render on observe).
    assert env.obs_manager.render_calls == 3
    assert client.seen_images == [True, False, False, True]


def test_libero_adapters_pass_interactive_flag(tmp_path: Path) -> None:
    from roboscope_kit.runtime.benchmark import WorkerContext
    from roboscope_kit.runtime.benchmarks.libero.adapter import (
        LiberoBenchmarkAdapter,
        LiberoRuntimeConfig,
    )
    from roboscope_kit.runtime.benchmarks.libero_plus.adapter import (
        LiberoPlusBenchmarkAdapter,
        LiberoPlusRuntimeConfig,
    )
    from roboscope_kit.runtime.benchmarks.libero_pro.adapter import (
        LiberoProBenchmarkAdapter,
        LiberoProRuntimeConfig,
    )

    libero_home = tmp_path / "LIBERO"
    (libero_home / "libero" / "libero").mkdir(parents=True)
    contract = PolicyExecutionContract(
        benchmark="libero",
        action_representation="libero.delta-eef-v1",
        action_representation_source="policy",
        observation_stride=1,
        observation_stride_source="safe_default",
        step_observation_updates=False,
        interactive=True,
        eval_mode="strict",
    )
    ctx = WorkerContext(
        worker_id=0,
        gpu_slot=0,
        gpu_device="0",
        replica_id=0,
        replica_port=0,
        replica_socket=tmp_path / "p.sock",
        queue_dir=tmp_path / "q",
        state_dir=tmp_path / "s",
        output_dir=tmp_path / "o",
        execution_contract=contract,
    )
    spec = LiberoBenchmarkAdapter(
        LiberoRuntimeConfig(
            python=Path("/bin/python"),
            libero_home=libero_home,
            libero_config_path=tmp_path / "cfg" / "config.yaml",
            suite="libero_spatial",
            num_tasks=1,
            num_trials=1,
        )
    ).worker_process(ctx)
    assert "--interactive-policy" in spec.command

    plus_spec = LiberoPlusBenchmarkAdapter(
        LiberoPlusRuntimeConfig(
            python=Path("/bin/python"),
            libero_home=libero_home,
            libero_config_path=tmp_path / "cfg" / "config.yaml",
            suite="libero_spatial",
            num_tasks=1,
            num_trials=1,
        )
    ).worker_process(ctx)
    assert "--interactive-policy" in plus_spec.command

    pro_spec = LiberoProBenchmarkAdapter(
        LiberoProRuntimeConfig(
            python=Path("/bin/python"),
            libero_home=libero_home,
            libero_config_path=tmp_path / "cfg" / "config.yaml",
            suite="libero_spatial_object",
            num_tasks=1,
            num_trials=1,
        )
    ).worker_process(ctx)
    assert "--interactive-policy" in pro_spec.command


def test_libero_worker_interactive_observe_on_demand_and_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    from roboscope_kit.runtime.benchmarks.libero import camera as libero_camera
    from roboscope_kit.runtime.benchmarks.libero import worker as libero_worker

    monkeypatch.setattr(libero_camera, "_verify_robosuite_version", lambda: None)
    render_counts = {"agentview_image": 0, "robot0_eye_in_hand_image": 0}

    class _Obs:
        _active = True
        modality = "image"
        _corrupter = None
        _filter = None
        _delayer = None
        _delay = 0
        _current_delay = 0.0

        def __init__(self, name: str) -> None:
            self._name = name
            self._sensor = self._render

        def _render(self, _obs_cache: Any) -> np.ndarray:
            render_counts[self._name] += 1
            return np.full((8, 8, 3), render_counts[self._name], dtype=np.uint8)

    class _InnerEnv:
        done = False

        def __init__(self) -> None:
            self._observables = {
                "agentview_image": _Obs("agentview_image"),
                "robot0_eye_in_hand_image": _Obs("robot0_eye_in_hand_image"),
            }
            self._obs_cache: dict[str, Any] = {}
            self.sim = None
            self.robots: list[Any] = []

    class _FakeLiberoEnv:
        def __init__(self) -> None:
            self.env = _InnerEnv()
            self.steps = 0

        def _make_obs(self) -> dict[str, np.ndarray]:
            return {
                "agentview_image": self.env._observables["agentview_image"]._sensor({}),
                "robot0_eye_in_hand_image": self.env._observables["robot0_eye_in_hand_image"]._sensor({}),
                "robot0_eef_pos": np.array([0.0, 0.0, 1.0], dtype=np.float32),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                "robot0_gripper_qpos": np.array([0.04, -0.04], dtype=np.float32),
                "robot0_joint_pos": np.zeros(7, dtype=np.float32),
            }

        def reset(self) -> None:
            pass

        def set_init_state(self, _state: Any) -> dict[str, np.ndarray]:
            return self._make_obs()

        def step(self, _action: Any):
            self.steps += 1
            return self._make_obs(), 0.0, False, {}

    class _FakePolicyQueue:
        def __init__(self) -> None:
            self.seen_images_omitted: list[bool] = []
            self.outcomes: list[dict[str, Any]] = []
            self.ended = False
            self._answers = iter(
                [
                    ActionChunk(np.zeros(7, dtype=np.float32), observe_images=False),
                    ActionChunk(np.zeros(7, dtype=np.float32), observe_images=False),
                    EpisodeControl("observe"),
                    EpisodeControl("finish"),
                ]
            )

        def reset(self, _ctx: EpisodeContext) -> None:
            pass

        def act_interactive(
            self,
            _obs: dict,
            _desc: str,
            _step: int,
            *,
            images_omitted: bool,
            kinematics: dict[str, Any] | None = None,
        ):
            assert kinematics is not None
            self.seen_images_omitted.append(images_omitted)
            return next(self._answers)

        def episode_outcome(self, outcome: dict[str, Any]) -> None:
            self.outcomes.append(dict(outcome))

        def end_episode(self) -> None:
            self.ended = True

    env = _FakeLiberoEnv()
    runtime = libero_worker.TaskRuntime(
        task_id=0,
        task_description="pick up the bowl",
        initial_states=np.zeros((1, 1), dtype=np.float32),
        env=env,
    )
    queue = _FakePolicyQueue()
    counters = {"camera_renders": 0, "camera_renders_skipped": 0}
    success, steps, _elapsed, _frames = libero_worker.run_episode(
        runtime,
        queue,  # type: ignore[arg-type]
        0,
        max_steps=10,
        settle_steps=2,
        save_frames=False,
        interactive=True,
        camera_counters=counters,
    )
    assert success is False
    assert steps == 2
    assert queue.seen_images_omitted == [False, True, True, False]
    # 2 cameras skipped during settle step 0 (2) + 2 motion steps with observe_images=False (4) = 6 skipped.
    assert counters["camera_renders_skipped"] == 6
    # 2 cameras rendered on final settle step (2) + 2 on EpisodeControl("observe") (2) = 4 renders.
    assert counters["camera_renders"] == 4
    assert queue.outcomes == [{"success": False, "steps": 2, "max_steps": 10}]
    assert queue.ended is True


def test_pear_and_fast_rua_example_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    for subdir in ("examples/pear", "examples/fast_rua"):
        monkeypatch.syspath_prepend(str(repo_root / subdir))

    import fast_rua_policy
    import motion_controller
    import pear_policy

    # PEAR / TurboRUA Policy.load() validates capabilities (including 512x512 image_sizes)
    pear = pear_policy.PearPolicy(
        pear_policy.parse_args(["--output-dir", str(tmp_path / "pear-out"), "--image-size", "512"])
    )
    pear_caps = pear.load(
        SessionContext(
            session_id="s-pear",
            checkpoint_path=str(tmp_path),
            benchmark=get_benchmark_spec(BenchmarkName.LIBERO, "libero_spatial"),
        )
    )
    assert pear_caps.interactive_benchmarks == ("libero", "libero_plus", "libero_pro")
    assert pear_caps.image_sizes == {
        "images.primary": ((512, 512), ANY_SIZE),
        "images.wrist": ((512, 512), ANY_SIZE),
    }

    for bench, suite in (
        (BenchmarkName.LIBERO, "libero_spatial"),
        (BenchmarkName.LIBERO_PRO, "libero_spatial_object"),
    ):
        spec = get_benchmark_spec(bench, suite)
        contract = negotiate_policy_action_contract(
            spec, pear_caps, camera_support=benchmark_camera_support(spec)
        )
        assert contract.interactive is True
        assert contract.image_sizes == {
            "images.primary": (512, 512),
            "images.wrist": (512, 512),
        }

    plus_spec = get_benchmark_spec(BenchmarkName.LIBERO_PLUS, "libero_spatial")
    plus_contract = negotiate_policy_action_contract(
        plus_spec, pear_caps, camera_support=benchmark_camera_support(plus_spec)
    )
    assert plus_contract.interactive is True
    assert "images.primary" not in plus_contract.image_sizes
    assert plus_contract.image_sizes == {"images.wrist": (512, 512)}

    # FastRUAPolicy.load() validates RoboDojo capabilities
    fake_fast_rua = tmp_path / "Fast-RUA"
    (fake_fast_rua / "harness" / "src").mkdir(parents=True)
    fast_rua = fast_rua_policy.FastRUAPolicy(
        fast_rua_policy.parse_args(
            [
                "--fast-rua-dir",
                str(fake_fast_rua),
                "--output-dir",
                str(tmp_path / "fast-rua-out"),
            ]
        )
    )
    fast_rua_caps = fast_rua.load(
        SessionContext(
            session_id="s-fast-rua",
            checkpoint_path=str(tmp_path),
            benchmark=get_benchmark_spec(BenchmarkName.ROBODOJO, "arx_x5"),
        )
    )
    assert fast_rua_caps.interactive_benchmarks == ("robodojo",)
    assert fast_rua_caps.action_representations == {"robodojo": "robodojo.x5-joint-v1"}

    # PEAR / TurboRUA JSON parsing & controller math
    raw_reply = (
        "<think>Move right and down.</think>\n"
        '```json\n{"arm": {"x": 5.0, "y": -2.0, "z": -3.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.1}, '
        '"gripper": {"width": 0.0}}\n```'
    )
    parsed = pear_policy.parse_action_json(raw_reply)
    assert parsed["arm"]["x"] == 5.0
    assert parsed["gripper"]["width"] == 0.0

    prompt = pear_policy.build_system_prompt("pick up the left bowl", mirror_left_right=True)
    assert "pick up the right bowl" in prompt
    assert "## ENVIRONMENT" in prompt

    proprio = np.zeros(16, dtype=np.float32)
    proprio[0:3] = [-0.46, 0.0, 1.112]
    proprio[3:7] = [0.0, 0.0, 0.0, 1.0]
    proprio[7:9] = [0.04, -0.04]
    kin = {
        "base_pos": [-0.56, 0.0, 0.912],
        "base_rot": np.eye(3).tolist(),
        "eef_vel": [0.0, 0.0, 0.0],
        "eef_ang_vel": [0.0, 0.0, 0.0],
        "gripper_opening": 1.0,
        "joint_margin": 1.0,
    }
    state = motion_controller.format_state(proprio, kin)
    assert state["arm"]["x"] == 10.0
    assert state["arm"]["z"] == 20.0
    assert state["gripper"]["width"] == 8.0

    ctrl = motion_controller.LiberoMotionController(proprio, kin, parsed)
    act = ctrl.next_native_action()
    assert act.shape == (7,)
    assert act[0] > 0.0 and act[1] < 0.0 and act[2] < 0.0 and act[6] == 0.0

    # Fast-RUA observation & action conversion
    action_vec = fast_rua_policy.action_dict_to_vector(
        {
            "left_arm_joint_state": [1, 2, 3, 4, 5, 6],
            "left_ee_joint_state": [0.5],
            "right_arm_joint_state": [7, 8, 9, 10, 11, 12],
            "right_ee_joint_state": [0.25],
        }
    )
    assert action_vec.shape == (14,)
    assert action_vec[6] == pytest.approx(0.5)
    assert action_vec[13] == pytest.approx(0.25)

    obs = Observation(
        episode_id="ep-1",
        step=0,
        features={
            "images.head": np.zeros((4, 4, 3), dtype=np.uint8),
            "images.left_wrist": np.zeros((4, 4, 3), dtype=np.uint8),
            "images.right_wrist": np.zeros((4, 4, 3), dtype=np.uint8),
            "state.joints": np.zeros(14, dtype=np.float32),
            "state.ee_pose": np.zeros(14, dtype=np.float32),
            "language.instruction": "stack blocks",
        },
        metadata={
            "robodojo_status": {"step": 0, "step_limit": 200},
            "robodojo_native": {
                "state": {
                    "left_arm_joint_state": np.zeros(6, dtype=np.float32),
                    "left_ee_joint_state": np.ones(1, dtype=np.float32),
                    "right_arm_joint_state": np.zeros(6, dtype=np.float32),
                    "right_ee_joint_state": np.ones(1, dtype=np.float32),
                    "left_ee_pose": np.zeros(7, dtype=np.float32),
                    "right_ee_pose": np.zeros(7, dtype=np.float32),
                },
                "vision": {
                    "cam_head": {
                        "approximate_depth": np.ones((4, 4), dtype=np.uint16),
                        "depth": np.ones((4, 4)),
                    },
                    "cam_left_wrist": {"approximate_depth": np.ones((4, 4), dtype=np.uint16)},
                },
                "other": {},
            },
        },
    )
    converted = fast_rua_policy.observation_to_fast_rua(obs, head_depth=True)
    assert "approximate_depth" in converted["vision"]["cam_head"]
    assert "depth" not in converted["vision"]["cam_head"]
    assert "approximate_depth" not in converted["vision"]["cam_left_wrist"]
    assert converted["additional_info"]["rua_harness"]["step_limit"] == 200


def test_libero_worker_interactive_disables_camera_gate_for_noisy_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from roboscope_kit.runtime.benchmarks.libero import camera as libero_camera
    from roboscope_kit.runtime.benchmarks.libero import worker as libero_worker

    monkeypatch.setattr(libero_camera, "_verify_robosuite_version", lambda: None)

    class _NoisyLiberoPlusEnv:
        noise = 1  # Mirrors LIBERO-Plus ControlEnv post-step sensor corruption flag.

        def __init__(self) -> None:
            self.env = type("_Inner", (), {"done": False, "_observables": {}, "sim": None, "robots": []})()
            self.step_calls = 0

        def _make_obs(self, *, noisy: bool) -> dict[str, np.ndarray]:
            pixel = 222 if noisy else 11
            return {
                "agentview_image": np.full((8, 8, 3), pixel, dtype=np.uint8),
                "robot0_eye_in_hand_image": np.full((8, 8, 3), 33, dtype=np.uint8),
                "robot0_eef_pos": np.array([0.0, 0.0, 1.0], dtype=np.float32),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                "robot0_gripper_qpos": np.array([0.04, -0.04], dtype=np.float32),
                "robot0_joint_pos": np.zeros(7, dtype=np.float32),
            }

        def reset(self) -> None:
            pass

        def set_init_state(self, _state: Any) -> dict[str, np.ndarray]:
            return self._make_obs(noisy=False)

        def step(self, _action: Any):
            self.step_calls += 1
            return self._make_obs(noisy=True), 0.0, False, {}

    class _PolicyQueue:
        def __init__(self) -> None:
            self.seen_pixels: list[int] = []
            self.seen_omitted: list[bool] = []
            self._answers = iter(
                [
                    ActionChunk(np.zeros(7, dtype=np.float32), observe_images=False),
                    EpisodeControl("observe"),
                    EpisodeControl("finish"),
                ]
            )

        def reset(self, _ctx: EpisodeContext) -> None:
            pass

        def act_interactive(
            self,
            obs: dict,
            _desc: str,
            _step: int,
            *,
            images_omitted: bool,
            kinematics: dict[str, Any] | None = None,
        ):
            del kinematics
            self.seen_omitted.append(images_omitted)
            self.seen_pixels.append(int(obs["agentview_image"][0, 0, 0]))
            return next(self._answers)

        def episode_outcome(self, _outcome: dict[str, Any]) -> None:
            pass

        def end_episode(self) -> None:
            pass

    runtime = libero_worker.TaskRuntime(
        task_id=0,
        task_description="pick up the bowl",
        initial_states=np.zeros((1, 1), dtype=np.float32),
        env=_NoisyLiberoPlusEnv(),
    )
    queue = _PolicyQueue()
    counters = {"camera_renders": 0, "camera_renders_skipped": 0}
    success, steps, _elapsed, _frames = libero_worker.run_episode(
        runtime,
        queue,  # type: ignore[arg-type]
        0,
        max_steps=5,
        settle_steps=1,
        save_frames=False,
        interactive=True,
        camera_counters=counters,
    )
    assert success is False
    assert steps == 1
    assert counters == {"camera_renders": 0, "camera_renders_skipped": 0}
    assert queue.seen_omitted == [False, True, False]
    assert queue.seen_pixels == [222, 222, 222]


def test_pear_and_fast_rua_propagate_episode_thread_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    for subdir in ("examples/pear", "examples/fast_rua"):
        monkeypatch.syspath_prepend(str(repo_root / subdir))

    import fast_rua_policy
    import pear_policy

    def _pear_obs() -> Observation:
        return Observation(
            episode_id="ep-1",
            step=0,
            features={
                "images.primary": np.zeros((8, 8, 3), dtype=np.uint8),
                "images.wrist": np.zeros((8, 8, 3), dtype=np.uint8),
                "state.proprioception": np.zeros(16, dtype=np.float32),
                "language.instruction": "pick up the bowl",
            },
            metadata={
                "libero_kinematics": {
                    "base_pos": [0.0, 0.0, 0.0],
                    "base_rot": np.eye(3).tolist(),
                    "eef_vel": [0.0, 0.0, 0.0],
                    "eef_ang_vel": [0.0, 0.0, 0.0],
                    "gripper_opening": 1.0,
                    "joint_margin": 1.0,
                }
            },
        )

    # 1. PEAR infrastructure/HTTP errors must propagate instead of silently ending the episode.
    pear_err = pear_policy.PearPolicy(
        pear_policy.parse_args(["--output-dir", str(tmp_path / "pear-err"), "--poll-s", "0.5"])
    )
    pear_err.load(
        SessionContext(
            session_id="s-pear-err",
            checkpoint_path=str(tmp_path),
            benchmark=get_benchmark_spec(BenchmarkName.LIBERO, "libero_spatial"),
        )
    )
    monkeypatch.setattr(
        pear_policy,
        "call_openai_chat",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("vLLM 503 unavailable")),
    )
    pear_err.reset(EpisodeContext(episode_id="ep-1", task_id="task-0"))
    with pytest.raises(RuntimeError, match="vLLM 503 unavailable"):
        pear_err.act(_pear_obs())
    pear_err.end_episode("ep-1")

    # 2. PEAR invalid model JSON output still ends the episode cleanly as a normal failure.
    pear_invalid = pear_policy.PearPolicy(
        pear_policy.parse_args(["--output-dir", str(tmp_path / "pear-invalid"), "--poll-s", "0.5"])
    )
    pear_invalid.load(
        SessionContext(
            session_id="s-pear-invalid",
            checkpoint_path=str(tmp_path),
            benchmark=get_benchmark_spec(BenchmarkName.LIBERO, "libero_spatial"),
        )
    )
    monkeypatch.setattr(
        pear_policy,
        "call_openai_chat",
        lambda **_kwargs: ("not valid json", "", {"prompt_tokens": 1, "completion_tokens": 1}),
    )
    pear_invalid.reset(EpisodeContext(episode_id="ep-1", task_id="task-0"))
    cmd = pear_invalid.act(_pear_obs())
    assert isinstance(cmd, EpisodeControl)
    assert cmd.kind == "finish"
    assert pear_invalid._episode_stats["invalid_turns"] == 1
    pear_invalid.end_episode("ep-1")

    # 3. PEAR missing --api-key-file fails loudly and _detect_milestone has non-overlapping bands.
    pear_missing_key = pear_policy.PearPolicy(
        pear_policy.parse_args(
            ["--output-dir", str(tmp_path / "pear-key"), "--api-key-file", str(tmp_path / "missing.key")]
        )
    )
    with pytest.raises(FileNotFoundError):
        pear_missing_key._resolve_api_key()

    def _st(width: float, yaw: float = 0.0) -> dict[str, dict[str, float]]:
        return {"arm": {"yaw": yaw}, "gripper": {"width": width}}

    assert pear_policy._detect_milestone(_st(7.5), _st(5.0)) is True  # grasp closure
    assert pear_policy._detect_milestone(_st(5.0), _st(5.2)) is False  # holding object (no false trigger)
    assert pear_policy._detect_milestone(_st(5.2), _st(4.8)) is False  # still holding
    assert pear_policy._detect_milestone(_st(5.0), _st(7.5)) is True  # release
    assert pear_policy._detect_milestone(_st(5.0), _st(0.2)) is True  # slip / empty close
    assert pear_policy._detect_milestone(_st(5.0, 0.0), _st(5.0, 0.6)) is True  # yaw turn

    # 4. PEAR episode thread writes only to its own local episode_stats, not self._episode_stats.
    pear_iso = pear_policy.PearPolicy(
        pear_policy.parse_args(["--output-dir", str(tmp_path / "pear-iso"), "--poll-s", "0.5"])
    )
    pear_iso.reset(EpisodeContext(episode_id="ep-a", task_id="task-0"))
    stale_bridge = pear_iso._bridge
    assert stale_bridge is not None
    stale_bridge.offer_obs(_pear_obs())
    stale_stats = pear_iso._episode_stats
    pear_iso.reset(EpisodeContext(episode_id="ep-b", task_id="task-0"))
    fresh_stats = pear_iso._episode_stats
    monkeypatch.setattr(
        pear_policy,
        "call_openai_chat",
        lambda **_kwargs: ("bad json", "", {"prompt_tokens": 1, "completion_tokens": 1}),
    )
    pear_iso._run_episode(stale_bridge, "ep-a", 1, stale_stats)
    assert stale_stats["end_reason"] == "env_ended"
    assert fresh_stats["end_reason"] == "running"
    assert fresh_stats["invalid_turns"] == 0
    pear_iso.end_episode("ep-b")

    # 5. FastRUAPolicy thread exceptions, --api-key-file, and _KitRobotHost._find/_measure on-demand.
    fake_fast_rua = tmp_path / "Fast-RUA"
    (fake_fast_rua / "harness" / "src").mkdir(parents=True)
    monkeypatch.setattr(fast_rua_policy, "_import_fast_rua", lambda _repo: None)

    class _EpisodeOver(Exception):
        pass

    class _FakeSettings:
        def __init__(self, cfg: dict[str, Any]) -> None:
            self.cfg = cfg

        @classmethod
        def from_config(cls, cfg: dict[str, Any]) -> _FakeSettings:
            return cls(cfg)

        def api_key(self) -> str:
            key_file = self.cfg.get("api_key_file")
            if key_file:
                return Path(key_file).read_text(encoding="utf-8").strip()
            return ""

    class _FakeRobotHost:
        def __init__(self, bridge: Any, snap: Any, **_kwargs: Any) -> None:
            self.bridge = bridge
            self.snap = snap
            self.find_images: list[dict[str, Any]] = []
            self.measure_images: list[dict[str, Any]] = []

        def cameras_now(self, cams: Any = None) -> dict[str, str]:
            del cams
            return {"head": "cam"}

        def _find(self, *args: Any, **kwargs: Any) -> str:
            del args, kwargs
            self.find_images.append(dict(self.snap.images))
            return "found"

        def _measure(self, *args: Any, **kwargs: Any) -> str:
            del args, kwargs
            self.measure_images.append(dict(self.snap.images))
            return "measured"

        def _to_world(self, cam: Any, xy: Any, *, z: Any = None, pair: Any = None) -> tuple[float, ...]:
            del cam, xy, z, pair
            return (0.0, 0.0, 0.0)

    class _FakeRoboDojoSession:
        def __init__(self, bridge: Any, info: dict[str, Any]) -> None:
            self.bridge = bridge
            self.info = info
            self.host: Any = None

        def _log_state(self, _seq: int, _obs: Any, _act: Any) -> None:
            pass

        def _scene(self, _settings: Any) -> object:
            return object()

    def _fake_parse_obs(obs: dict[str, Any], _seq: int, previous: Any = None) -> Any:
        del previous
        return type(
            "_Snap",
            (),
            {"images": dict(obs.get("images", {})), "head_depth": None},
        )()

    fake_modules: dict[str, ModuleType] = {}
    for mod_name in (
        "rua_harness",
        "rua_harness.motion",
        "rua_harness.motion.driver",
        "rua_harness.motion.ik",
        "rua_harness.robot",
        "rua_harness.robot.host",
        "rua_harness.runtime",
        "rua_harness.runtime.episode",
        "rua_harness.state",
        "rua_harness.xpl",
        "rua_harness.xpl.session",
    ):
        fake_modules[mod_name] = ModuleType(mod_name)
    fake_modules["rua_harness.motion.driver"].EpisodeOver = _EpisodeOver  # type: ignore[attr-defined]
    fake_modules["rua_harness.motion.ik"].speed_named = lambda name: name  # type: ignore[attr-defined]
    fake_modules["rua_harness.robot.host"].RobotHost = _FakeRobotHost  # type: ignore[attr-defined]
    fake_modules["rua_harness.runtime.episode"].Settings = _FakeSettings  # type: ignore[attr-defined]
    fake_modules["rua_harness.runtime.episode"].Episode = type(  # type: ignore[attr-defined]
        "Episode", (), {"__init__": lambda *_a, **_kw: None, "run": lambda _self: None}
    )
    fake_modules["rua_harness.state"].parse_obs = _fake_parse_obs  # type: ignore[attr-defined]
    fake_modules["rua_harness.xpl.session"].RoboDojoSession = _FakeRoboDojoSession  # type: ignore[attr-defined]
    for mod_name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)

    # 5a. _KitRobotHost triggers observe() for _find/_measure, NOT for cameras_now().
    class _FakeBridge:
        def __init__(self) -> None:
            self.obs_has_images = False
            self.observe_calls = 0

        def latest(self) -> tuple[int, dict[str, Any]]:
            return 1, {"images": {}}

        def observe(self) -> tuple[int, dict[str, Any]]:
            self.observe_calls += 1
            self.obs_has_images = True
            return 2, {"images": {"head": "rgb"}}

    fake_bridge = _FakeBridge()
    session = fast_rua_policy._make_session(fake_bridge, {})  # type: ignore[arg-type]
    session.open(type("_S", (), {"motion": "v1"})(), type("_R", (), {"event": lambda *_a: None})(), None)
    assert session.host.cameras_now() == {"head": "cam"}
    assert fake_bridge.observe_calls == 0
    assert session.host._find("block") == "found"
    assert fake_bridge.observe_calls == 1
    assert session.host.find_images[-1] == {"head": "rgb"}
    fake_bridge.obs_has_images = False
    assert session.host._measure("block") == "measured"
    assert fake_bridge.observe_calls == 2
    assert session.host.measure_images[-1] == {"head": "rgb"}

    # 5b. Fast-RUA --api-key-file is respected when --api-key is omitted, and missing file raises.
    key_file = tmp_path / "api.key"
    key_file.write_text("sk-from-file\n", encoding="utf-8")
    fr_file = fast_rua_policy.FastRUAPolicy(
        fast_rua_policy.parse_args(
            ["--fast-rua-dir", str(fake_fast_rua), "--api-key-file", str(key_file)]
        )
    )
    assert fr_file._build_settings().api_key() == "sk-from-file"

    fr_default = fast_rua_policy.FastRUAPolicy(
        fast_rua_policy.parse_args(["--fast-rua-dir", str(fake_fast_rua)])
    )
    assert fr_default._build_settings().api_key() == "local-eval"

    fr_missing = fast_rua_policy.FastRUAPolicy(
        fast_rua_policy.parse_args(
            ["--fast-rua-dir", str(fake_fast_rua), "--api-key-file", str(tmp_path / "nope.key")]
        )
    )
    with pytest.raises(FileNotFoundError):
        fr_missing._build_settings()

    # 5c. FastRUAPolicy thread exceptions propagate instead of hanging in wait loops.
    monkeypatch.setattr(
        fast_rua_policy,
        "_make_session",
        lambda _bridge, _info: (_ for _ in ()).throw(RuntimeError("bad fast-rua settings")),
    )
    fast_rua = fast_rua_policy.FastRUAPolicy(
        fast_rua_policy.parse_args(
            [
                "--fast-rua-dir",
                str(fake_fast_rua),
                "--output-dir",
                str(tmp_path / "fast-rua-err"),
                "--poll-s",
                "0.5",
            ]
        )
    )
    fast_rua.load(
        SessionContext(
            session_id="s-fast-rua-err",
            checkpoint_path=str(tmp_path),
            benchmark=get_benchmark_spec(BenchmarkName.ROBODOJO, "arx_x5"),
        )
    )
    fast_rua.reset(EpisodeContext(episode_id="ep-1", task_id="task-0"))
    fast_rua_obs = Observation(
        episode_id="ep-1",
        step=0,
        features={
            "images.head": np.zeros((4, 4, 3), dtype=np.uint8),
            "images.left_wrist": np.zeros((4, 4, 3), dtype=np.uint8),
            "images.right_wrist": np.zeros((4, 4, 3), dtype=np.uint8),
            "state.joints": np.zeros(14, dtype=np.float32),
            "state.ee_pose": np.zeros(14, dtype=np.float32),
            "language.instruction": "stack blocks",
        },
        metadata={"robodojo_status": {"step": 0, "step_limit": 200}},
    )
    with pytest.raises(RuntimeError, match="bad fast-rua settings"):
        fast_rua.act(fast_rua_obs)
    fast_rua.end_episode("ep-1")


def test_libero_worker_interactive_real_server_preserves_float64_and_primary_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from roboscope_kit.runtime.benchmarks.libero import camera as libero_camera
    from roboscope_kit.runtime.benchmarks.libero import worker as libero_worker

    monkeypatch.setattr(libero_camera, "_verify_robosuite_version", lambda: None)

    seen_dtypes: list[np.dtype[Any]] = []

    class _Obs:
        _active = True
        modality = "image"
        _corrupter = None
        _filter = None
        _delayer = None
        _delay = 0
        _current_delay = 0.0

        def __init__(self) -> None:
            self._sensor = lambda _cache: np.zeros((256, 256, 3), dtype=np.uint8)

    class _FakeLiberoEnv:
        def __init__(self) -> None:
            self.env = type(
                "_Inner",
                (),
                {
                    "done": False,
                    "_observables": {
                        "agentview_image": _Obs(),
                        "robot0_eye_in_hand_image": _Obs(),
                    },
                    "_obs_cache": {},
                    "sim": None,
                    "robots": [],
                },
            )()

        def _make_obs(self) -> dict[str, np.ndarray]:
            return {
                "agentview_image": np.zeros((256, 256, 3), dtype=np.uint8),
                "robot0_eye_in_hand_image": np.zeros((256, 256, 3), dtype=np.uint8),
                "robot0_eef_pos": np.zeros(3, dtype=np.float32),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                "robot0_gripper_qpos": np.array([0.04, -0.04], dtype=np.float32),
                "robot0_joint_pos": np.zeros(7, dtype=np.float32),
            }

        def reset(self) -> None:
            pass

        def set_init_state(self, _state: Any) -> dict[str, np.ndarray]:
            return self._make_obs()

        def step(self, action: np.ndarray):
            seen_dtypes.append(np.asarray(action).dtype)
            return self._make_obs(), 0.0, False, {}

    class _Float64ThenFailPolicy(Policy):
        def __init__(self) -> None:
            self.calls = 0

        def load(self, _context: SessionContext) -> PolicyCapabilities:
            return PolicyCapabilities(
                supported_benchmarks=("libero",),
                required_features=(
                    "images.primary",
                    "images.wrist",
                    "state.proprioception",
                    "language.instruction",
                ),
                supported_action_chunk_sizes=(1,),
                action_representations={"libero": "libero.delta-eef-v1"},
                interactive_benchmarks=("libero",),
                max_workers_per_replica=1,
            )

        def act(self, _observation: Observation) -> ActionChunk | EpisodeControl:
            self.calls += 1
            if self.calls == 1:
                return ActionChunk(np.zeros(7, dtype=np.float64), observe_images=False)
            raise RuntimeError("boom inside interactive act")

        def poll(self, _episode_id: str) -> ActionChunk | EpisodeControl:
            return EpisodeControl("finish")

        def episode_outcome(self, _episode_id: str, _outcome: dict[str, Any]) -> None:
            pass

    with tempfile.TemporaryDirectory(prefix="kit-lib-int-") as tmp:
        sock = Path(tmp) / "policy.sock"
        server = PolicyServer(_Float64ThenFailPolicy(), sock)
        thread = threading.Thread(target=server.serve, daemon=True)
        thread.start()
        try:
            spec = get_benchmark_spec(BenchmarkName.LIBERO, "libero_spatial")
            PolicyClient(sock).wait_until_ready(timeout_s=5.0)
            with PolicyClient(sock) as client:
                client.load(SessionContext(session_id="s-1", checkpoint_path=tmp, benchmark=spec))

            non_interactive_queue = libero_worker.PolicyActionQueue(sock)
            assert non_interactive_queue._client().timeout_s == 30.0
            queue = libero_worker.PolicyActionQueue(sock, interactive=True)
            assert queue._client().timeout_s == libero_worker.INTERACTIVE_RPC_TIMEOUT_S

            runtime = libero_worker.TaskRuntime(
                task_id=0,
                task_description="pick up the bowl",
                initial_states=np.zeros((1, 1), dtype=np.float32),
                env=_FakeLiberoEnv(),
            )
            with pytest.raises(PolicyRemoteError, match="boom inside interactive act"):
                libero_worker.run_episode(
                    runtime,
                    queue,
                    0,
                    max_steps=5,
                    settle_steps=1,
                    save_frames=False,
                    interactive=True,
                )
            # First action after settle_steps must retain float64 dtype, and cleanup clears episode_id.
            assert seen_dtypes[-1] == np.float64
            assert queue.episode_id == ""
        finally:
            server.state = PolicyState.CLOSED
            thread.join(timeout=5.0)
