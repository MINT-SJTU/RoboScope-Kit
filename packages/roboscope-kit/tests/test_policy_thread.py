# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

import socket
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from roboscope_kit import (
    ActionChunk,
    BenchmarkName,
    EpisodeContext,
    Observation,
    Policy,
    PolicyCapabilities,
    PolicyClient,
    PolicyRemoteError,
    PolicyServer,
    PolicyState,
    SessionContext,
    get_benchmark_spec,
)
from roboscope_kit.protocol import ProtocolError


def _observation(i):
    return Observation(
        episode_id=str(i),
        step=0,
        features={
            "images.primary": np.zeros((256, 256, 3), dtype=np.uint8),
            "images.wrist": np.zeros((256, 256, 3), dtype=np.uint8),
            "state.proprioception": np.zeros(16, dtype=np.float32),
            "language.instruction": "lift the bowl",
        },
    )


def _interrupt_listener(monkeypatch, trigger):
    accept = socket.socket.accept

    def interrupted(listener):
        if trigger.is_set():
            raise OSError("listener interrupted")
        return accept(listener)

    monkeypatch.setattr(socket.socket, "accept", interrupted)
    monkeypatch.setattr("roboscope_kit.server.SHUTDOWN_TIMEOUT_S", 0.05)


def _gate_first_pair(server, monkeypatch):
    # Start draining only after both client requests are queued.
    queued = threading.Event()
    put = server._batch_queue.put
    drain = server._batch_actions

    def enqueue(item):
        put(item)
        if server._batch_queue.qsize() == 2:
            queued.set()

    def drain_together():
        assert queued.wait(5)
        drain()

    monkeypatch.setattr(server._batch_queue, "put", enqueue)
    monkeypatch.setattr(server, "_batch_actions", drain_together)
    return queued


@pytest.mark.parametrize(
    "coalesce, fail", [(False, None), (True, None), (True, RuntimeError), (True, ProtocolError)]
)
def test_policy_thread_across_connections(coalesce, fail, monkeypatch):
    calls = []

    def record(name):
        calls.append((name, threading.current_thread()))

    class TrackingPolicy(Policy):
        def load(self, context):
            record("load")
            return PolicyCapabilities(
                supported_benchmarks=(BenchmarkName.LIBERO.value,),
                required_features=("language.instruction",),
                supported_action_chunk_sizes=(1,),
                max_batch_size=2 if coalesce else 1,
                coalesce_action_requests=coalesce,
            )

        def reset(self, context):
            record("reset")

        def act(self, observation):
            record("act")
            return ActionChunk(actions=np.full(7, int(observation.episode_id), dtype=np.float32))

        def act_batch(self, observations):
            record("batch")
            if fail:
                assert len(observations) == 2
                raise fail("two requests failed together")
            return super().act_batch(observations)

        def end_episode(self, episode_id):
            record("end")

        def unload(self):
            record("unload")

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "p.sock"
        server = PolicyServer(TrackingPolicy(), path)
        count = 2 if fail else 4
        if fail:
            _gate_first_pair(server, monkeypatch)

        thread = threading.Thread(target=server.serve, daemon=True)
        thread.start()
        client = PolicyClient(path, encoding="msgpack")
        client.wait_until_ready(timeout_s=5)
        with client:
            spec = get_benchmark_spec(BenchmarkName.LIBERO, "libero_goal")
            client.load(
                SessionContext(
                    session_id="s",
                    checkpoint_path="/unused",
                    benchmark=spec,
                    eval_mode="fast" if coalesce else "strict",
                )
            )
            barrier = threading.Barrier(count, timeout=5)

            def request(i):
                observation = _observation(i)
                with PolicyClient(path, encoding="msgpack", timeout_s=5) as worker:
                    barrier.wait()
                    if fail:
                        with pytest.raises(PolicyRemoteError, match="two requests failed together"):
                            worker.act(observation)
                        return
                    np.testing.assert_array_equal(worker.act(observation).actions, np.full(7, i))

            try:
                for i in range(count):
                    client.reset(EpisodeContext(episode_id=str(i), task_id="0"))
                with ThreadPoolExecutor(max_workers=count) as pool:
                    list(pool.map(request, range(count)))
                if fail is ProtocolError:
                    assert server.state is PolicyState.READY
                    assert server._failure is None
                elif fail:
                    assert server.state is PolicyState.FAILED
                else:
                    for i in range(count):
                        client.end_episode(str(i))
            finally:
                client.unload()
        thread.join(5)
        assert not thread.is_alive()
        names = [name for name, _ in calls]
        assert ("batch" in names) == coalesce
        if fail:
            assert names == ["load", "reset", "reset", "batch", "unload"]
        else:
            assert [name for name in names if name != "batch"] == (
                ["load"] + ["reset"] * 4 + ["act"] * 4 + ["end"] * 4 + ["unload"]
            )
        assert all(worker is calls[0][1] for _, worker in calls)
        assert not calls[0][1].is_alive()


def test_shutdown_during_load_defers_cleanup(monkeypatch):
    loading = threading.Event()
    release = threading.Event()
    calls = []

    class SlowPolicy(Policy):
        def act(self, observation):
            raise AssertionError("unexpected inference during shutdown")

        def load(self, context):
            calls.append(threading.current_thread())
            loading.set()
            assert release.wait(5)
            return PolicyCapabilities(
                supported_benchmarks=(BenchmarkName.LIBERO.value,),
                required_features=("language.instruction",),
                supported_action_chunk_sizes=(1,),
            )

        def unload(self):
            calls.append(threading.current_thread())

    _interrupt_listener(monkeypatch, loading)
    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(2) as pool:
        path = Path(directory) / "p.sock"
        server = PolicyServer(SlowPolicy(), path)
        serving = pool.submit(server.serve)
        client = PolicyClient(path, encoding="msgpack", timeout_s=5)
        client.wait_until_ready(timeout_s=5)
        with client:
            spec = get_benchmark_spec(BenchmarkName.LIBERO, "libero_goal")
            context = SessionContext(session_id="s", checkpoint_path="/unused", benchmark=spec)
            pending = pool.submit(client.load, context)
            try:
                assert loading.wait(5)
                with pytest.raises(OSError, match="listener interrupted"):
                    serving.result(timeout=3)
                assert not path.exists()
                assert len(calls) == 1
                with pytest.raises(RuntimeError, match="only be started once"):
                    server.serve()
            finally:
                release.set()
            with pytest.raises(PolicyRemoteError, match="shutting down"):
                pending.result(timeout=5)
        calls[0].join(5)
        assert not calls[0].is_alive()
        assert calls == [calls[0], calls[0]]
        assert server.state is PolicyState.CLOSED


@pytest.mark.parametrize("coalesce", [False, True])
def test_shutdown_finishes_active_requests_and_closes_connections(monkeypatch, coalesce):
    interrupt = threading.Event()
    active = threading.Event()
    release = threading.Event()
    unloading = threading.Event()
    calls = []

    class BlockedPolicy(Policy):
        def load(self, context):
            return PolicyCapabilities(
                supported_benchmarks=(BenchmarkName.LIBERO.value,),
                required_features=("language.instruction",),
                supported_action_chunk_sizes=(1,),
                max_batch_size=2 if coalesce else 1,
                coalesce_action_requests=coalesce,
            )

        def act(self, observation):
            calls.append(observation.episode_id)
            active.set()
            assert release.wait(10)
            return ActionChunk(actions=np.full(7, int(observation.episode_id), dtype=np.float32))

        def act_batch(self, observations):
            assert len(observations) == 2
            return super().act_batch(observations)

        def unload(self):
            calls.append("unload")
            unloading.set()

    _interrupt_listener(monkeypatch, interrupt)
    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(5) as pool:
        path = Path(directory) / "p.sock"
        server = PolicyServer(BlockedPolicy(), path)
        if coalesce:
            queued = _gate_first_pair(server, monkeypatch)
        serving = pool.submit(server.serve)
        client = PolicyClient(path, encoding="msgpack", timeout_s=3)
        client.wait_until_ready(5)

        def request(i):
            with PolicyClient(path, encoding="msgpack", timeout_s=5) as worker:
                return worker.act(_observation(i))

        with client, PolicyClient(path, encoding="msgpack", timeout_s=3) as idle:
            spec = get_benchmark_spec(BenchmarkName.LIBERO, "libero_goal")
            client.load(
                SessionContext(
                    session_id="s",
                    checkpoint_path="/unused",
                    benchmark=spec,
                    eval_mode="fast" if coalesce else "strict",
                )
            )
            idle.health()
            try:
                pending = pool.submit(client.act, _observation(0))
                if coalesce:
                    second = pool.submit(request, 1)
                assert active.wait(3)
                if coalesce:
                    queued.clear()
                    waiting = [pool.submit(request, i) for i in (2, 3)]
                    assert queued.wait(3)
                interrupt.set()
                with pytest.raises(OSError, match="listener interrupted"):
                    serving.result(timeout=3)
                if coalesce:
                    for future in waiting:
                        with pytest.raises(PolicyRemoteError, match="shutting down"):
                            future.result(timeout=2)
                assert idle._connection.recv(1) == b""
                release.set()
                np.testing.assert_array_equal(pending.result(timeout=3).actions, np.zeros(7))
                if coalesce:
                    np.testing.assert_array_equal(second.result(timeout=3).actions, np.ones(7))
                assert unloading.wait(3)
                assert client._connection.recv(1) == b""
            finally:
                release.set()
        if coalesce:
            server._batch_thread.join(3)
            assert not server._batch_thread.is_alive()
        assert calls[-1] == "unload"
        assert sorted(calls[:-1]) == (["0", "1"] if coalesce else ["0"])


@pytest.mark.parametrize("client_unload", [False, True])
def test_shutdown_waits_for_unload(monkeypatch, client_unload):
    interrupt = threading.Event()
    unloading = threading.Event()
    finish = threading.Event()
    calls = []

    class SlowCleanup(Policy):
        def load(self, context):
            return PolicyCapabilities(
                supported_benchmarks=(BenchmarkName.LIBERO.value,),
                required_features=("language.instruction",),
                supported_action_chunk_sizes=(1,),
            )

        def act(self, observation):
            raise AssertionError("unexpected inference during shutdown")

        def unload(self):
            calls.append("started")
            unloading.set()
            assert finish.wait(5)
            calls.append("finished")

    _interrupt_listener(monkeypatch, interrupt)
    with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(2) as pool:
        path = Path(directory) / "p.sock"
        server = PolicyServer(SlowCleanup(), path)
        serving = pool.submit(server.serve)
        client = PolicyClient(path, timeout_s=5)
        client.wait_until_ready(5)
        with client:
            spec = get_benchmark_spec(BenchmarkName.LIBERO, "libero_goal")
            client.load(SessionContext(session_id="s", checkpoint_path="/unused", benchmark=spec))
            try:
                if client_unload:
                    pending = pool.submit(client.unload)
                    assert unloading.wait(3)
                interrupt.set()
                assert unloading.wait(3)
                # Outlast the accept poll and the shortened active-request timeout.
                with pytest.raises(TimeoutError):
                    serving.result(timeout=0.5)
            finally:
                finish.set()
            with pytest.raises(OSError, match="listener interrupted"):
                serving.result(timeout=3)
            if client_unload:
                pending.result(timeout=3)
            assert calls == ["started", "finished"]
            assert server.state is PolicyState.CLOSED
            assert not path.exists()
