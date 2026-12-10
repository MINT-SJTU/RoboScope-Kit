# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Exercise the standalone RoboTwin client against the real wire protocol."""

from __future__ import annotations

import importlib.util
import json
import socket
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import msgpack
import numpy as np
import pytest

from roboscope_kit import (
    ActionChunk,
    Policy,
    PolicyCapabilities,
    PolicyServer,
    SessionContext,
    get_benchmark_spec,
)
from roboscope_kit.protocol import receive_frame, send_message
from roboscope_kit.server import PolicyState


@pytest.fixture
def launcher(monkeypatch):
    # The transport does not use YAML; do not require simulator dependencies in SDK tests.
    monkeypatch.setitem(sys.modules, "yaml", object())
    from benchmarks.robotwin import roboscope_robotwin_launcher

    monkeypatch.delenv("ROBOSCOPE_POLICY_ENCODING", raising=False)
    return roboscope_robotwin_launcher


@contextmanager
def _peer(tmp_path, handler):
    path = tmp_path / "policy.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        listener.listen(1)

        def serve():
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(5)
                handler(connection)

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(serve)
            try:
                yield str(path)
            finally:
                future.result(timeout=5)


def _response(request, result):
    return {"version": 1, "request_id": request["request_id"], "ok": True, "result": result}


def _arrays():
    grid = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    return {
        "camera": np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
        "state": grid,
        "strided": grid[:, ::2, ::3],
        "fortran": np.asfortranarray(grid),
        "scalar": np.array(-3, dtype=np.int16),
        "endian": np.array(1.25, dtype=">f4"),
        "empty": np.empty((0, 3), dtype=np.float64),
        "bool": np.array([True, False]),
    }


def _assert_arrays(actual, expected):
    for key, source in expected.items():
        array = actual[key]
        assert array.dtype == source.dtype
        assert array.shape == source.shape
        assert array.tobytes() == source.tobytes()
        assert array.flags.writeable


@pytest.mark.parametrize("encoding", ["json", "msgpack"])
def test_real_policy_server_load_reset_act_and_end(launcher, tmp_path, monkeypatch, encoding):
    import roboscope_kit.server as server_module

    if encoding == "json":
        monkeypatch.setenv("ROBOSCOPE_POLICY_ENCODING", "json")
    frames = []
    original_receive = server_module.receive_frame

    def receive(connection):
        frame = original_receive(connection)
        if frame is not None:
            frames.append((frame[0]["operation"], frame[1]))
        return frame

    monkeypatch.setattr(server_module, "receive_frame", receive)
    actions = np.arange(42, dtype=np.float32).reshape(3, 14)

    class RecordingPolicy(Policy):
        def load(self, context):
            return PolicyCapabilities(
                supported_benchmarks=("robotwin",),
                required_features=(),
                supported_action_chunk_sizes=(3,),
            )

        def reset(self, context):
            self.episode_id = context.episode_id

        def act(self, observation):
            assert observation.episode_id == self.episode_id
            _assert_arrays(observation.features, numeric)
            return ActionChunk(actions)

        def end_episode(self, episode_id):
            assert episode_id == self.episode_id
            self.episode_id = None

    spec = get_benchmark_spec("robotwin", "demo_clean")
    features = {
        feature.name: (
            np.arange(np.prod(shape), dtype=feature.dtype).reshape(shape)
            if feature.dtype != "string"
            else "adjust the bottle"
        )
        for feature in spec.features
        for shape in [feature.shape or ((224, 224, 3) if feature.name.startswith("images.") else (14,))]
    }
    numeric = {key: value for key, value in features.items() if isinstance(value, np.ndarray)}
    policy = RecordingPolicy()
    server = PolicyServer(policy, tmp_path / "unused.sock")
    with _peer(tmp_path, server._serve_connection) as path:
        client = launcher.PolicySocketClient(path)
        try:
            context = SessionContext(session_id="s", checkpoint_path="/checkpoint", benchmark=spec)
            client.request("load", {"context": context.to_dict()})
            client.request("reset", {"context": {"episode_id": "e", "task_id": "adjust_bottle"}})
            result = client.request(
                "act",
                {
                    "observation": {
                        "episode_id": "e",
                        "step": 0,
                        "features": features,
                    }
                },
            )
            np.testing.assert_array_equal(result["action_chunk"]["actions"], actions)
            assert result["action_chunk"]["actions"].dtype == actions.dtype
            client.request("end_episode", {"episode_id": "e"})
            assert policy.episode_id is None
            client.request("unload", {})
        finally:
            client.close()
            server.state = PolicyState.CLOSED
    expected = [(operation, encoding) for operation in ["load", "reset", "act", "end_episode", "unload"]]
    if encoding == "msgpack":
        expected.insert(0, ("health", "json"))
    assert frames == expected


@pytest.mark.parametrize("mode", ["msgpack", "old-server", "json-only", "bad-offer", "json", "no-msgpack"])
def test_negotiation_and_lossless_round_trip(launcher, tmp_path, monkeypatch, mode):
    if mode == "json":
        monkeypatch.setenv("ROBOSCOPE_POLICY_ENCODING", "json")
    if mode == "no-msgpack":
        monkeypatch.setattr(launcher, "msgpack", None)
    frames = []

    def serve(connection):
        while (frame := receive_frame(connection)) is not None:
            request, encoding = frame
            frames.append((request["operation"], encoding))
            if request["operation"] == "health":
                result = {"state": "ready"}
                if mode != "old-server":
                    result["encodings"] = ["json", "msgpack"]
                if mode == "json-only":
                    result["encodings"] = ["json"]
                if mode == "bad-offer":
                    result["encodings"] = "msgpack"
                assert request["payload"] == {"encodings": ["msgpack"]}
            else:
                result = request["payload"]
            send_message(connection, _response(request, result), encoding)

    arrays = _arrays()
    with _peer(tmp_path, serve) as path:
        client = launcher.PolicySocketClient(path)
        try:
            for _ in range(2):
                result = client.request(
                    "echo",
                    {
                        "arrays": arrays,
                        "bytes": b"\x00\xff",
                        "scalar": np.float32(1.5),
                        "nested": [{"unicode": "机器人", "tuple": (1, True)}],
                    },
                )
                _assert_arrays(result["arrays"], arrays)
                assert result["bytes"] == b"\x00\xff"
                assert result["scalar"] == 1.5
                assert result["nested"] == [{"unicode": "机器人", "tuple": [1, True]}]
        finally:
            client.close()
    encoding = "msgpack" if mode == "msgpack" else "json"
    expected = [("echo", encoding)] * 2
    if mode in {"msgpack", "old-server", "json-only", "bad-offer"}:
        expected.insert(0, ("health", "json"))
    assert frames == expected


def test_msgpack_arrays_use_bin_bytes(launcher):
    packed = msgpack.packb({"arrays": _arrays()}, default=launcher._msgpack_default, use_bin_type=True)
    raw = msgpack.unpackb(packed, raw=False)
    for name, source in _arrays().items():
        assert raw["arrays"][name]["data"] == source.tobytes()
        assert isinstance(raw["arrays"][name]["data"], bytes)
    with pytest.raises(TypeError, match="object arrays"):
        msgpack.packb({"bad": np.array([object()])}, default=launcher._msgpack_default)


@pytest.mark.parametrize("bad", ["oversize", "version", "request_id", "error", "root"])
def test_bad_responses_fail(launcher, tmp_path, monkeypatch, bad):
    monkeypatch.setenv("ROBOSCOPE_POLICY_ENCODING", "json")

    def serve(connection):
        request, _ = receive_frame(connection)
        response = _response(request, {})
        if bad == "oversize":
            connection.sendall(struct.pack(">I", launcher.MAX_MESSAGE_BYTES + 1))
            return
        if bad == "version":
            response["version"] = 2
        if bad == "request_id":
            response["request_id"] = "other"
        if bad == "error":
            response.update(ok=False, error="inference failed")
        body = json.dumps([] if bad == "root" else response).encode()
        connection.sendall(struct.pack(">I", len(body)) + body)

    with _peer(tmp_path, serve) as path:
        client = launcher.PolicySocketClient(path)
        try:
            with pytest.raises((ValueError, RuntimeError)):
                client.request("act", {})
        finally:
            client.close()


def test_invalid_encoding_fails_before_connect(launcher, monkeypatch):
    monkeypatch.setenv("ROBOSCOPE_POLICY_ENCODING", "invalid")
    with pytest.raises(ValueError, match="must be json or msgpack"):
        launcher.PolicySocketClient("/does/not/exist")


@pytest.mark.parametrize("encoding", ["json", "msgpack"])
@pytest.mark.parametrize(
    ("dtype", "shape", "data"),
    [("|u1", [4], b"ab"), ("|u1", [-1], b""), ("|O", [1], b"")],
)
def test_invalid_arrays_fail_before_numpy_reads_them(
    launcher,
    tmp_path,
    monkeypatch,
    encoding,
    dtype,
    shape,
    data,
):
    import base64

    monkeypatch.setenv("ROBOSCOPE_POLICY_ENCODING", "json")

    def serve(connection):
        request, _ = receive_frame(connection)
        result = {
            "__roboscope_type__": "ndarray",
            "dtype": dtype,
            "shape": shape,
            "data": data if encoding == "msgpack" else base64.b64encode(data).decode("ascii"),
        }
        response = _response(request, result)
        if encoding == "msgpack":
            body = msgpack.packb(response, use_bin_type=True)
            prefix = b"RSKM"
        else:
            body = json.dumps(response).encode()
            prefix = b""
        connection.sendall(prefix + struct.pack(">I", len(body)) + body)

    with _peer(tmp_path, serve) as path:
        client = launcher.PolicySocketClient(path)
        try:
            with pytest.raises(ValueError, match="ndarray"):
                client.request("act", {})
        finally:
            client.close()


@pytest.mark.parametrize("encoding", ["json", "msgpack"])
def test_oversize_requests_are_not_sent(launcher, tmp_path, monkeypatch, encoding):
    monkeypatch.setenv("ROBOSCOPE_POLICY_ENCODING", "json")
    monkeypatch.setattr(launcher, "MAX_MESSAGE_BYTES", 128)

    def serve(connection):
        assert receive_frame(connection) is None

    with _peer(tmp_path, serve) as path:
        client = launcher.PolicySocketClient(path)
        try:
            with pytest.raises(ValueError, match="maximum"):
                client._exchange("act", {"array": np.zeros(1024, dtype=np.uint8)}, encoding)
        finally:
            client.close()


def test_launcher_imports_without_msgpack(launcher, monkeypatch):
    monkeypatch.setitem(sys.modules, "msgpack", None)
    spec = importlib.util.spec_from_file_location("standalone_without_msgpack", launcher.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.msgpack is None
