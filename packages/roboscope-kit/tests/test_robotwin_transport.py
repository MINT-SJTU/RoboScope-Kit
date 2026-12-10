# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Exercise RoboTwin's launcher client against Kit's shared protocol.py."""

from __future__ import annotations

import ast
import importlib.util
import json
import socket
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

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
from roboscope_kit import protocol as kit_protocol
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
        monkeypatch.setattr(launcher._load_protocol(), "msgpack", None)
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
    protocol = launcher._load_protocol()
    packed = msgpack.packb(
        {"arrays": _arrays()}, default=protocol._msgpack_default, use_bin_type=True,
    )
    raw = msgpack.unpackb(packed, raw=False)
    for name, source in _arrays().items():
        assert raw["arrays"][name]["data"] == source.tobytes()
        assert isinstance(raw["arrays"][name]["data"], bytes)
    with pytest.raises(TypeError, match="object arrays"):
        msgpack.packb({"bad": np.array([object()])}, default=protocol._msgpack_default)


@pytest.mark.parametrize("bad", ["oversize", "version", "request_id", "error", "root"])
def test_bad_responses_fail(launcher, tmp_path, monkeypatch, bad):
    monkeypatch.setenv("ROBOSCOPE_POLICY_ENCODING", "json")
    protocol = launcher._load_protocol()

    def serve(connection):
        request, _ = receive_frame(connection)
        response = _response(request, {})
        if bad == "oversize":
            connection.sendall(struct.pack(">I", protocol.MAX_MESSAGE_BYTES + 1))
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
            with pytest.raises(launcher._load_protocol().ProtocolError):
                client.request("act", {})
        finally:
            client.close()


@pytest.mark.parametrize("encoding", ["json", "msgpack"])
def test_oversize_requests_are_not_sent(launcher, tmp_path, monkeypatch, encoding):
    monkeypatch.setenv("ROBOSCOPE_POLICY_ENCODING", "json")
    protocol = launcher._load_protocol()
    monkeypatch.setattr(protocol, "MAX_MESSAGE_BYTES", 128)

    def serve(connection):
        assert receive_frame(connection) is None

    with _peer(tmp_path, serve) as path:
        client = launcher.PolicySocketClient(path)
        try:
            with pytest.raises(protocol.ProtocolError, match="maximum"):
                client._exchange("act", {"array": np.zeros(1024, dtype=np.uint8)}, encoding)
        finally:
            client.close()


def test_launcher_loads_shared_protocol_without_msgpack(launcher, monkeypatch):
    monkeypatch.setitem(sys.modules, "msgpack", None)
    monkeypatch.setenv("ROBOSCOPE_PROTOCOL_MODULE", kit_protocol.__file__)
    spec = importlib.util.spec_from_file_location("standalone_without_msgpack", launcher.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    protocol = module._load_protocol()
    assert Path(protocol.__file__).resolve() == Path(kit_protocol.__file__).resolve()
    assert protocol.msgpack is None


def test_launcher_imports_lazily_without_protocol_env_for_roboinf_and_shallow_paths(
    launcher, tmp_path: Path, monkeypatch,
):
    """Importing launcher helpers (e.g. RoboInF robotwin_runtime.py) must not need protocol.py."""

    import shutil

    monkeypatch.delenv("ROBOSCOPE_PROTOCOL_MODULE", raising=False)
    copied = tmp_path / "robotwin_runtime.py"
    shutil.copyfile(launcher.__file__, copied)
    spec = importlib.util.spec_from_file_location("roboinf_robotwin_runtime_copy", copied)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._PROTOCOL is None
    assert callable(module.reconstruct_canonical_quaternion)

    # Even from a shallow path (len(parents) <= 2), missing ROBOSCOPE_PROTOCOL_MODULE gives a
    # clear RuntimeError on PolicySocketClient use instead of IndexError.
    monkeypatch.setattr(module, "__file__", "/launcher.py")
    with pytest.raises(RuntimeError, match="ROBOSCOPE_PROTOCOL_MODULE"):
        module.PolicySocketClient("/unused.sock")


def test_protocol_module_stays_python38_standalone() -> None:
    """Guard Kit's protocol.py so RoboTwin's Python 3.8 launcher can always load it directly."""

    source = Path(kit_protocol.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=kit_protocol.__file__, feature_version=(3, 8))

    # Required so PEP 585 / 604 annotations stay lazy strings under CPython 3.8.
    has_future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )
    assert has_future_annotations, "protocol.py must keep `from __future__ import annotations`"

    # No intra-package imports: launcher loads protocol.py without importing roboscope_kit.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("roboscope_kit")
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert not (node.module or "").startswith("roboscope_kit")

    # Collect annotation AST nodes (lazy under `from __future__ import annotations`).
    ann_nodes: set[int] = set()

    def mark(n: ast.AST) -> None:
        for child in ast.walk(n):
            ann_nodes.add(id(child))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns:
                mark(node.returns)
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if arg.annotation:
                    mark(arg.annotation)
            if node.args.vararg and node.args.vararg.annotation:
                mark(node.args.vararg.annotation)
            if node.args.kwarg and node.args.kwarg.annotation:
                mark(node.args.kwarg.annotation)
        elif isinstance(node, ast.AnnAssign) and node.annotation:
            mark(node.annotation)

    builtin_generics = {"list", "dict", "tuple", "set", "frozenset", "type"}
    for node in ast.walk(tree):
        if id(node) in ann_nodes:
            continue
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            assert node.value.id not in builtin_generics, f"Py3.9+ runtime generic at line {node.lineno}"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            raise AssertionError(f"Py3.10+ runtime | operator at line {node.lineno}")
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"removeprefix", "removesuffix"}


def test_robotwin_worker_passes_protocol_module_path(tmp_path: Path, monkeypatch) -> None:
    import argparse

    from roboscope_kit.runtime.benchmark import WorkItem
    from roboscope_kit.runtime.benchmarks.robotwin import worker

    captured_envs: list[dict[str, str]] = []

    class FakePopen:
        def __init__(self, command, cwd, env, **kwargs):
            captured_envs.append(dict(env))
            self.stdin = None
            self.stdout = iter(())
            self.returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(worker.subprocess, "Popen", FakePopen)
    deploy = tmp_path / "deploy_policy.yml"
    deploy.write_text("policy_name: test\n", encoding="utf-8")
    args = argparse.Namespace(
        worker_id=0,
        gpu_id="0",
        policy_socket=tmp_path / "policy.sock",
        robotwin_dir=tmp_path,
        robotwin_python=Path(sys.executable),
        checkpoint_path=tmp_path / "ckpt",
        deploy_policy=deploy,
        launcher=tmp_path / "launcher.py",
        queue_dir=tmp_path / "queue",
        worker_state_dir=tmp_path / "state",
        output_dir=tmp_path / "out",
        disable_video=True,
        seed_cache_dir=None,
        eval_session=True,
        render_service=None,
        head_camera=None,
        left_camera=None,
        right_camera=None,
    )
    session = worker._EvalSession(args)
    session._spawn()
    assert captured_envs[-1]["ROBOSCOPE_PROTOCOL_MODULE"] == kit_protocol.__file__

    item = WorkItem(
        item_id="i1",
        group_id="g1",
        ordinal=0,
        payload={
            "task": "t",
            "suite": "demo_clean",
            "seed": 0,
            "episode_start": 0,
            "episodes": 1,
            "total_episodes": 1,
        },
        expected_results=1,
    )
    with pytest.raises(RuntimeError):
        worker._run_task_single_process(args, item)
    assert captured_envs[-1]["ROBOSCOPE_PROTOCOL_MODULE"] == kit_protocol.__file__
