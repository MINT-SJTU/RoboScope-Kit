"""Choose MuJoCo's and PyBullet's EGL device from EGL_CUDA_DEVICE_NV inside the Worker, not a GPU index."""

from __future__ import annotations

import ctypes
import hashlib
import json
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

from roboscope_kit.policy import PolicyExecutionContract
from roboscope_kit.runtime.benchmark.adapters import WorkerContext
from roboscope_kit.runtime.benchmarks import mujoco_egl
from roboscope_kit.runtime.benchmarks.calvin import adapter as calvin
from roboscope_kit.runtime.benchmarks.calvin import worker as calvin_worker
from roboscope_kit.runtime.benchmarks.mujoco_egl import (
    EGL_CUDA_DEVICE_NV,
    EglDeviceQuery,
    egl_device_for_cuda_device_zero,
    select_mujoco_egl_device,
)

_QUERY_DEVICES = ctypes.CFUNCTYPE(
    ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)
)
_QUERY_ATTRIBUTE = ctypes.CFUNCTYPE(
    ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)
)
_GET_PROC_ADDRESS = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_char_p)


class _FakeEgl:
    """A libEGL whose entry points are C callbacks over a fixed device list.

    ``cuda_devices[i]`` is what EGL device ``i`` reports for EGL_CUDA_DEVICE_NV; ``None`` makes the
    attribute query fail for that device, as NVIDIA's EGL does for GPUs outside CUDA_VISIBLE_DEVICES
    and as every non-NVIDIA device does.
    """

    def __init__(self, cuda_devices, *, attribute_query=True, enumeration=True, list_ok=True):
        self.cuda_devices = list(cuda_devices)
        self.list_ok = list_ok
        self._entry_points = {}
        if enumeration:
            self._entry_points[b"eglQueryDevicesEXT"] = _QUERY_DEVICES(self._query_devices)
        if attribute_query:
            self._entry_points[b"eglQueryDeviceAttribEXT"] = _QUERY_ATTRIBUTE(self._query_attribute)
        self.eglGetProcAddress = _GET_PROC_ADDRESS(self._get_proc_address)

    def _get_proc_address(self, name):
        entry_point = self._entry_points.get(name)
        return ctypes.cast(entry_point, ctypes.c_void_p).value if entry_point else None

    def _query_devices(self, capacity, devices, count):
        if not devices:
            count[0] = len(self.cuda_devices)
            return 1
        if not self.list_ok:
            return 0
        for index in range(min(capacity, len(self.cuda_devices))):
            devices[index] = index + 1  # opaque, non-null handles
        count[0] = min(capacity, len(self.cuda_devices))
        return 1

    def _query_attribute(self, device, attribute, value):
        cuda_device = self.cuda_devices[device - 1]
        if attribute != EGL_CUDA_DEVICE_NV or cuda_device is None:
            return 0
        value[0] = cuda_device
        return 1


def _install(monkeypatch, fake=None, *, missing=()):
    def load(name):
        if fake is None or name in missing:
            raise OSError(f"{name}: cannot open shared object file")
        return fake

    monkeypatch.setattr(mujoco_egl.ctypes, "CDLL", load)


# Each case is what eglQueryDevicesEXT and EGL_CUDA_DEVICE_NV report inside a Worker; the
# unfiltered rows are the probe on a host with 2 RTX 3080s, NVIDIA driver 560.35.03, whose EGL
# also lists 3 Mesa devices and numbers EGL_CUDA_DEVICE_NV within CUDA_VISIBLE_DEVICES.
@pytest.mark.parametrize(
    ("cuda_devices", "expected"),
    [
        pytest.param([0], 0, id="container-egl-filtered-to-one-gpu"),
        pytest.param([0, None, None, None, None], 0, id="host-cuda-visible-0"),
        pytest.param([None, 0, None, None, None], 1, id="host-cuda-visible-1"),
        pytest.param([1, 0, None, None, None], 1, id="host-cuda-visible-1-0"),
        pytest.param([None, None, None, 0], 3, id="egl-order-differs-from-cuda-order"),
        pytest.param([None], 0, id="single-device-without-cuda-attribute"),
    ],
)
def test_selects_the_egl_device_of_cuda_device_zero(monkeypatch, cuda_devices, expected) -> None:
    _install(monkeypatch, _FakeEgl(cuda_devices))
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "4")  # a stale physical index from the parent
    assert EglDeviceQuery().cuda_devices() == cuda_devices
    select_mujoco_egl_device()
    assert mujoco_egl.os.environ["MUJOCO_EGL_DEVICE_ID"] == str(expected)


def test_single_device_without_attribute_query_uses_device_zero(monkeypatch) -> None:
    _install(monkeypatch, _FakeEgl([5], attribute_query=False))
    monkeypatch.setenv("MUJOCO_GL", "egl")
    select_mujoco_egl_device()
    assert mujoco_egl.os.environ["MUJOCO_EGL_DEVICE_ID"] == "0"


@pytest.mark.parametrize(
    "fake",
    [
        pytest.param(_FakeEgl([None, None, None]), id="no-device-reports-cuda-0"),
        pytest.param(_FakeEgl([0, 1], attribute_query=False), id="several-devices-without-attribute-query"),
        pytest.param(_FakeEgl([]), id="no-devices"),
    ],
)
def test_ambiguous_devices_fail_with_an_actionable_error(monkeypatch, fake) -> None:
    _install(monkeypatch, fake)
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    with pytest.raises(RuntimeError, match=r"cannot choose an EGL device.*CUDA_VISIBLE_DEVICES='3'"):
        select_mujoco_egl_device()
    assert "MUJOCO_EGL_DEVICE_ID" not in mujoco_egl.os.environ


def test_falls_back_to_the_unversioned_library_name(monkeypatch) -> None:
    _install(monkeypatch, _FakeEgl([None, 0]), missing=("libEGL.so.1",))
    monkeypatch.setenv("MUJOCO_GL", "egl")
    select_mujoco_egl_device()
    assert mujoco_egl.os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"


@pytest.mark.parametrize(
    ("fake", "message"),
    [
        pytest.param(None, "cannot load libEGL", id="missing-libegl"),
        pytest.param(_FakeEgl([0], enumeration=False), "eglQueryDevicesEXT", id="no-device-enumeration"),
        pytest.param(_FakeEgl([0], list_ok=False), "failed to list EGL devices", id="query-failure"),
    ],
)
def test_unusable_egl_fails_before_mujoco_is_imported(monkeypatch, fake, message) -> None:
    _install(monkeypatch, fake)
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    with pytest.raises(RuntimeError, match=message):
        select_mujoco_egl_device()


@pytest.mark.parametrize("backend", ["osmesa", "glfw", None])
def test_other_render_backends_never_touch_egl(monkeypatch, backend) -> None:
    _install(monkeypatch, None)
    if backend is None:
        monkeypatch.delenv("MUJOCO_GL", raising=False)
    else:
        monkeypatch.setenv("MUJOCO_GL", backend)
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    select_mujoco_egl_device()
    assert "MUJOCO_EGL_DEVICE_ID" not in mujoco_egl.os.environ


def test_egl_device_choice_is_a_pure_function_of_the_reports() -> None:
    assert egl_device_for_cuda_device_zero([None, 0, 0]) == 1
    with pytest.raises(RuntimeError):
        egl_device_for_cuda_device_zero([1, None])


def _context(gpu_device: str, benchmark: str, action_representation: str, tmp_path: Path) -> WorkerContext:
    return WorkerContext(
        worker_id=0, gpu_slot=0, replica_id=0, gpu_device=gpu_device, replica_port=0,
        replica_socket=Path("/tmp/replica.sock"), queue_dir=tmp_path / "queue",
        state_dir=tmp_path / "state", output_dir=tmp_path,
        execution_contract=PolicyExecutionContract(
            benchmark=benchmark, action_representation=action_representation,
        ),
    )


def test_metaworld_robocasa_and_robocasa365_workers_choose_their_own_egl_device(tmp_path: Path) -> None:
    from roboscope_kit.runtime.benchmarks.metaworld.adapter import (
        MetaworldBenchmarkAdapter,
        MetaworldRuntimeConfig,
    )
    from roboscope_kit.runtime.benchmarks.metaworld.config import default_evaluation_config
    from roboscope_kit.runtime.benchmarks.robocasa.adapter import (
        ROBOCASA_TABLETOP_SUITE,
        RoboCasaBenchmarkAdapter,
        RoboCasaRuntimeConfig,
    )
    from roboscope_kit.runtime.benchmarks.robocasa365.adapter import (
        RoboCasa365BenchmarkAdapter,
        RoboCasa365RuntimeConfig,
    )
    from roboscope_kit.runtime.benchmarks.robocasa365.protocol import NATIVE_ENVS, SUITES

    runtime = Path("/runtime")
    specs = {
        "metaworld": MetaworldBenchmarkAdapter(MetaworldRuntimeConfig(
            python=runtime / "python", suite="mt50", tasks=("reach-v3",), episodes_per_task=1,
            evaluation_config=default_evaluation_config(),
            evaluation_config_path=tmp_path / "evaluation-config.json",
        )).worker_process(_context("4", "metaworld", "metaworld.delta-eef-v1", tmp_path)),
        "robocasa": RoboCasaBenchmarkAdapter(RoboCasaRuntimeConfig(
            python=runtime / "python", benchmark_root=runtime, suite=ROBOCASA_TABLETOP_SUITE,
            tasks=(("task", "env"),), episodes_per_task=1,
        )).worker_process(_context("4", "robocasa", "robocasa.gr1-joint-v1", tmp_path)),
        "robocasa365": RoboCasa365BenchmarkAdapter(RoboCasa365RuntimeConfig(
            python=runtime / "python", benchmark_root=runtime, suite="target50",
            tasks=SUITES["target50"][:1], episodes_per_task=NATIVE_ENVS,
        )).worker_process(_context("4", "robocasa365", "robocasa365.panda-omron-hybrid-v1", tmp_path)),
    }
    for benchmark, spec in specs.items():
        assert spec.env["CUDA_VISIBLE_DEVICES"] == "4", benchmark
        assert spec.env["MUJOCO_GL"] == "egl", benchmark
        assert "MUJOCO_EGL_DEVICE_ID" not in spec.env, benchmark


_ROBOSUITE_BINDINGS = '''import os

SEEN = os.environ.get("MUJOCO_EGL_DEVICE_ID")
CUDA_VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if CUDA_VISIBLE_DEVICES != "" and SEEN is not None:
    assert SEEN.isdigit() and SEEN in CUDA_VISIBLE_DEVICES, "robosuite 1.4/1.5 import-time check"
'''


def test_robosuite_import_check_never_sees_the_egl_index(monkeypatch, tmp_path: Path) -> None:
    """robosuite treats MUJOCO_EGL_DEVICE_ID as a physical index at import; the EGL index comes after."""
    import sys

    package = tmp_path / "robosuite" / "utils"
    package.mkdir(parents=True)
    (tmp_path / "robosuite" / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "binding_utils.py").write_text(_ROBOSUITE_BINDINGS)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [name for name in sys.modules if name.split(".")[0] == "robosuite"]:
        monkeypatch.delitem(sys.modules, name)
    _install(monkeypatch, _FakeEgl([0]))  # a container whose EGL lists only the Worker's GPU
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "4")
    try:
        select_mujoco_egl_device()
        assert sys.modules["robosuite.utils.binding_utils"].SEEN is None
        assert mujoco_egl.os.environ["MUJOCO_EGL_DEVICE_ID"] == "0"
    finally:
        for name in [name for name in sys.modules if name.split(".")[0] == "robosuite"]:
            del sys.modules[name]



# The unfiltered rows are what libEGL reports on a host with 2 RTX 3080s, NVIDIA driver 560.35.03,
# whose EGL also lists 3 Mesa devices; there PyBullet 3.2.7 indexes EGL_VISIBLE_DEVICES into all 5.
@pytest.mark.parametrize(
    ("cuda_devices", "expected"),
    [
        pytest.param([0], 0, id="container-egl-filtered-to-one-gpu"),
        pytest.param([0, None, None, None, None], 0, id="host-cuda-visible-0"),
        pytest.param([None, 0, None, None, None], 1, id="host-cuda-visible-1"),
        pytest.param([1, 0, None, None, None], 1, id="host-cuda-visible-1-0"),
        pytest.param([None, None, None, 0], 3, id="egl-order-differs-from-cuda-order"),
    ],
)
def test_selects_the_egl_visible_device_of_cuda_device_zero(monkeypatch, cuda_devices, expected) -> None:
    _install(monkeypatch, _FakeEgl(cuda_devices))
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    monkeypatch.setenv("EGL_VISIBLE_DEVICES", "0")  # what the adapter used to hardcode
    mujoco_egl.select_egl_visible_device()
    assert mujoco_egl.os.environ["EGL_VISIBLE_DEVICES"] == str(expected)


@pytest.mark.parametrize("backend", ["osmesa", "glx", None])
def test_other_pyopengl_platforms_never_touch_egl(monkeypatch, backend) -> None:
    _install(monkeypatch, None)
    if backend is None:
        monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    else:
        monkeypatch.setenv("PYOPENGL_PLATFORM", backend)
    monkeypatch.delenv("EGL_VISIBLE_DEVICES", raising=False)
    mujoco_egl.select_egl_visible_device()
    assert "EGL_VISIBLE_DEVICES" not in mujoco_egl.os.environ


def test_ambiguous_devices_fail_instead_of_rendering_on_another_gpu(monkeypatch) -> None:
    _install(monkeypatch, _FakeEgl([None, None, None]))
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.delenv("EGL_VISIBLE_DEVICES", raising=False)
    with pytest.raises(RuntimeError, match=r"cannot choose an EGL device.*CUDA_VISIBLE_DEVICES='1'"):
        mujoco_egl.select_egl_visible_device()
    assert "EGL_VISIBLE_DEVICES" not in mujoco_egl.os.environ


def test_calvin_adapter_leaves_the_egl_device_to_the_worker(tmp_path: Path, monkeypatch) -> None:
    sequences = tmp_path / "eval_sequences.json"
    sequences.write_text(json.dumps([[index] for index in range(1000)]))
    monkeypatch.setattr(
        calvin, "OFFICIAL_EVAL_SEQUENCES_SHA256", hashlib.sha256(sequences.read_bytes()).hexdigest()
    )
    root = Path("/runtime")
    adapter = calvin.CalvinBenchmarkAdapter(calvin.CalvinRuntimeConfig(
        python=root / "python", calvin_root=root, dataset_path=root / "dataset", config_path=root / "conf",
        eval_sequences_path=sequences, suite="task_D_D", num_sequences=1,
    ))
    spec = adapter.worker_process(_context("1", "calvin", "calvin.relative-v1", tmp_path))
    assert spec.env["CUDA_VISIBLE_DEVICES"] == "1"
    assert spec.env["PYOPENGL_PLATFORM"] == "egl"
    assert "EGL_VISIBLE_DEVICES" not in spec.env


class _CalvinImported(Exception):
    pass


def test_calvin_worker_selects_the_egl_device_before_calvin_is_imported(monkeypatch) -> None:
    """calvin_env loads PyBullet's eglRenderer after these imports, so the device is chosen before them."""
    seen: list[str | None] = []

    def evaluate_policy_attribute(name):
        seen.append(mujoco_egl.os.environ.get("EGL_VISIBLE_DEVICES"))
        raise _CalvinImported(name)

    evaluate_policy = types.ModuleType("calvin_agent.evaluation.evaluate_policy")
    evaluate_policy.__getattr__ = evaluate_policy_attribute
    for name, module in (
        ("hydra", types.ModuleType("hydra")),
        ("calvin_agent", types.ModuleType("calvin_agent")),
        ("calvin_agent.evaluation", types.ModuleType("calvin_agent.evaluation")),
        ("calvin_agent.evaluation.evaluate_policy", evaluate_policy),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    _install(monkeypatch, _FakeEgl([None, 0, None, None, None]))
    monkeypatch.setattr(calvin_worker, "parse_args", lambda: Namespace(poll_interval=0.05))
    for name, value in (
        ("PYOPENGL_PLATFORM", "egl"), ("CUDA_VISIBLE_DEVICES", "1"), ("EGL_VISIBLE_DEVICES", "0"),
        ("TOKENIZERS_PARALLELISM", "false"), ("PYTHONDONTWRITEBYTECODE", "1"),
    ):
        monkeypatch.setenv(name, value)
    with pytest.raises(_CalvinImported):
        calvin_worker.main()
    assert seen == ["1"]
