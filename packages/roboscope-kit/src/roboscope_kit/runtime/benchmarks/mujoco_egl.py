"""Select the EGL device MuJoCo renders on, inside a Worker whose ``CUDA_VISIBLE_DEVICES`` is set.

The runtime gives each MuJoCo Worker one GPU through ``CUDA_VISIBLE_DEVICES``. The EGL device index
MuJoCo needs (``MUJOCO_EGL_DEVICE_ID``) is a different number: EGL may list every GPU on the host or
only the visible ones (NVIDIA's EGL applies ``CUDA_VISIBLE_DEVICES`` in some containers), it may list
non-NVIDIA devices too, and its order need not match CUDA's. So the Worker asks EGL which of its
devices is CUDA device 0 (``EGL_CUDA_DEVICE_NV``, numbered within ``CUDA_VISIBLE_DEVICES``) and
renders on that one. Call :func:`select_mujoco_egl_device` before MuJoCo, robosuite, or a benchmark
that imports them is imported.

robosuite asserts when ``robosuite.utils.binding_utils`` is imported that ``MUJOCO_EGL_DEVICE_ID``
appears in ``CUDA_VISIBLE_DEVICES``, that is, that it is a physical GPU index. It reads the variable
again only when it creates a rendering context, so the EGL index is set after that module is imported.

PyBullet's ``eglRenderer`` plugin (CALVIN) has the same problem with ``EGL_VISIBLE_DEVICES``, which it
reads as an index into every device ``eglQueryDevicesEXT`` lists; :func:`select_egl_visible_device`
sets it the same way, before the plugin is loaded.
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
import os
from collections.abc import Sequence

EGL_CUDA_DEVICE_NV = 0x323A
_LIBRARIES = ("libEGL.so.1", "libEGL.so")


class EglDeviceQuery:
    """The two EGL device-query entry points, loaded from the system ``libEGL``."""

    def __init__(self) -> None:
        library = None
        errors = []
        for name in _LIBRARIES:
            try:
                library = ctypes.CDLL(name)
                break
            except OSError as error:
                errors.append(str(error))
        if library is None:
            raise RuntimeError(f"cannot load libEGL for EGL rendering: {'; '.join(errors)}")
        get_proc = library.eglGetProcAddress
        get_proc.restype = ctypes.c_void_p
        get_proc.argtypes = (ctypes.c_char_p,)
        query_devices = get_proc(b"eglQueryDevicesEXT")
        if not query_devices:
            raise RuntimeError("libEGL does not provide eglQueryDevicesEXT (EGL_EXT_device_enumeration)")
        self._query_devices = ctypes.CFUNCTYPE(
            ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)
        )(query_devices)
        query_attribute = get_proc(b"eglQueryDeviceAttribEXT")
        self._query_attribute = (
            ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t))(
                query_attribute
            )
            if query_attribute
            else None
        )

    def cuda_devices(self) -> list[int | None]:
        """Return each EGL device's ``EGL_CUDA_DEVICE_NV``, or ``None`` where EGL does not report one."""
        count = ctypes.c_int()
        if not self._query_devices(0, None, ctypes.byref(count)):
            raise RuntimeError("eglQueryDevicesEXT failed to count EGL devices")
        devices = (ctypes.c_void_p * count.value)()
        if not self._query_devices(count.value, devices, ctypes.byref(count)):
            raise RuntimeError("eglQueryDevicesEXT failed to list EGL devices")
        result: list[int | None] = []
        for device in devices[: count.value]:
            value = ctypes.c_ssize_t()
            found = self._query_attribute is not None and self._query_attribute(
                device, EGL_CUDA_DEVICE_NV, ctypes.byref(value)
            )
            result.append(int(value.value) if found else None)
        return result


def egl_device_for_cuda_device_zero(cuda_devices: Sequence[int | None]) -> int:
    """Pick the EGL index for this process's CUDA device 0 from each EGL device's CUDA index."""
    for index, cuda_device in enumerate(cuda_devices):
        if cuda_device == 0:
            return index
    if len(cuda_devices) == 1:
        return 0
    raise RuntimeError(
        f"cannot choose an EGL device: none of the {len(cuda_devices)} EGL devices reports "
        f"CUDA device 0 through EGL_CUDA_DEVICE_NV (reported: {list(cuda_devices)}, "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}). Check that the NVIDIA driver "
        "and its EGL library are installed and that the Worker's GPU is visible to it."
    )


def egl_device_of_this_worker() -> int:
    """Return the index, among the devices libEGL lists, of this Worker's CUDA device 0."""
    return egl_device_for_cuda_device_zero(EglDeviceQuery().cuda_devices())


def select_egl_visible_device() -> None:
    """Set ``EGL_VISIBLE_DEVICES`` to the EGL device of this Worker's GPU when PyOpenGL renders with EGL.

    PyBullet's ``eglRenderer`` plugin reads the variable when the plugin is loaded; unset, it takes the
    first device that initializes, which is not necessarily this Worker's GPU.
    """
    if os.environ.get("PYOPENGL_PLATFORM", "").lower() != "egl":
        return
    os.environ["EGL_VISIBLE_DEVICES"] = str(egl_device_of_this_worker())


def select_mujoco_egl_device() -> None:
    """Set ``MUJOCO_EGL_DEVICE_ID`` to the EGL device of this Worker's GPU when MuJoCo renders with EGL."""
    if os.environ.get("MUJOCO_GL", "").lower() != "egl":
        return
    device = str(egl_device_of_this_worker())
    os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
    if importlib.util.find_spec("robosuite") is not None:
        importlib.import_module("robosuite.utils.binding_utils")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = device
