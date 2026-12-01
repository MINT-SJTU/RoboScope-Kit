# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Vulkan ICD selection for SAPIEN-based simulator workers."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

VULKAN_ICD_DIRS: tuple[str, ...] = ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d")
NVIDIA_ICD = "nvidia_icd.json"


def nvidia_vulkan_icd_env(
    environ: Mapping[str, str] | None = None,
    *,
    icd_dirs: Sequence[str] | None = None,
    require_nvidia: bool = False,
    benchmark: str = "SAPIEN",
) -> dict[str, str]:
    """Select the regular NVIDIA Vulkan ICD when other ICDs would break SAPIEN.

    SAPIEN breaks when the Vulkan loader loads an ICD besides ``nvidia_icd.json``: with
    NVIDIA's Vulkan SC ICD (``nvidia_icd_vksc.json``) SAPIEN can segfault during initialization
    or renderer teardown, and with Mesa's ICDs (lvp, intel, radeon, ...) creating the renderer
    can fail with ``ErrorExtensionNotPresent``. When the caller has not set ``VK_ICD_FILENAMES``
    or ``VK_DRIVER_FILES`` and other ICDs are installed, return
    ``{"VK_ICD_FILENAMES": <nvidia_icd.json>}`` for the subprocess.
    """

    environ = os.environ if environ is None else environ
    if environ.get("VK_ICD_FILENAMES") or environ.get("VK_DRIVER_FILES"):
        return {}
    dirs = VULKAN_ICD_DIRS if icd_dirs is None else icd_dirs
    icds = sorted(path for directory in dirs for path in Path(directory).glob("*.json"))
    others = [str(path) for path in icds if path.name != NVIDIA_ICD]
    if not others:
        return {}
    nvidia = next((str(path) for path in icds if path.name == NVIDIA_ICD), None)
    if nvidia is not None:
        return {"VK_ICD_FILENAMES": nvidia}
    if not require_nvidia:
        return {}
    raise RuntimeError(
        f"Vulkan ICDs besides the NVIDIA one are installed ({', '.join(others)}), and no {NVIDIA_ICD} "
        f"was found in {', '.join(dirs)}; {benchmark} requires the NVIDIA Vulkan driver. "
        f"Install it or export VK_ICD_FILENAMES=<dir>/{NVIDIA_ICD} before running {benchmark}"
    )


__all__ = ["NVIDIA_ICD", "VULKAN_ICD_DIRS", "nvidia_vulkan_icd_env"]
