# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Forkserver preload module activating Evo-DexBench central rendering in env child processes."""

from __future__ import annotations

import os

_ADDRESS = os.environ.get("EVO_DEXBENCH_RENDER_SERVICE")
if _ADDRESS:
    from .central_render import install_worker

    install_worker(_ADDRESS)
