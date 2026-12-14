# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""VLA-Arena runtime adapter and factory."""

from .adapter import (
    VlaArenaBenchmarkAdapter,
    VlaArenaRuntimeConfig,
    validate_vla_arena_runtime,
)
from .camera import ArenaChunkCameraGate
from .factory import VLA_ARENA_DEFAULT_EPISODES, VlaArenaBenchmarkFactory
from .protocol import (
    VLA_ARENA_DEFAULT_SAFETY_COST_THRESHOLD,
    VLA_ARENA_SAFETY_SUITES,
    VLA_ARENA_SUITES,
    VlaArenaSuiteSpec,
    VlaArenaTaskSpec,
    task_key,
)

__all__ = [
    "ArenaChunkCameraGate",
    "VLA_ARENA_DEFAULT_EPISODES",
    "VLA_ARENA_DEFAULT_SAFETY_COST_THRESHOLD",
    "VLA_ARENA_SAFETY_SUITES",
    "VLA_ARENA_SUITES",
    "VlaArenaBenchmarkAdapter",
    "VlaArenaBenchmarkFactory",
    "VlaArenaRuntimeConfig",
    "VlaArenaSuiteSpec",
    "VlaArenaTaskSpec",
    "task_key",
    "validate_vla_arena_runtime",
]
