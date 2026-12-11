# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Give every LIBERO episode the reset history native serial evaluation gives it.

LIBERO re-samples fixture placement from the global NumPy RNG on every ``env.reset()``, and
``set_init_state`` restores only the MuJoCo state, not that placement. Every hard reset also appends the
task's open/close and on/off samplers to a list the environment keeps for its lifetime, so how many
random numbers a reset draws depends on how many resets that environment object has done. Native
evaluation seeds one new environment per task and runs episodes ``0..N-1`` in order: episode ``e``
starts with reset ``e + 1`` of a seeded environment that has done ``e`` resets.

Before reset ``k + 1`` that history is fully described by the global RNG state and the length of the
sampler list, which is ``m * (k + 1)`` for a task whose BDDL file declares ``m`` such samplers. Workers of
one run record the RNG state every reset of every task leaves, which is the state the next reset starts
from, in the run's state directory, so each reset
of the native order is computed once per run: a Worker restores the state it needs, and replays resets
only for states no Worker has reached yet.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

RngState = tuple


def property_samplers(env: object) -> list:
    """The environment's open/close and on/off samplers; the one LIBERO internal this module touches."""

    return env.env.object_property_initializers


def set_reset_count(env: object, resets: int, samplers_per_load: int) -> None:
    """Make ``env`` sample on its next reset as a seeded environment that has done ``resets`` resets."""

    samplers = property_samplers(env)
    if samplers_per_load and len(samplers) % samplers_per_load:
        raise RuntimeError(
            f"LIBERO environment has {len(samplers)} property samplers, not a multiple of the "
            f"{samplers_per_load} its task loads per reset"
        )
    samplers[:] = samplers[:samplers_per_load] * (resets + 1)


def reset_outcome(env: object) -> str:
    """Digest of what a reset decides: the RNG state it leaves and the simulator state and fixture poses."""

    sim = env.sim
    digest = hashlib.sha256(rng_bytes(np.random.get_state()))
    for array in (sim.model.body_pos, sim.model.body_quat, sim.data.qpos, sim.data.qvel):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def rng_bytes(state: RngState) -> bytes:
    name, keys, position, has_gauss, cached = state
    return json.dumps([name, int(position), int(has_gauss), float(cached)]).encode() + np.asarray(
        keys, dtype=np.uint32
    ).tobytes()


class ResetHistory:
    """The global RNG state after each reset count of one task, shared by the Workers of a run.

    ``directory`` holds one file per reset count ``k``: the RNG state a seeded environment has after
    ``k`` resets. Files are written atomically and never change; a Worker that reaches a state another
    Worker already wrote checks that both are identical.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def _path(self, resets: int) -> Path:
        return self.directory / f"{resets:04d}.json"

    def load(self, resets: int) -> RngState | None:
        try:
            value = json.loads(self._path(resets).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        return (value["name"], np.asarray(value["keys"], dtype=np.uint32), value["position"],
                value["has_gauss"], value["cached_gaussian"])

    def record(self, resets: int, state: RngState) -> None:
        existing = self.load(resets)
        if existing is not None:
            if rng_bytes(existing) != rng_bytes(state):
                raise RuntimeError(
                    f"LIBERO reset history differs between Workers after {resets} resets in {self.directory}"
                )
            return
        name, keys, position, has_gauss, cached = state
        payload = {
            "name": name,
            "keys": np.asarray(keys, dtype=np.uint32).tolist(),
            "position": int(position),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        }
        handle, temporary = tempfile.mkstemp(dir=self.directory, prefix=".tmp-")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(payload, stream)
            os.replace(temporary, self._path(resets))
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def latest(self, at_most: int) -> tuple[int, RngState] | None:
        """The recorded state with the most resets, up to ``at_most``."""

        for resets in range(at_most, -1, -1):
            state = self.load(resets)
            if state is not None:
                return resets, state
        return None
