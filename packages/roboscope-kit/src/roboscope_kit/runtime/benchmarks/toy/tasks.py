# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""The toy ``reach`` suite: a point moves to a target in the unit square.

The simulator is a few lines of NumPy, so the suite runs wherever the kit is installed. It exercises
the same path as every benchmark (Policy process, Workers, action chunks, scoring) and checks an
installation and a Policy's interface. Its numbers are not benchmark results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PROTOCOL_VERSION = "toy-v1"
ACTION_REPRESENTATION = "toy.delta-xy-v1"
SUITES = ("reach",)
EPISODES_PER_TASK = 10
ACTION_DIM = 2
# One action unit moves the point this far along an axis; actions are clipped to [-1, 1].
MAX_STEP = 0.05
SUCCESS_RADIUS = 0.02
SUCCESS_CRITERION = f"the point is within {SUCCESS_RADIUS} of the target after a step"
IMAGE_SIZE = 64
INSTRUCTION = "move the blue point to the red target"
_MARKER_HALF_WIDTH = 2
_SAMPLING_ATTEMPTS = 10_000


@dataclass(frozen=True)
class ToyTask:
    name: str
    min_distance: float
    max_distance: float
    horizon: int


TASKS = (
    ToyTask("reach_near", 0.15, 0.30, 15),
    ToyTask("reach_mid", 0.35, 0.55, 25),
    ToyTask("reach_far", 0.65, 0.85, 40),
)
TASK_NAMES = tuple(task.name for task in TASKS)
TASKS_BY_NAME = {task.name: task for task in TASKS}
QUICK_TEST_TASK = TASK_NAMES[0]


class ReachEnv:
    """A point at ``position`` moves by ``clip(action, -1, 1) * MAX_STEP`` per step inside the unit square."""

    def __init__(self, task: ToyTask) -> None:
        self.task = task
        self.position = np.zeros(2, dtype=np.float32)
        self.target = np.zeros(2, dtype=np.float32)

    def reset(self, seed: int) -> None:
        """Place the point and the target; the layout depends only on the task and the seed."""

        rng = np.random.default_rng([TASK_NAMES.index(self.task.name), seed])
        for _ in range(_SAMPLING_ATTEMPTS):
            start = rng.uniform(0.1, 0.9, size=2)
            distance = rng.uniform(self.task.min_distance, self.task.max_distance)
            angle = rng.uniform(0.0, 2.0 * np.pi)
            target = start + distance * np.array([np.cos(angle), np.sin(angle)])
            if np.all((target >= 0.05) & (target <= 0.95)):
                self.position = start.astype(np.float32)
                self.target = target.astype(np.float32)
                return
        raise RuntimeError(f"no layout found for toy task {self.task.name} seed {seed}")

    def step(self, action: np.ndarray) -> bool:
        """Apply one action and return whether the point has reached the target."""

        delta = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0) * np.float32(MAX_STEP)
        self.position = np.clip(self.position + delta, 0.0, 1.0).astype(np.float32)
        return self.success()

    def success(self) -> bool:
        return bool(np.linalg.norm(self.position - self.target) <= SUCCESS_RADIUS)

    def render(self) -> np.ndarray:
        """A top-down RGB image: white background, red target, blue point."""

        image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, dtype=np.uint8)
        for point, color in ((self.target, (220, 40, 40)), (self.position, (40, 80, 220))):
            column = int(round(float(point[0]) * (IMAGE_SIZE - 1)))
            row = int(round((1.0 - float(point[1])) * (IMAGE_SIZE - 1)))
            rows = slice(max(row - _MARKER_HALF_WIDTH, 0), row + _MARKER_HALF_WIDTH + 1)
            columns = slice(max(column - _MARKER_HALF_WIDTH, 0), column + _MARKER_HALF_WIDTH + 1)
            image[rows, columns] = color
        return image


def reference_action(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The action that moves straight to the target, as the shipped reference controller computes it."""

    return np.clip((target - position) / MAX_STEP, -1.0, 1.0).astype(np.float32)


__all__ = [
    "ACTION_DIM",
    "ACTION_REPRESENTATION",
    "EPISODES_PER_TASK",
    "IMAGE_SIZE",
    "INSTRUCTION",
    "MAX_STEP",
    "PROTOCOL_VERSION",
    "QUICK_TEST_TASK",
    "SUCCESS_CRITERION",
    "SUCCESS_RADIUS",
    "SUITES",
    "TASKS",
    "TASKS_BY_NAME",
    "TASK_NAMES",
    "ReachEnv",
    "ToyTask",
    "reference_action",
]
