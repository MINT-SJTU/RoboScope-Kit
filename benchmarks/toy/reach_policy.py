# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""The Policy of the quick start: a proportional controller for the built-in toy ``reach`` suite.

``roboscope build toy <install-dir>`` copies this file into the install directory:

    roboscope eval toy reach --policy <install-dir>/reach_policy.py
"""

import json
from pathlib import Path

import numpy as np

from roboscope_kit import ActionChunk, BenchmarkName, Policy, PolicyCapabilities, run


class ReachPolicy(Policy):
    def load(self, context):
        # A real Policy loads its model from context.checkpoint_path here.
        controller = json.loads((Path(context.checkpoint_path) / "controller.json").read_text())
        self.gain = controller["gain"]
        return PolicyCapabilities(
            supported_benchmarks=(BenchmarkName.TOY,),
            required_features=("state.proprioception", "state.target"),
        )

    def act(self, observation):
        position = observation.features["state.proprioception"]
        target = observation.features["state.target"]
        action = np.clip(self.gain * (target - position), -1.0, 1.0)
        return ActionChunk(action.astype(np.float32))


if __name__ == "__main__":
    run(ReachPolicy())
