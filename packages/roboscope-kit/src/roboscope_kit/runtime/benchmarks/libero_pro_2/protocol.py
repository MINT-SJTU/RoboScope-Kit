# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""The frozen ``libero-pro-2-v1`` protocol: the held-out test split of LIBERO-Pro2.0.

Upstream defines 1,688 task-perturbation instances (``assets/task_manifest.json``) over the 40 LIBERO
tasks of four suites, and splits them by base task (``assets/benchmark_split_v1.json``): every case of
eight held-out base tasks, two per suite, forms the test split the LIBERO-Pro2.0 paper reports. A case is
``BASE`` (no perturbation), a static perturbation ``S01``-``S22`` applied at reset, or a runtime
perturbation ``D01``-``D20`` applied during the episode. Upstream published every case for every
held-out task except the five listed in ``MISSING_CASES``, which gives 339 instances.

Each instance runs ``EPISODES_PER_INSTANCE`` episodes from initial state ``INIT_STATE_ID``, episode ``i``
with environment and perturbation seed ``FIRST_SEED + i``: the schedule of upstream's documented
held-out evaluation (``run_grouped_eval.py plan --split test --group all --seed 142 --num-seeds 30
--init-state-ids 0``).
"""

from __future__ import annotations

from dataclasses import dataclass

PROTOCOL_VERSION = "libero-pro-2-v1"

# Policy action steps per episode (upstream task_manifest.json max_steps, the LIBERO horizons).
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
# Zero-based held-out base task ids of every suite (benchmark_split_v1.json "test").
TEST_TASKS = {
    "libero_spatial": (0, 8),
    "libero_object": (1, 8),
    "libero_goal": (3, 6),
    "libero_10": (5, 8),
}
CASES = ("BASE", *(f"S{index:02d}" for index in range(1, 23)), *(f"D{index:02d}" for index in range(1, 21)))
# Cases upstream filtered out as invalid for a held-out task; task_manifest.json has no entry for them.
MISSING_CASES = frozenset(
    {
        ("libero_spatial", 0, "S04"),
        ("libero_spatial", 8, "S04"),
        ("libero_goal", 3, "S05"),
        ("libero_10", 8, "S04"),
        ("libero_10", 8, "D06"),
    }
)
EPISODES_PER_INSTANCE = 30
FIRST_SEED = 142
INIT_STATE_ID = 0
SETTLE_STEPS = 10


def case_group(case_id: str) -> str:
    if case_id == "BASE":
        return "base"
    return "static" if case_id.startswith("S") else "dynamic"


@dataclass(frozen=True)
class Instance:
    suite: str
    task_id: int
    case_id: str

    @property
    def key(self) -> str:
        """The instance's task name in a run: ``<base task id>-<case>``, for example ``8-D03``."""
        return f"{self.task_id}-{self.case_id}"

    @property
    def group(self) -> str:
        return case_group(self.case_id)


def suite_instances(suite: str) -> tuple[Instance, ...]:
    if suite not in TEST_TASKS:
        raise ValueError(f"unsupported LIBERO-Pro2.0 suite: {suite}")
    return tuple(
        Instance(suite, task_id, case_id)
        for task_id in TEST_TASKS[suite]
        for case_id in CASES
        if (suite, task_id, case_id) not in MISSING_CASES
    )


def parse_instance(suite: str, key: str) -> Instance:
    for instance in suite_instances(suite):
        if instance.key == key:
            return instance
    raise ValueError(f"{suite} has no LIBERO-Pro2.0 test instance {key!r}")


def episode_seed(episode_index: int) -> int:
    if not 0 <= episode_index < EPISODES_PER_INSTANCE:
        raise ValueError(f"LIBERO-Pro2.0 episode index must be 0 to {EPISODES_PER_INSTANCE - 1}")
    return FIRST_SEED + episode_index


SUITES = tuple(TEST_TASKS)
TOTAL_INSTANCES = sum(len(suite_instances(suite)) for suite in SUITES)
