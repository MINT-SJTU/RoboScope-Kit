# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Run the public Kit CLI on a subset of one Evo-DexBench suite, for native comparisons.

All arguments go to ``roboscope`` unchanged, starting with ``eval``. Set
``EVO_DEXBENCH_TASKS`` to comma-separated task ids of the chosen suite
(for example ``m02_v1``); each keeps its full evaluation_v1 schedule, so the
result pairs with ``dexbench evaluate --task-id`` on the same task. The run is
recorded as a subset unless it lists the whole suite in order. ``--quick-test``
runs one wave of the first listed task: upstream's four-episode schedule.
"""

from __future__ import annotations

import os
import sys


def main() -> int:
    from roboscope_kit.cli import main as kit_main

    argv = list(sys.argv[1:])
    tasks = os.environ.get("EVO_DEXBENCH_TASKS", "").strip()
    if tasks and "--tasks" not in argv:
        argv.extend(("--tasks", tasks))
    return kit_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
