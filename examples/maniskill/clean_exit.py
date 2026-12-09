"""Run ManiSkill scripts without SAPIEN's process-shutdown renderer teardown."""

from __future__ import annotations

import os
import runpy
import sys
from collections.abc import Callable
from pathlib import Path


def exit_after_success(main: Callable[[], object]) -> None:
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def run_script() -> None:
    script = Path(sys.argv[1]).resolve(strict=True)
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path[0] = str(script.parent)
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as error:
        if error.code not in (None, 0):
            raise


if __name__ == "__main__":
    exit_after_success(run_script)
