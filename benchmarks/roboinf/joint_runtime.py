"""Process-local RoboTwin helpers for the pinned joint-action evaluator."""

import os
import sys
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def install(root):
    from robotwin_runtime import (
        _SharedSapien,
        install_gripper_only_planner,
        install_shared_engine,
        install_skip_unread_static_cameras,
    )

    previous = Path.cwd()
    sys.path.insert(0, str(root))
    try:
        os.chdir(root)
        from envs._base_task import Base_Task

        install_gripper_only_planner()
        install_skip_unread_static_cameras()
        native = Base_Task.setup_scene

        def first_scene(self, **kwargs):
            # Keep the native order of first engine/renderer construction.
            native(self, **kwargs)
            _SharedSapien.engine, _SharedSapien.renderer = self.engine, self.renderer
            install_shared_engine()

        Base_Task.setup_scene = first_scene
    finally:
        sys.path.remove(str(root))
        os.chdir(previous)
