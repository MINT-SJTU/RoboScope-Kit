# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

import sys

from .cli import main

print(
    "python -m roboscope_kit.runtime.benchmark is deprecated and will be removed in a later version; "
    "use `roboscope eval` or `roboscope check`",
    file=sys.stderr,
)
raise SystemExit(main())
