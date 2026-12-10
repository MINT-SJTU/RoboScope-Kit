# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""The built-in toy benchmark: a 2-D reaching task simulated in NumPy."""

from .adapter import ToyBenchmarkAdapter, ToyRuntimeConfig
from .factory import ToyBenchmarkFactory

__all__ = ["ToyBenchmarkAdapter", "ToyBenchmarkFactory", "ToyRuntimeConfig"]
