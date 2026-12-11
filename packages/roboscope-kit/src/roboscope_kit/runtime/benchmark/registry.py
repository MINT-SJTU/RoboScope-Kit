# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Explicit benchmark factory registry."""

from __future__ import annotations

from roboscope_kit.benchmark_specs import BenchmarkName

from .factories import BenchmarkFactory


def benchmark_factory(name: BenchmarkName) -> BenchmarkFactory:
    if name is BenchmarkName.ROBOINF:
        from roboscope_kit.runtime.benchmarks.roboinf.factory import Factory

        return Factory()
    if name is BenchmarkName.MANISKILL:
        from roboscope_kit.runtime.benchmarks.maniskill import ManiSkillBenchmarkFactory

        return ManiSkillBenchmarkFactory()
    if name is BenchmarkName.LIBERO:
        from roboscope_kit.runtime.benchmarks.libero import LiberoBenchmarkFactory

        return LiberoBenchmarkFactory()
    if name is BenchmarkName.LIBERO_PLUS:
        from roboscope_kit.runtime.benchmarks.libero_plus import LiberoPlusBenchmarkFactory

        return LiberoPlusBenchmarkFactory()
    if name is BenchmarkName.LIBERO_PRO:
        from roboscope_kit.runtime.benchmarks.libero_pro import LiberoProBenchmarkFactory

        return LiberoProBenchmarkFactory()
    if name is BenchmarkName.LIBERO_PRO_2:
        from roboscope_kit.runtime.benchmarks.libero_pro_2 import LiberoPro2BenchmarkFactory

        return LiberoPro2BenchmarkFactory()
    if name is BenchmarkName.LIBERO_MAX:
        from roboscope_kit.runtime.benchmarks.libero_max import LiberoMaxBenchmarkFactory

        return LiberoMaxBenchmarkFactory()
    if name is BenchmarkName.VLA_ARENA:
        from roboscope_kit.runtime.benchmarks.vla_arena import VlaArenaBenchmarkFactory

        return VlaArenaBenchmarkFactory()
    if name is BenchmarkName.ROBOTWIN:
        from roboscope_kit.runtime.benchmarks.robotwin import RoboTwinBenchmarkFactory

        return RoboTwinBenchmarkFactory()
    if name is BenchmarkName.ROBODOJO:
        from roboscope_kit.runtime.benchmarks.robodojo import RoboDojoBenchmarkFactory

        return RoboDojoBenchmarkFactory()
    if name is BenchmarkName.CALVIN:
        from roboscope_kit.runtime.benchmarks.calvin import CalvinBenchmarkFactory

        return CalvinBenchmarkFactory()
    if name is BenchmarkName.ROBOCASA:
        from roboscope_kit.runtime.benchmarks.robocasa import RoboCasaBenchmarkFactory

        return RoboCasaBenchmarkFactory()
    if name is BenchmarkName.ROBOCASA365:
        from roboscope_kit.runtime.benchmarks.robocasa365 import RoboCasa365BenchmarkFactory

        return RoboCasa365BenchmarkFactory()
    if name is BenchmarkName.METAWORLD:
        from roboscope_kit.runtime.benchmarks.metaworld import MetaworldBenchmarkFactory

        return MetaworldBenchmarkFactory()
    if name is BenchmarkName.RLBENCH:
        from roboscope_kit.runtime.benchmarks.rlbench import RLBenchBenchmarkFactory

        return RLBenchBenchmarkFactory()
    if name is BenchmarkName.ROBOMIMIC:
        from roboscope_kit.runtime.benchmarks.robomimic import RobomimicBenchmarkFactory

        return RobomimicBenchmarkFactory()
    if name is BenchmarkName.SIMPLER_ENV:
        from roboscope_kit.runtime.benchmarks.simpler_env import SimplerEnvBenchmarkFactory

        return SimplerEnvBenchmarkFactory()
    if name is BenchmarkName.TOY:
        from roboscope_kit.runtime.benchmarks.toy import ToyBenchmarkFactory

        return ToyBenchmarkFactory()
    raise ValueError(f"unsupported benchmark: {name.value}")


__all__ = ["benchmark_factory"]
