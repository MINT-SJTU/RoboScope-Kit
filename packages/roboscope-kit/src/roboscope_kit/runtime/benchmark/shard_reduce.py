# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Reduce the ``result.json`` documents of sharded runs into one merged result.

``shard_merge`` re-aggregates from every shard's completed-record tree, which needs the
benchmark runtime on the machine doing the merge. This module works from the shard
``result.json`` documents alone: each shard already reports what it ran (episode counts, and
for benchmarks whose metric needs the whole run, raw partials from ``aggregate_partial``), so
merging is arithmetic plus a coverage check, with no simulator, factory or manifest involved.

Coverage is established by accounting instead of by re-listing the workload: the shard indexes
must be exactly ``0..N-1``, all shards must describe the same benchmark and suite, and their
record counts must add up to the ``full_total_records`` every shard recorded. Because the
partition is ``position % N``, a consistent index set plus a matching total leaves no room for
a missing or duplicated shard index. Result-only accounting cannot prove record-level
ownership or uniqueness; use record-tree merging for that stronger check.

Rate metrics (steps/s, elapsed) are never aggregated across instances.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from roboscope_kit.policy import DEFAULT_EVAL_MODE
from roboscope_kit.runtime.benchmarks.calvin.adapter import merge_sequence_lengths
from roboscope_kit.runtime.benchmarks.maniskill.metrics import (
    merge_task_results as merge_maniskill_task_results,
)
from roboscope_kit.runtime.benchmarks.maniskill.metrics import validate_task_results
from roboscope_kit.runtime.benchmarks.metaworld.adapter import merge_task_results

from .shard_validation import (
    require_count,
    shard_metadata,
    validate_shard_accounting,
    validate_shard_identity,
    validate_shard_set,
)

# Benchmarks whose official_result is a per-task table that can be summed row by row:
# name -> (row key, whether the result also carries runtime_metrics to sum).
_ADDITIVE_TABLES: dict[str, tuple[str, bool]] = {
    "libero": ("task_id", True),
    "libero_plus": ("task_id", True),
    "libero_pro": ("task_id", True),
    "libero_pro_2": ("task", True),
    "robotwin": ("task", False),
    "robocasa": ("task", False),
    "robocasa365": ("task", False),
    "robodojo": ("task", False),
    "robomimic": ("task", False),
    "simpler_env": ("task", False),
    "toy": ("task", False),
}
_SHARD_RATE_KEYS = ("elapsed_s", "steps_per_s", "episodes_per_s", "total_steps")


def merge_shard_results(shard_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge the parsed ``result.json`` of every shard; raises ``ValueError`` on any inconsistency."""

    if not shard_results:
        raise ValueError("no shard results to merge")
    shard_meta = validate_shard_set(shard_results)
    ordered = sorted(shard_results, key=lambda shard: shard_metadata(shard)["index"])
    identity = validate_shard_identity(ordered)
    for shard in ordered:
        validate_shard_accounting(shard)
    standard = _merge_standard(ordered, shard_meta["full_total_records"])
    excluded = [episode for shard in ordered for episode in shard.get("excluded", ())]
    if identity["benchmark"] == "rlbench":
        raise ValueError("RLBench shard merging is unavailable until policy identity can be verified")
    official = _merge_official(identity["benchmark"], [shard["official_result"] for shard in ordered])
    for shard in ordered:
        _validate_partial_counts(identity["benchmark"], shard)
    _validate_official_counts(identity["benchmark"], official, standard)
    if identity["benchmark"] == "maniskill":
        _validate_maniskill_profiles(official, identity, require_complete=True)
        official["formal"] = identity.get("complete_named_suite") is True
    return {
        "sdk_version": 1,
        "merged": True,
        "merge_method": "shard-result-reduce",
        "eval_mode": ordered[0].get("eval_mode", DEFAULT_EVAL_MODE),
        "active_fast_optimizations": list(ordered[0].get("active_fast_optimizations") or ()),
        "shard": {
            "count": shard_meta["count"],
            "indexes": [shard_metadata(shard)["index"] for shard in ordered],
            "episodes_per_shard": shard_meta["episodes_per_shard"],
            "build": shard_meta["build"],
        },
        "benchmark": ordered[0]["benchmark"],
        **({"selection": ordered[0]["selection"]} if "selection" in ordered[0] else {}),
        **({"policy_io": ordered[0]["policy_io"]} if ordered[0].get("policy_io") is not None else {}),
        "result": standard,
        **({"excluded": excluded} if excluded else {}),
        "official_result": official,
        "shards": [_shard_summary(shard) for shard in ordered],
        "validation": {
            "total_records": shard_meta["full_total_records"],
            "coverage": "accounted",
        },
    }


def _merge_standard(shards: Sequence[Mapping[str, Any]], full_total: int) -> dict[str, Any]:
    results = [shard["result"] for shard in shards]
    episodes = sum(result["episodes"] for result in results)
    excluded = sum(result.get("excluded_episodes", 0) for result in results)
    if (episodes + excluded != full_total
            or sum(result["total_episodes"] for result in results) != full_total):
        raise ValueError(
            f"shards report {episodes} records against a {full_total}-record workload; "
            "the partition is not complete"
        )
    successes = sum(result["successes"] for result in results)
    maniskill = shards[0]["benchmark"].get("benchmark") == "maniskill"
    explicit_scores = maniskill and any("return_evaluated_episodes" in result for result in results)
    scored = (
        sum(result.get("success_evaluated_episodes", result["episodes"]) for result in results)
        if maniskill else episodes
    )
    standard = {
        "state": "complete",
        "episodes": episodes,
        "successes": successes,
        "failures": scored - successes,
        "total_steps": sum(result["total_steps"] for result in results),
        "total_episodes": full_total,
        "success_rate": successes / scored if scored else None,
        "completed_items": sum(result["completed_items"] for result in results),
        **({"excluded_episodes": excluded} if excluded else {}),
    }
    if explicit_scores:
        standard.update(success_evaluated_episodes=scored, return_evaluated_episodes=episodes - scored)
    return standard


def _merge_official(benchmark: str, partials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if benchmark == "maniskill":
        return merge_maniskill_task_results(partials)
    if benchmark in _ADDITIVE_TABLES:
        key, has_runtime_metrics = _ADDITIVE_TABLES[benchmark]
        official = _sum_task_tables(partials, key, has_runtime_metrics)
        if benchmark == "robocasa365":
            from roboscope_kit.runtime.benchmarks.robocasa365.adapter import split_results

            expected = partials[0]["coverage"]["expected"]
            if any(partial["coverage"]["expected"] != expected for partial in partials):
                raise ValueError("RoboCasa365 shards disagree on the expected workload")
            completed = sum(row["episodes"] for row in official["tasks"])
            official.update({
                "metric": "episode_success_any_step",
                "full_suite": all(partial["full_suite"] for partial in partials),
                "native_equivalence_verified": False,
                "coverage": {"expected": expected, "completed": completed,
                             "complete": completed == expected},
                "splits": split_results(official["tasks"]),
            })
        if benchmark == "libero_pro_2":
            from roboscope_kit.runtime.benchmarks.libero_pro_2.adapter import group_summary

            official["groups"] = group_summary(official["tasks"])
        return official
    if benchmark == "calvin":
        return merge_sequence_lengths(list(partials))
    if benchmark == "metaworld":
        return merge_task_results(list(partials))
    if benchmark == "roboinf":
        return _merge_roboinf_results(partials)
    if benchmark == "libero_max":
        return _merge_libero_max_results(partials)
    if benchmark == "vla_arena":
        return _merge_vla_arena_results(partials)
    raise ValueError(f"no shard reducer for benchmark {benchmark!r}")


def _roboinf_partial_counts(partial: Mapping[str, Any]) -> tuple[int, dict[str, tuple[int, int, int]]]:
    if partial.get("partial") is not True or partial.get("formal") is not False:
        raise ValueError("RoboInF shard official_result is not a partial aggregate")
    expected_cases = require_count(partial.get("expected_cases"), "RoboInF expected_cases", minimum=1)
    tasks = partial.get("tasks")
    if not isinstance(tasks, Mapping):
        raise ValueError("RoboInF shard tasks must be an object")
    parsed: dict[str, tuple[int, int, int]] = {}
    for task_name, row in tasks.items():
        if not isinstance(row, Mapping):
            raise ValueError(f"RoboInF shard task {task_name} must be an object")
        cases = require_count(row.get("cases"), f"RoboInF {task_name} cases")
        tr = require_count(row.get("successes"), f"RoboInF {task_name} successes")
        jr = require_count(row.get("joint_successes"), f"RoboInF {task_name} joint_successes")
        if tr > cases or jr > tr:
            raise ValueError(f"RoboInF {task_name} partial counts are inconsistent")
        parsed[str(task_name)] = (cases, tr, jr)
    return expected_cases, parsed


def _merge_roboinf_results(partials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected_cases_set: set[int] = set()
    totals: dict[str, list[int]] = {}
    for partial in partials:
        expected_cases, parsed = _roboinf_partial_counts(partial)
        expected_cases_set.add(expected_cases)
        for task_name, (cases, tr, jr) in parsed.items():
            acc = totals.setdefault(task_name, [0, 0, 0])
            acc[0] += cases
            acc[1] += tr
            acc[2] += jr
    if len(expected_cases_set) != 1:
        raise ValueError("RoboInF shards disagree on expected case counts")
    expected_cases = expected_cases_set.pop()
    total_cases = sum(acc[0] for acc in totals.values())
    if total_cases != expected_cases or total_cases < 1:
        raise ValueError("RoboInF shard coverage is incomplete")
    tasks = {
        task_name: {
            "cases": acc[0],
            "TR": acc[1] / acc[0],
            "JR": acc[2] / acc[0],
        }
        for task_name, acc in sorted(totals.items())
        if acc[0] > 0
    }
    return {
        "tasks": tasks,
        "formal": total_cases == 861,
        "macro_TR": mean(row["TR"] for row in tasks.values()),
        "macro_JR": mean(row["JR"] for row in tasks.values()),
    }


def _merge_vla_arena_results(partials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from roboscope_kit.runtime.benchmarks.vla_arena.protocol import compute_level_summary, task_key

    layout = [row["task_key"] for row in partials[0]["tasks"]]
    if len(layout) != len(set(layout)):
        raise ValueError("VLA-Arena official_result contains duplicate tasks")
    safety_constrained = bool(partials[0]["safety_constrained"])
    threshold = float(partials[0]["safety_cost_threshold"])
    gating = partials[0].get("safety_cost_gating")
    if type(gating) is not bool:
        raise ValueError("VLA-Arena official_result must record safety_cost_gating")
    merged: dict[str, dict[str, Any]] = {}
    for partial in partials:
        if [row["task_key"] for row in partial["tasks"]] != layout:
            raise ValueError("VLA-Arena shards list different task sets in their official_result")
        if (
            bool(partial["safety_constrained"]) != safety_constrained
            or partial.get("safety_cost_gating") is not gating
            or not math.isclose(
                float(partial["safety_cost_threshold"]), threshold, rel_tol=0.0, abs_tol=1e-12
            )
        ):
            raise ValueError("VLA-Arena shards disagree on safety configuration")
        for row in partial["tasks"]:
            level = require_count(row.get("level"), "VLA-Arena task level")
            task_id = require_count(row.get("task_id"), "VLA-Arena task_id")
            if row["task_key"] != task_key(level, task_id):
                raise ValueError(
                    f"VLA-Arena task_key {row['task_key']!r} disagrees with level={level}, task_id={task_id}"
                )
            episodes = require_count(row["episodes"], "VLA-Arena task episodes")
            successes = require_count(row["successes"], "VLA-Arena task successes")
            raw_successes = require_count(row.get("raw_successes"), "VLA-Arena task raw_successes")
            safe_successes = require_count(row.get("safe_successes"), "VLA-Arena task safe_successes")
            expected_successes = safe_successes if gating else raw_successes
            if successes != expected_successes:
                raise ValueError("VLA-Arena task successes disagree with safety_cost_gating")
            if safe_successes > raw_successes or raw_successes > episodes:
                raise ValueError("VLA-Arena task success counts are inconsistent")
            cost_sum = float(row.get("cost_sum", 0.0))
            if not math.isfinite(cost_sum) or cost_sum < 0:
                raise ValueError("VLA-Arena task cost_sum must be finite and non-negative")
            target = merged.setdefault(
                row["task_key"],
                {
                    "task_key": row["task_key"],
                    "level": level,
                    "task_id": task_id,
                    "task_description": str(row.get("task_description", "")),
                    "episodes": 0,
                    "successes": 0,
                    "raw_successes": 0,
                    "safe_successes": 0,
                    "cost_sum": 0.0,
                },
            )
            target["episodes"] += episodes
            target["successes"] += successes
            target["raw_successes"] += raw_successes
            target["safe_successes"] += safe_successes
            target["cost_sum"] += cost_sum
            if not target["task_description"] and row.get("task_description"):
                target["task_description"] = str(row["task_description"])

    rows = []
    for key in layout:
        row = merged[key]
        ep = row["episodes"]
        row["success_rate"] = row["successes"] / ep if ep else 0.0
        row["raw_success_rate"] = row["raw_successes"] / ep if ep else 0.0
        row["safe_success_rate"] = row["safe_successes"] / ep if ep else 0.0
        row["mean_cost"] = row["cost_sum"] / ep if ep else 0.0
        rows.append(row)

    levels, suite_success_rate = compute_level_summary(rows)
    wait = sum(float(p["runtime_metrics"]["inference_wait_s"]) for p in partials)
    elapsed = sum(float(p["runtime_metrics"]["episode_elapsed_s"]) for p in partials)
    renders = sum(int(p["runtime_metrics"].get("camera_renders", 0)) for p in partials)
    skipped = sum(int(p["runtime_metrics"].get("camera_renders_skipped", 0)) for p in partials)
    return {
        "tasks": rows,
        "levels": levels,
        "suite_success_rate": suite_success_rate,
        "safety_constrained": safety_constrained,
        "safety_cost_threshold": threshold,
        "safety_cost_gating": gating,
        "runtime_metrics": {
            "inference_wait_s": wait,
            "episode_elapsed_s": elapsed,
            "inference_wait_ratio": wait / max(elapsed, 1e-9),
            "camera_renders": renders,
            "camera_renders_skipped": skipped,
        },
    }


def _libero_max_partial_counts(
    partial: Mapping[str, Any],
) -> tuple[str, int, int, dict[tuple[str, str, str], tuple[int, int, int, int, int, int]]]:
    from roboscope_kit.runtime.benchmarks.libero_max.protocol import (
        LIBERO_MAX_BASE_SUITES,
        LIBERO_MAX_EVENTS,
        LIBERO_MAX_SOURCES,
        LIBERO_MAX_TRACKS,
    )

    if partial.get("partial") is not True or partial.get("formal") is not False:
        raise ValueError("LIBERO-Max shard official_result is not a partial aggregate")
    track = partial.get("track")
    if not isinstance(track, str) or track not in LIBERO_MAX_TRACKS:
        raise ValueError(f"LIBERO-Max shard track is invalid: {track!r}")
    expected_formal = LIBERO_MAX_TRACKS[track].expected_cases
    expected_cases = require_count(partial.get("expected_cases"), "LIBERO-Max expected_cases", minimum=1)
    formal_target = require_count(partial.get("formal_target"), "LIBERO-Max formal_target", minimum=1)
    if formal_target != expected_formal:
        raise ValueError(
            f"LIBERO-Max shard formal_target {formal_target} disagrees with track {track!r} "
            f"({expected_formal})"
        )
    raw_cells = partial.get("cells")
    if not isinstance(raw_cells, Mapping):
        raise ValueError("LIBERO-Max shard cells must be an object")
    parsed: dict[tuple[str, str, str], tuple[int, int, int, int, int, int]] = {}
    for cell_key, row in raw_cells.items():
        if not isinstance(row, Mapping):
            raise ValueError(f"LIBERO-Max shard cell {cell_key!r} must be an object")
        src, suite, event = str(row["source"]), str(row["task_suite_name"]), str(row["change_type"])
        key = (src, suite, event)
        if cell_key != f"{src}|{suite}|{event}" or key in parsed:
            raise ValueError(f"LIBERO-Max shard cell key mismatch or duplicate: {cell_key!r}")
        if (
            src not in LIBERO_MAX_SOURCES
            or suite not in LIBERO_MAX_BASE_SUITES
            or event not in LIBERO_MAX_EVENTS
        ):
            raise ValueError(f"out-of-protocol LIBERO-Max shard cell dimensions: {key!r}")
        cases = require_count(row.get("cases"), f"LIBERO-Max {cell_key} cases")
        base_s = require_count(row.get("base_success"), f"LIBERO-Max {cell_key} base_success")
        dyn_s = require_count(row.get("dynamic_success"), f"LIBERO-Max {cell_key} dynamic_success")
        reg = require_count(row.get("regressed"), f"LIBERO-Max {cell_key} regressed")
        trig = require_count(row.get("triggered"), f"LIBERO-Max {cell_key} triggered")
        resp = require_count(row.get("response_reached"), f"LIBERO-Max {cell_key} response_reached")
        if (
            base_s > cases
            or dyn_s > cases
            or reg < max(0, base_s - dyn_s)
            or reg > min(base_s, cases - dyn_s)
            or trig > cases
            or resp > trig
        ):
            raise ValueError(f"LIBERO-Max {cell_key} partial counts are inconsistent")
        parsed[key] = (cases, base_s, dyn_s, reg, trig, resp)
    return track, expected_cases, expected_formal, parsed


def _merge_libero_max_results(partials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from roboscope_kit.runtime.benchmarks.libero_max.protocol import aggregate_paired_cells

    tracks: set[str] = set()
    expected_set: set[int] = set()
    formal_set: set[int] = set()
    totals: dict[tuple[str, str, str], list[int]] = {}
    for partial in partials:
        track, expected_cases, formal_target, parsed = _libero_max_partial_counts(partial)
        tracks.add(track)
        expected_set.add(expected_cases)
        formal_set.add(formal_target)
        for key, vals in parsed.items():
            acc = totals.setdefault(key, [0, 0, 0, 0, 0, 0])
            for idx, v in enumerate(vals):
                acc[idx] += v
    if len(tracks) != 1 or len(expected_set) != 1 or len(formal_set) != 1:
        raise ValueError("LIBERO-Max shards disagree on track or expected case counts")
    expected_cases = expected_set.pop()
    formal_target = formal_set.pop()
    total_cases = sum(acc[0] for acc in totals.values())
    if total_cases != expected_cases or total_cases < 1:
        raise ValueError("LIBERO-Max shard coverage is incomplete")
    return aggregate_paired_cells(totals, formal_target=formal_target)


def _sum_task_tables(
    partials: Sequence[Mapping[str, Any]], key: str, has_runtime_metrics: bool
) -> dict[str, Any]:
    """Sum per-task episode/success counts; every shard lists every task but runs only some."""

    layout = [row[key] for row in partials[0]["tasks"]]
    if len(layout) != len(set(layout)):
        raise ValueError("official_result contains duplicate tasks")
    merged: dict[Any, dict[str, Any]] = {}
    for partial in partials:
        if [row[key] for row in partial["tasks"]] != layout:
            raise ValueError("shards list different task sets in their official_result")
        for row in partial["tasks"]:
            episodes = require_count(row["episodes"], "task episodes")
            successes = require_count(row["successes"], "task successes")
            if successes > episodes:
                raise ValueError("task successes exceed its episodes")
            initial = {**row, "episodes": 0, "successes": 0}
            if "score_sum" in row:
                initial["score_sum"] = 0.0
            target = merged.setdefault(row[key], initial)
            target["episodes"] += row["episodes"]
            target["successes"] += row["successes"]
            if "score_sum" in target:
                score = row.get("score_sum")
                if (
                    not isinstance(score, (int, float))
                    or not math.isfinite(score)
                    or not 0 <= score <= episodes
                ):
                    raise ValueError("task score sum must be finite and within its episode count")
                target["score_sum"] += score
            elif "score_sum" in row:
                raise ValueError("shards disagree on whether task scores are present")
            if not target.get("task_description") and row.get("task_description"):
                target["task_description"] = row["task_description"]
    rows = []
    for task_key in layout:
        row = merged[task_key]
        row["success_rate"] = row["successes"] / row["episodes"] if row["episodes"] else 0.0
        if "score_sum" in row:
            row["mean_score"] = row["score_sum"] / row["episodes"] if row["episodes"] else 0.0
        rows.append(row)
    official: dict[str, Any] = {"tasks": rows}
    if has_runtime_metrics:
        wait = sum(p["runtime_metrics"]["inference_wait_s"] for p in partials)
        elapsed = sum(p["runtime_metrics"]["episode_elapsed_s"] for p in partials)
        official["runtime_metrics"] = {
            "inference_wait_s": wait,
            "episode_elapsed_s": elapsed,
            "inference_wait_ratio": wait / max(elapsed, 1e-9),
        }
        # LIBERO Workers' reset-history alignment cost.
        for name in ("replayed_resets", "reset_replay_s", "restored_reset_histories"):
            if all(name in p["runtime_metrics"] for p in partials):
                official["runtime_metrics"][name] = sum(p["runtime_metrics"][name] for p in partials)
    return official


def _validate_partial_counts(benchmark: str, shard: Mapping[str, Any]) -> None:
    partial = shard["official_result"]
    if benchmark == "maniskill":
        validate_task_results(partial)
        _validate_maniskill_profiles(partial, shard["benchmark"], require_complete=False)
        _validate_maniskill_counts(partial, shard["result"])
        return
    if benchmark == "calvin":
        lengths = partial["sequence_success_lengths_by_index"].values()
        episodes, successes = len(lengths), sum(length == 5 for length in lengths)
    elif benchmark == "roboinf":
        expected_cases, parsed = _roboinf_partial_counts(partial)
        if expected_cases != shard_metadata(shard)["full_total_records"]:
            raise ValueError("RoboInF shard expected_cases disagrees with full_total_records")
        episodes = sum(values[0] for values in parsed.values())
        successes = sum(values[1] for values in parsed.values())
    elif benchmark == "libero_max":
        _track, expected_cases, _formal_target, parsed = _libero_max_partial_counts(partial)
        if expected_cases != shard_metadata(shard)["full_total_records"]:
            raise ValueError("LIBERO-Max shard expected_cases disagrees with full_total_records")
        episodes = sum(values[0] for values in parsed.values())
        successes = sum(values[2] for values in parsed.values())
    else:
        rows = partial["tasks"].values() if benchmark == "metaworld" else partial["tasks"]
        episodes = sum(row["episodes"] for row in rows)
        successes = sum(row["successes"] for row in rows)
    standard = shard["result"]
    if (episodes, successes) != (standard["episodes"], standard["successes"]):
        raise ValueError(f"shard {shard_metadata(shard)['index']} official counts disagree with its records")


def _validate_official_counts(
    benchmark: str, official: Mapping[str, Any], standard: Mapping[str, Any]
) -> None:
    if benchmark == "maniskill":
        validate_task_results(official)
        _validate_maniskill_counts(official, standard)
        return
    if benchmark == "roboinf":
        rows = official["tasks"].values()
        episodes = sum(row["cases"] for row in rows)
        tr_total = sum(row["TR"] * row["cases"] for row in rows)
        if episodes != standard["episodes"] or not math.isclose(
            tr_total, standard["successes"], rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("official result counts disagree with terminal record counts")
        return
    if benchmark == "libero_max":
        if (
            official.get("cases") != standard["episodes"]
            or official.get("dynamic_success") != standard["successes"]
        ):
            raise ValueError("LIBERO-Max official result counts disagree with terminal record counts")
        return
    if benchmark == "calvin":
        episodes = official["num_sequences"]
        successes = sum(length == 5 for length in official["sequence_success_lengths"])
    else:
        success_key = "success_count" if benchmark == "metaworld" else "successes"
        episodes = sum(row["episodes"] for row in official["tasks"])
        successes = sum(row[success_key] for row in official["tasks"])
    if episodes != standard["episodes"] or successes != standard["successes"]:
        raise ValueError("official result counts disagree with terminal record counts")


def _validate_maniskill_counts(official: Mapping[str, Any], standard: Mapping[str, Any]) -> None:
    overall = official["overall"]
    scored = overall["success_evaluated_episodes"]
    returned = overall["return_evaluated_episodes"]
    successes = overall["successes"] or 0
    expected = {
        "episodes": overall["episodes"], "total_episodes": overall["episodes"],
        "successes": successes, "failures": scored - successes,
        "total_steps": sum(row["actual_steps"] for row in official["tasks"]),
    }
    if returned or "return_evaluated_episodes" in standard:
        expected.update(success_evaluated_episodes=scored, return_evaluated_episodes=returned)
    rate, official_rate = standard.get("success_rate"), overall["success_rate"]
    if any(standard.get(key) != value for key, value in expected.items()) or (
        (rate is None) != (official_rate is None)
        or (rate is not None and not math.isclose(rate, official_rate, rel_tol=1e-12, abs_tol=1e-12))
    ):
        raise ValueError("ManiSkill standard and official scoring counts disagree")


def _validate_maniskill_profiles(
    official: Mapping[str, Any], identity: Mapping[str, Any], *, require_complete: bool,
) -> None:
    """Result-only checks validate declared counts, not actual episode ownership."""
    profiles = identity.get("profile_config")
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("ManiSkill shards must retain their frozen profile configurations")
    ids = [profile["profile_id"] for profile in profiles]
    if len(ids) != len(set(ids)) or ids != identity.get("profiles"):
        raise ValueError("ManiSkill shard profile identities are inconsistent")
    if [row["profile_id"] for row in official["tasks"]] != ids:
        raise ValueError("ManiSkill result does not cover its declared profile table")
    counts = identity.get("episodes_by_profile", {})
    seeds = identity.get("episode_seeds", {})
    for row, profile in zip(official["tasks"], profiles, strict=True):
        profile_id = profile["profile_id"]
        expected = require_count(counts.get(profile_id), "ManiSkill profile episodes", minimum=1)
        if (profile.get("seeds") != seeds.get(profile_id)
                or not isinstance(seeds.get(profile_id), list)
                or len(seeds[profile_id]) != expected
                or row["task_id"] != profile["task_id"]
                or row["success_metric"] != profile["success_metric"]):
            raise ValueError("ManiSkill row identity differs from the frozen profile protocol")
        if row["episodes"] > expected or (require_complete and row["episodes"] != expected):
            raise ValueError("ManiSkill profile episode coverage is incomplete or excessive")
        horizon = profile.get("diagnostic_step_limit", profile["max_episode_steps"])
        require_count(horizon, "ManiSkill horizon", minimum=1)
        if row["actual_steps"] != row["episodes"] * horizon:
            raise ValueError("ManiSkill profile steps disagree with the frozen horizon")
    if sum(counts.values()) != identity.get("expected_records"):
        raise ValueError("ManiSkill full workload count disagrees with its profile counts")


def _shard_summary(shard: Mapping[str, Any]) -> dict[str, Any]:
    result = shard["result"]
    summary: dict[str, Any] = {
        "index": shard_metadata(shard)["index"],
        "records": result["episodes"],
        "successes": result["successes"],
        "autotune": shard.get("autotune"),
    }
    for key in _SHARD_RATE_KEYS:
        if key in result:
            summary[key] = result[key]
    if "resources" in shard:
        summary["resources"] = shard["resources"]
    return summary


__all__ = ["merge_shard_results"]
