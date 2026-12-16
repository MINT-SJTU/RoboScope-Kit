"""Pair Kit LIBERO-Pro2.0 episodes with the upstream evaluator's, episode by episode.

Inputs are Kit run directories (``roboscope eval libero_pro_2 ... --trace``, one per suite) and native
exports (``run_grouped_eval.py export`` directories) with the step traces ``native_adapter.py`` writes.
An episode is identified by (suite, base task, case, seed); the initial state must be the protocol's.
Every expected episode must appear exactly once on both sides, or the comparison fails.

    python compare_native.py --kit-run runs/kit/libero_10 ... --native-export runs/native/export \
        --native-trace runs/native/trace --output comparison/

Writes ``comparison.json`` (per-instance success counts, paired disagreements, steps and the first
observation or action divergence of every episode whose trace differs) and prints a summary table.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path
from typing import Any

from roboscope_kit.runtime.benchmarks.libero_pro_2.protocol import (
    EPISODES_PER_INSTANCE,
    INIT_STATE_ID,
    SUITES,
    episode_seed,
    suite_instances,
)

Key = tuple[str, int, str, int]


def kit_episodes(run_dirs: list[Path]) -> dict[Key, dict[str, Any]]:
    episodes: dict[Key, dict[str, Any]] = {}
    for run_dir in run_dirs:
        suite = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))["benchmark"]["suite"]
        for path in sorted((run_dir / "queue" / "completed").glob("item-*.json")):
            for record in json.loads(path.read_text(encoding="utf-8"))["records"]:
                meta = record["metadata"]
                if int(meta["init_state_id"]) != INIT_STATE_ID:
                    raise SystemExit(
                        f"Kit record {record['record_id']} starts from initial state {meta['init_state_id']}"
                    )
                key = (
                    suite,
                    int(meta["task_id"]),
                    str(meta["case_id"]),
                    int(meta["seed"]),
                )
                if key in episodes:
                    raise SystemExit(f"duplicate Kit episode {key}")
                trace_path = run_dir / "trace" / f"{record['record_id']}.json"
                trace = (
                    json.loads(trace_path.read_text(encoding="utf-8"))["trace"]
                    if trace_path.exists()
                    else None
                )
                episodes[key] = {
                    "success": bool(record["success"]),
                    "steps": int(record["steps"]),
                    "trace": trace,
                }
    return episodes


def native_episodes(export_dirs: list[Path], trace_dirs: list[Path]) -> dict[Key, dict[str, Any]]:
    traces: dict[Key, list[dict[str, Any]]] = {}
    for trace_dir in trace_dirs:
        for path in trace_dir.glob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            key = (
                payload["suite"],
                int(payload["task_id"]),
                payload["case_id"],
                int(payload["seed"]),
            )
            traces[key] = payload["trace"]
    episodes: dict[Key, dict[str, Any]] = {}
    for export_dir in export_dirs:
        for line in (export_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            spec, result = item["spec"], item.get("result") or {}
            if item.get("status") != "completed":
                raise SystemExit(
                    f"native episode {item.get('job_id')} is {item.get('status')}, not completed"
                )
            if int(spec["init_state_id"]) != INIT_STATE_ID:
                raise SystemExit(
                    f"native episode {item.get('job_id')} starts from initial state {spec['init_state_id']}"
                )
            case = str(spec.get("variant", "base")).upper()
            key = (spec["suite"], int(spec["task_id"]), case, int(spec["seed"]))
            if key in episodes:
                raise SystemExit(f"duplicate native episode {key}")
            episodes[key] = {
                "success": bool(result["success"]),
                "steps": int(result["step_count"]),
                "trace": traces.get(key),
            }
    return episodes


def first_divergence(
    kit: list[dict[str, Any]] | None, native: list[dict[str, Any]] | None
) -> dict[str, Any] | None:
    if kit is None or native is None:
        return {"step": None, "field": "trace missing"}
    for kit_step, native_step in zip(kit, native, strict=False):
        for field in ("state", "images", "instruction", "action"):
            if kit_step[field] != native_step[field]:
                detail: dict[str, Any] = {"step": kit_step["step"], "field": field}
                if field in ("state", "action"):
                    detail["max_abs_difference"] = max(
                        abs(a - b) for a, b in zip(kit_step[field], native_step[field], strict=True)
                    )
                return detail
    if len(kit) != len(native):
        return {"step": min(len(kit), len(native)), "field": "length"}
    return None


# The perturbation categories of the LIBERO-Pro2.0 paper's Tables 1 (static) and 2 (runtime).
PAPER_CATEGORIES = {
    "static": {
        "Cond.": ("S01", "S02", "S03", "S04", "S05", "S07", "S08", "S09"),
        "Env.": ("S06", "S10", "S11", "S12", "S13", "S14", "S22"),
        "Obs.": ("S15", "S16", "S19"),
        "Exec.": ("S20",),
        "Robot": ("S17", "S18"),
        "Lang.": ("S21",),
    },
    "runtime": {
        "Cond.": ("D01", "D02", "D03", "D04", "D05", "D06"),
        "Env.": ("D07", "D08", "D09"),
        "Obs.": ("D10", "D11", "D12", "D13"),
        "Exec.": ("D14", "D15", "D16"),
        "Robot": ("D17", "D18", "D19"),
        "Lang.": ("D20",),
    },
}


def paper_table(instances: list[dict[str, Any]], field: str) -> dict[str, Any]:
    """Success in the paper's aggregation: the mean rate of suite-perturbation entries, in percent.

    An entry pools a perturbation's episodes over the suite's two held-out tasks; a category and Avg.
    average entries, Base averages the four suites' BASE entries.
    """
    entries: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in instances:
        entry = entries[(row["suite"], row["case_id"])]
        entry[0] += row[field]
        entry[1] += row["episodes"]
    rate = {key: successes / episodes for key, (successes, episodes) in entries.items()}

    def mean(cases: tuple[str, ...]) -> float:
        values = [value for (_suite, case), value in rate.items() if case in cases]
        return round(100 * sum(values) / len(values), 1)

    table: dict[str, Any] = {"Base": mean(("BASE",))}
    for profile, categories in PAPER_CATEGORIES.items():
        table[profile] = {name: mean(cases) for name, cases in categories.items()}
        table[profile]["Avg."] = mean(tuple(case for cases in categories.values() for case in cases))
    return table


def mcnemar_p(kit_only: int, native_only: int) -> float:
    """Two-sided exact McNemar p-value for the paired outcomes that differ."""
    discordant = kit_only + native_only
    if discordant == 0:
        return 1.0
    tail = sum(comb(discordant, k) for k in range(min(kit_only, native_only) + 1)) / 2**discordant
    return min(1.0, 2 * tail)


def compare(
    kit: dict[Key, dict[str, Any]],
    native: dict[Key, dict[str, Any]],
    suites: list[str],
    episodes: int,
    tasks: set[str] | None = None,
) -> dict[str, Any]:
    expected = {
        (suite, instance.task_id, instance.case_id, episode_seed(index))
        for suite in suites
        for instance in suite_instances(suite)
        if tasks is None or instance.key in tasks
        for index in range(episodes)
    }
    for name, side in (("Kit", kit), ("native", native)):
        missing, unknown = expected - side.keys(), side.keys() - expected
        if missing or unknown:
            raise SystemExit(
                f"{name} coverage is incomplete: {len(missing)} missing (e.g. {sorted(missing)[:3]}), "
                f"{len(unknown)} unknown (e.g. {sorted(unknown)[:3]})"
            )
    rows: dict[tuple[str, int, str], dict[str, Any]] = defaultdict(
        lambda: {
            "episodes": 0,
            "kit_successes": 0,
            "native_successes": 0,
            "disagreements": 0,
            "kit_only": 0,
            "identical_traces": 0,
            "kit_steps": 0,
            "native_steps": 0,
        }
    )
    divergences = []
    for key in sorted(expected):
        suite, task_id, case, seed = key
        row = rows[(suite, task_id, case)]
        left, right = kit[key], native[key]
        row["episodes"] += 1
        row["kit_successes"] += left["success"]
        row["native_successes"] += right["success"]
        row["disagreements"] += left["success"] != right["success"]
        row["kit_only"] += left["success"] and not right["success"]
        row["kit_steps"] += left["steps"]
        row["native_steps"] += right["steps"]
        divergence = first_divergence(left["trace"], right["trace"])
        if divergence is None and left["steps"] == right["steps"]:
            row["identical_traces"] += 1
        else:
            divergences.append(
                {
                    "suite": suite,
                    "task_id": task_id,
                    "case_id": case,
                    "seed": seed,
                    "kit": {"success": left["success"], "steps": left["steps"]},
                    "native": {"success": right["success"], "steps": right["steps"]},
                    "first_divergence": divergence,
                }
            )
    instances = [{"suite": s, "task_id": t, "case_id": c, **row} for (s, t, c), row in sorted(rows.items())]
    fields = (
        "episodes",
        "kit_successes",
        "native_successes",
        "disagreements",
        "kit_only",
        "identical_traces",
    )

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        summary: dict[str, Any] = {field: sum(row[field] for row in rows) for field in fields}
        kit_only = summary["kit_only"]
        summary["mcnemar_p"] = mcnemar_p(kit_only, summary["disagreements"] - kit_only)
        return summary

    totals = summarize(instances)
    totals["suites"] = {
        suite: summarize([row for row in instances if row["suite"] == suite])
        for suite in sorted({row["suite"] for row in instances})
    }
    paper = {side: paper_table(instances, f"{side}_successes") for side in ("kit", "native")}
    return {"totals": totals, "paper_table": paper, "instances": instances, "divergences": divergences}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--kit-run", type=Path, action="append", required=True)
    parser.add_argument("--native-export", type=Path, action="append", required=True)
    parser.add_argument("--native-trace", type=Path, action="append", default=[])
    parser.add_argument(
        "--suite",
        action="append",
        choices=SUITES,
        help="suites to compare (default: all)",
    )
    parser.add_argument(
        "--tasks",
        help="comma-separated instances to compare, such as 5-BASE (default: all)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=EPISODES_PER_INSTANCE,
        help="episodes per instance",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        kit_episodes(args.kit_run),
        native_episodes(args.native_export, args.native_trace),
        args.suite or list(SUITES),
        args.episodes,
        set(args.tasks.split(",")) if args.tasks else None,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    totals = result["totals"]
    print(json.dumps(totals))
    for side, table in result["paper_table"].items():
        print(side, json.dumps(table))
    by_group: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for row in result["instances"]:
        group = "BASE" if row["case_id"] == "BASE" else row["case_id"][0]
        for index, field in enumerate(("episodes", "kit_successes", "native_successes", "disagreements")):
            by_group[f"{row['suite']} {group}"][index] += row[field]
    for name, (count, kit_ok, native_ok, differ) in sorted(by_group.items()):
        print(
            f"{name:20s} {count:5d}  Kit {kit_ok / count:6.1%}  native {native_ok / count:6.1%}  "
            f"paired differences {differ}"
        )


if __name__ == "__main__":
    main()
