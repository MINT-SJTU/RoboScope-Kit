# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Compare complete 11-suite VLA-Arena Kit results against upstream native JSON outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

EXPECTED_SUITES = (
    "distractor_dynamic_distractors",
    "distractor_static_distractors",
    "extrapolation_preposition_combinations",
    "extrapolation_task_workflows",
    "extrapolation_unseen_objects",
    "long_horizon",
    "safety_cautious_grasp",
    "safety_dynamic_obstacles",
    "safety_hazard_avoidance",
    "safety_state_preservation",
    "safety_static_obstacles",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compare_runs(kit_root: Path, native_level_paths: dict[str, Path]) -> dict[str, Any]:
    native_cells: dict[tuple[str, str], dict[str, Any]] = {}
    for level_idx, level_key in enumerate(("L0", "L1", "L2")):
        data = _read_json(native_level_paths[level_key])
        seen_suites: set[str] = set()
        for task_row in data.get("tasks", []):
            suite = str(task_row["name"])
            if suite in seen_suites:
                raise ValueError(f"Duplicate native suite {suite} in {level_key}")
            seen_suites.add(suite)
            native_cells[(suite, level_key)] = {
                "episodes": int(task_row["numEpisodes"]),
                "successes": int(task_row["numSuccesses"]),
                "success_rate": float(task_row["data"]["sr"][level_idx]),
                "mean_cost": float(task_row["data"]["cc"][level_idx]),
            }
        if seen_suites != set(EXPECTED_SUITES):
            missing = sorted(set(EXPECTED_SUITES) - seen_suites)
            extra = sorted(seen_suites - set(EXPECTED_SUITES))
            raise ValueError(f"Incomplete native {level_key}: missing={missing}, extra={extra}")

    rows: list[dict[str, Any]] = []
    kit_pooled_succ = 0
    kit_pooled_eps = 0
    kit_pooled_safe = 0
    nat_pooled_succ = 0
    nat_pooled_eps = 0
    kit_suite_macros: list[float] = []
    nat_suite_macros: list[float] = []
    kit_safe_macros: list[float] = []

    for suite in EXPECTED_SUITES:
        res_path = kit_root / suite / "result.json"
        if not res_path.is_file():
            raise FileNotFoundError(f"Missing Kit suite result: {res_path}")
        kr = _read_json(res_path)
        levels = (kr.get("official_result") or {}).get("levels") or {}
        if set(levels.keys()) != {"L0", "L1", "L2"}:
            raise ValueError(f"Incomplete Kit levels in {suite}: {sorted(levels.keys())}")
        k_l_rates, n_l_rates, k_s_rates = [], [], []
        for level_key in ("L0", "L1", "L2"):
            kl = levels[level_key]
            nl = native_cells[(suite, level_key)]
            k_eps = int(kl["episodes"])
            if k_eps != nl["episodes"]:
                raise ValueError(
                    f"Episode count mismatch for {suite}/{level_key}: kit={k_eps} != native={nl['episodes']}"
                )
            k_sr = float(kl["success_rate"])
            n_sr = float(nl["success_rate"])
            k_ssr = float(kl["safe_success_rate"])
            kit_pooled_succ += int(kl["successes"])
            kit_pooled_eps += k_eps
            kit_pooled_safe += int(kl["safe_successes"])
            nat_pooled_succ += nl["successes"]
            nat_pooled_eps += nl["episodes"]
            k_l_rates.append(k_sr)
            n_l_rates.append(n_sr)
            k_s_rates.append(k_ssr)
            rows.append(
                {
                    "suite": suite,
                    "level": level_key,
                    "episodes": k_eps,
                    "kit_sr": k_sr,
                    "native_sr": n_sr,
                    "diff_pp": round((k_sr - n_sr) * 100.0, 4),
                    "kit_safe_sr": k_ssr,
                    "kit_mean_cost": float(kl["mean_cost"]),
                    "native_mean_cost": nl["mean_cost"],
                }
            )
        kit_suite_macros.append(sum(k_l_rates) / 3.0)
        nat_suite_macros.append(sum(n_l_rates) / 3.0)
        kit_safe_macros.append(sum(k_s_rates) / 3.0)

    k_vec = [r["kit_sr"] * 100.0 for r in rows]
    n_vec = [r["native_sr"] * 100.0 for r in rows]
    mk = sum(k_vec) / len(k_vec)
    mn = sum(n_vec) / len(n_vec)
    cov = sum((a - mk) * (b - mn) for a, b in zip(k_vec, n_vec))
    vk = math.sqrt(sum((a - mk) ** 2 for a in k_vec))
    vn = math.sqrt(sum((b - mn) ** 2 for b in n_vec))
    pearson_r = cov / (vk * vn) if vk > 0 and vn > 0 else float("nan")
    mad_pp = sum(abs(a - b) for a, b in zip(k_vec, n_vec)) / len(k_vec)
    exact_cells = sum(1 for a, b in zip(k_vec, n_vec) if abs(a - b) < 1e-6)
    within_2pp = sum(1 for a, b in zip(k_vec, n_vec) if abs(a - b) <= 2.0 + 1e-6)

    return {
        "episodes": kit_pooled_eps,
        "kit_pooled_successes": kit_pooled_succ,
        "kit_pooled_sr_pct": round(100.0 * kit_pooled_succ / kit_pooled_eps, 2),
        "native_pooled_successes": nat_pooled_succ,
        "native_pooled_sr_pct": round(100.0 * nat_pooled_succ / nat_pooled_eps, 2),
        "kit_suite_macro_pct": round(100.0 * sum(kit_suite_macros) / len(kit_suite_macros), 2),
        "native_suite_macro_pct": round(100.0 * sum(nat_suite_macros) / len(nat_suite_macros), 2),
        "kit_pooled_safe_sr_pct": round(100.0 * kit_pooled_safe / kit_pooled_eps, 2),
        "kit_suite_macro_safe_sr_pct": round(100.0 * sum(kit_safe_macros) / len(kit_safe_macros), 2),
        "cells_33": {
            "pearson_r": round(pearson_r, 5),
            "mad_pp": round(mad_pp, 2),
            "exact_match": exact_cells,
            "within_2pp": within_2pp,
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit-dir", type=Path, required=True, help="Directory with 11 suite subdirectories")
    parser.add_argument("--native-l0", type=Path, required=True, help="Native Level 0 results JSON")
    parser.add_argument("--native-l1", type=Path, required=True, help="Native Level 1 results JSON")
    parser.add_argument("--native-l2", type=Path, required=True, help="Native Level 2 results JSON")
    parser.add_argument("--output", type=Path, required=True, help="Output comparison JSON path")
    args = parser.parse_args()

    report = compare_runs(
        args.kit_dir,
        {"L0": args.native_l0, "L1": args.native_l1, "L2": args.native_l2},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "rows"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
