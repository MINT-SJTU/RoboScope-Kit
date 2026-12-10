"""Run frozen cases through the Kit or released native CLI without rewriting release tables."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", choices=("kit", "native"))
    parser.add_argument("--round", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--task", help="Optional one-task scheduling shard")
    args, rest = parser.parse_known_args()
    sample = json.loads(Path(__file__).with_name("review-sample-v1.json").read_bytes())
    selected = sample["rounds"][args.round - 1]
    if args.task:
        selected = {args.task: selected[args.task]}
    if rest[:1] == ["--"]:
        rest = rest[1:]

    def pick(rows):
        by_case = {r["case_id"]: r for r in rows}
        if len(by_case) != 861:
            raise ValueError("Expected the complete released case table")
        picked = [by_case[c] for c in selected.values()]
        if [r["task"] for r in picked] != list(selected):
            raise ValueError("Frozen case/task mismatch")
        return picked

    if args.path == "native":
        from roboinf_benchmark import cli

        load_suite = cli.load_suite

        def suite(*args, **kwargs):
            scenes, cases = load_suite(*args, **kwargs)
            return scenes, {r["case_id"]: r for r in pick(cases.values())}

        with patch.object(cli, "load_suite", suite):
            return cli.main(["run", *rest])
    from roboscope_kit.runtime.benchmark.cli import main as kit_main
    from roboscope_kit.runtime.benchmarks.roboinf import factory

    load_cases = factory.cases
    with patch.object(factory, "cases", lambda manifest: pick(load_cases(manifest))):
        return kit_main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
