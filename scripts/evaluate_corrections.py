# RQ2: the staleness-aware forecaster against the existing ways of correcting
# stale data, on exactly the same networks.
#
#   python -m scripts.evaluate_corrections
#   python -m scripts.evaluate_corrections --scenario scenarios/baseline.json --setup sms --seed 0 1 2
#
# Writes results/corrections/: scores.csv (one row per run), summary.csv (mean
# over seeds with 95% intervals) and paired.csv (each method minus the
# staleness-aware one, seed by seed).

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import pandas as pd

from outbreak.experiment.corrections import RQ2_METHODS, run_corrections
from outbreak.metrics import mean_with_ci, paired_differences
from outbreak.scenario import load_scenario

SETUPS = ("direct", "sms", "relay", "relay_sms")
SCENARIOS = ("scenarios/baseline.json", "scenarios/beni_region_dead.json", "scenarios/ituri_phone_only.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the staleness-aware forecaster with stale-data corrections (RQ2).")
    parser.add_argument("--scenario", type=Path, nargs="+", default=[Path(path) for path in SCENARIOS])
    parser.add_argument("--setup", nargs="+", choices=SETUPS, default=list(SETUPS))
    parser.add_argument("--seed", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--methods", nargs="+", choices=RQ2_METHODS, default=list(RQ2_METHODS))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--output-dir", type=Path, default=Path("results/corrections"))
    args = parser.parse_args(argv)

    scenarios = [load_scenario(path) for path in args.scenario]
    jobs = list(product(scenarios, args.setup, args.seed))
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            tables = list(pool.map(_run, jobs, [args.methods] * len(jobs)))
    else:
        tables = [_run(job, args.methods) for job in jobs]
    scores = pd.concat(tables, ignore_index=True)

    by = ["scenario", "setup", "subset", "week", "method"]
    summary = mean_with_ci(scores, by, ["mae", "wis", "false_decline_rate", "rows", "mean_pred", "mean_true"])
    week1 = scores[scores["week"] == 1]
    paired = pd.concat(
        [
            paired_differences(week1, ["scenario", "setup", "subset"], "method", "staleness", metric)
            for metric in ("wis", "mae")
        ],
        ignore_index=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output_dir / "scores.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    paired.to_csv(args.output_dir / "paired.csv", index=False)

    pd.set_option("display.width", 220)
    for scenario in scenarios:
        here = summary[(summary["scenario"] == scenario.name) & (summary["week"] == 1)]
        print(f"\n{'=' * 78}\nRQ2, SCENARIO: {scenario.name}, 1 week ahead, mean over {len(args.seed)} seeds\n{'=' * 78}")
        for subset in ("all", "stale"):
            part = here[here["subset"] == subset]
            print(f"\nWIS, {subset} forecasts (lower is better)" + ("  [zones whose full records were >= 7 days old]" if subset == "stale" else ""))
            print(part.pivot(index="method", columns="setup", values="wis").round(3).to_string())
        print("\nMAE, all forecasts")
        print(here[here["subset"] == "all"].pivot(index="method", columns="setup", values="mae").round(3).to_string())
        diff = paired[(paired["scenario"] == scenario.name) & (paired["metric"] == "wis")]
        print("\nEach method's WIS minus the staleness-aware one, paired by seed (positive = staleness-aware is better)")
        print(diff.pivot_table(index="method", columns=["subset", "setup"], values="difference").round(3).to_string())
    print(f"\nSaved to {args.output_dir}")


def _run(job, methods) -> pd.DataFrame:
    scenario, setup, seed = job
    return run_corrections(scenario, setup, seed, methods)


if __name__ == "__main__":
    main()
