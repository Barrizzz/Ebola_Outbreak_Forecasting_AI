# What this file is for -------------------------------------------------------
# Train and test the negative binomial forecaster under every network topology,
# and print which one lets us forecast best. A supporting experiment for RQ1
# (RQ2 is scripts/evaluate_corrections.py).
#
# Run it like this:
#
#   python -m scripts.evaluate_forecaster
#   python -m scripts.evaluate_forecaster --seed 0 1 2 --topology direct relay sms
#   python -m scripts.evaluate_forecaster --scenario scenarios/ituri_phone_only.json
#
# Every topology runs on the same seeds, so they all face exactly the same
# outages. The only thing that changes between them is HOW the data travelled.

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import pandas as pd

from outbreak.experiment.train_test import SplitConfig, paired_vs, run_split
from outbreak.metrics import mean_with_ci
from outbreak.scenario import load_scenario
from outbreak.sim.world import TOPOLOGIES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and test the forecaster under each network topology.")
    parser.add_argument("--scenario", type=Path, nargs="+", default=[Path("scenarios/baseline.json")])
    parser.add_argument("--topology", nargs="+", choices=sorted(TOPOLOGIES), default=sorted(TOPOLOGIES))
    parser.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--train-fraction", type=float, default=0.7, help="share of the calendar used for training")
    parser.add_argument("--window-days", type=int, default=28, help="recent days each zone is fitted on")
    parser.add_argument("--horizon-weeks", type=int, default=4)
    parser.add_argument("--data", type=Path, help="outbreak CSV; overrides the scenario's")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--save-forecasts", action="store_true", help="also write every single forecast row (large)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/train_test"))
    args = parser.parse_args(argv)

    scenarios = []
    for path in args.scenario:
        scenario = load_scenario(path)
        if args.data is not None:
            scenario = replace(scenario, data_path=args.data)
        scenarios.append(scenario)

    configs = [
        SplitConfig(
            scenario=scenario,
            topology=topology,
            seed=seed,
            train_fraction=args.train_fraction,
            window_days=args.window_days,
            horizon_weeks=args.horizon_weeks,
        )
        for scenario, seed, topology in product(scenarios, args.seed, args.topology)
    ]

    keep_forecasts = args.save_forecasts
    if args.workers > 1 and len(configs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(configs))) as pool:
            outputs = list(pool.map(_run_one, configs, [keep_forecasts] * len(configs)))
    else:
        outputs = [_run_one(config, keep_forecasts) for config in configs]

    scores = pd.concat([output["scores"] for output in outputs], ignore_index=True)
    periods = pd.concat([output["periods"] for output in outputs], ignore_index=True)
    # Average over seeds, with a 95% interval so we can see if a gap is real.
    summary = mean_with_ci(
        scores,
        ["scenario", "topology", "split", "model", "week"],
        ["mae", "wis", "crps", "wis_skill", "mae_skill", "mean_data_age"],
    )

    # Compare topologies seed by seed, which is far more sensitive than comparing
    # their averages, because every topology met the very same outages.
    reference = "ideal" if "ideal" in args.topology else sorted(args.topology)[0]
    paired = pd.concat(
        [
            paired_vs(
                scores[
                    (scores["scenario"] == scenario.name)
                    & (scores["split"] == "test")
                    & (scores["week"] == 1)
                    & (scores["model"] == "negbin_rolling")
                ],
                reference=reference,
            ).assign(scenario=scenario.name)
            for scenario in scenarios
        ],
        ignore_index=True,
    ) if len(args.topology) > 1 else pd.DataFrame()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output_dir / "scores.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    periods.to_csv(args.output_dir / "periods.csv", index=False)
    if not paired.empty:
        paired.to_csv(args.output_dir / "paired.csv", index=False)
    if keep_forecasts:
        pd.concat([output["forecasts"] for output in outputs], ignore_index=True).to_csv(
            args.output_dir / "forecasts.csv", index=False
        )

    _report(summary, periods, paired, scenarios, args)
    print(f"\nSaved to {args.output_dir}")


# Run one topology on one seed. Only small tables cross between processes.
def _run_one(config: SplitConfig, keep_forecasts: bool) -> dict:
    result = run_split(config)
    keys = {"scenario": config.scenario.name, "topology": config.topology, "seed": config.seed}
    return {
        "scores": result.scores,
        "periods": result.periods.assign(**keys, train_end=result.train_end.date()),
        "forecasts": result.forecasts if keep_forecasts else None,
    }


def _report(summary: pd.DataFrame, periods: pd.DataFrame, paired: pd.DataFrame, scenarios: list, args) -> None:
    pd.set_option("display.width", 200)
    seeds = f"{len(args.seed)} seed{'s' if len(args.seed) > 1 else ''}"

    for scenario in scenarios:
        here = summary[summary["scenario"] == scenario.name]
        print(f"\n{'=' * 78}\nSCENARIO: {scenario.name}\n{'=' * 78}")
        if scenario.description:
            print(scenario.description)

        print("\nTHE SPLIT (same for every topology; the forecaster never sees the test period)")
        columns = ["topology", "split", "first_day", "last_day", "days", "true_cases", "origins", "zero_target_share"]
        shown = periods[periods["scenario"] == scenario.name].drop_duplicates(["topology", "split"])
        print(shown[columns].round(3).to_string(index=False))

        print(f"\nTEST SCORES, 1 WEEK AHEAD, mean over {seeds} (lower is better)")
        test_week1 = here[(here["split"] == "test") & (here["week"] == 1)]
        print("WIS")
        print(test_week1.pivot(index="model", columns="topology", values="wis").round(3).to_string())
        print("\nMAE")
        print(test_week1.pivot(index="model", columns="topology", values="mae").round(3).to_string())
        print("\nWIS skill vs predicting zero (higher is better, 0 = no better than zero)")
        print(test_week1.pivot(index="model", columns="topology", values="wis_skill").round(3).to_string())

        print("\nTRAIN vs TEST skill for negbin_rolling, 1 week ahead")
        print("(how much better than predicting zero, on the same days. 0 = no better.")
        print(" Raw scores cannot be compared across the two periods, but skill can.)")
        gap = here[(here["model"] == "negbin_rolling") & (here["week"] == 1)]
        print(gap.pivot(index="topology", columns="split", values="wis_skill").round(3).to_string())

        print("\nWIS BY WEEK AHEAD, test split, negbin_rolling")
        by_week = here[(here["split"] == "test") & (here["model"] == "negbin_rolling")]
        print(by_week.pivot(index="topology", columns="week", values="wis").add_prefix("week_").round(3).to_string())

        print("\nMEAN DATA AGE in days (how stale the office's picture was)")
        age = here[(here["model"] == "negbin_rolling") & (here["week"] == 1)]
        print(age.pivot(index="topology", columns="split", values="mean_data_age").round(2).to_string())

        if not paired.empty:
            print("\nDOES THE TOPOLOGY REALLY MATTER? (test, 1 week ahead, negbin_rolling)")
            print("Each topology met the SAME outages on each seed, so we line the seeds up")
            print("and take the difference. Positive = worse than the reference.")
            print("beyond_noise is True when the gap is larger than its own 95% interval.")
            here_paired = paired[paired["scenario"] == scenario.name]
            print(here_paired[["topology", "vs", "seeds", "wis_difference", "ci95", "beyond_noise"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
