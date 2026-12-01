# Compare the sync designs (RQ1): the ideal reference and the four setups
# (direct = star internet only, sms = star + SMS, relay = tree internet only,
# relay_sms = tree + SMS).
# Every design runs under each scenario on the same seeds, so all designs face the
# same network, and is forecast and scored on the same targets.
#
#   python -m scripts.compare_designs --scenario scenarios/baseline.json scenarios/beni_region_dead.json
#   python -m scripts.compare_designs --dead Ituri         # baseline with Ituri cut off
#   python -m scripts.compare_designs --phone-only Beni Oicha

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import pandas as pd

from outbreak.config import DESIGNS, DesignConfig
from outbreak.experiment.compare import (
    event_scores,
    mean_with_ci,
    outbreak_series,
    run_design,
    run_scores,
    week_scores,
    zero_baseline_scores,
)
from outbreak.forecast.ar import METHODS
from outbreak.metrics import ZERO_BASELINE, paired_differences
from outbreak.scenario import load_scenario

HEADLINE = [
    "aoi_mean",
    "mae",
    "wis",
    "false_decline_rate",
    "detection_delay_mean",
    "detected_within_7_days",
    "missed_rises",
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare sync designs under the same network scenarios.")
    parser.add_argument("--scenario", type=Path, nargs="+", default=[Path("scenarios/baseline.json")], help="scenario JSON files")
    parser.add_argument("--dead", nargs="+", default=[], metavar="TARGET", help="zones, provinces or areas with no connection at all")
    parser.add_argument("--phone-only", nargs="+", default=[], metavar="TARGET", help="zones, provinces or areas with phone signal but no internet")
    parser.add_argument("--full", nargs="+", default=[], metavar="TARGET", help="zones, provinces or areas with internet every day")
    parser.add_argument("--designs", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    parser.add_argument("--seed", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--data", type=Path, help="outbreak CSV in the HDX health-zone layout; overrides the scenario's")
    parser.add_argument("--forecaster", choices=sorted(METHODS), default="ar", help="forecasting method (default: the AR negative binomial)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/designs"))
    args = parser.parse_args(argv)

    scenarios = []
    for path in args.scenario:
        scenario = load_scenario(path)
        if args.data is not None:
            scenario = replace(scenario, data_path=args.data)
        for preset, targets in [("dead", args.dead), ("phone_only", args.phone_only), ("full", args.full)]:
            scenario = scenario.with_overrides(targets, preset)
        scenarios.append(scenario)

    configs = [
        DesignConfig(design=design, scenario=scenario, seed=seed, forecaster=args.forecaster)
        for scenario, seed, design in product(scenarios, args.seed, args.designs)
    ]
    # Each worker returns only small tables, so the full per-row results never cross processes
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(configs))) as pool:
            outputs = list(pool.map(_run_and_score, configs, [args.seed[0]] * len(configs)))
    else:
        outputs = [_run_and_score(config, args.seed[0]) for config in configs]

    per_run = pd.DataFrame([output["scores"] for output in outputs])
    summary = mean_with_ci(per_run, ["scenario", "design"], HEADLINE + ["crps", "aoi_p90", "rises", "updates", "unsent_cases_end"])
    # Targets do not depend on the design or seed, so one zero baseline per scenario
    zero = pd.DataFrame(
        [{"scenario": output["scores"]["scenario"], "design": ZERO_BASELINE, **output["zero"]} for output in outputs]
    ).drop_duplicates("scenario")
    summary = pd.concat([summary, zero], ignore_index=True)
    summary = summary.sort_values("scenario", kind="stable", key=lambda column: column.map({s.name: i for i, s in enumerate(scenarios)}))
    by_week = mean_with_ci(_rows(outputs, "weeks"), ["scenario", "design", "week"], ["mae", "wis"])
    events = mean_with_ci(_rows(outputs, "events"), ["scenario", "event", "design"], ["aoi_mean", "mae", "false_decline_rate"])
    # Each setup against direct (star, internet only), lined up seed by seed
    reference = "direct" if "direct" in args.designs else args.designs[0]
    paired = pd.concat(
        [paired_differences(per_run, ["scenario"], "design", reference, metric) for metric in HEADLINE],
        ignore_index=True,
    )
    tables = {
        "per_run": per_run,
        "paired": paired,
        "summary": summary,
        "by_week": by_week,
        "events": events,
        "rises": pd.concat([output["rises"] for output in outputs], ignore_index=True),
        "zone_links": pd.concat([output["links"] for output in outputs], ignore_index=True),
        "outbreak_daily": pd.concat([output["series"] for output in outputs if output["series"] is not None], ignore_index=True),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)

    pd.set_option("display.width", 200)
    seeds = f"{len(args.seed)} seed{'s' if len(args.seed) > 1 else ''}"
    for scenario in scenarios:
        print(f"\n=== SCENARIO: {scenario.name} ===")
        if scenario.description:
            print(scenario.description)
        print(f"\nSync designs, 1 week ahead, mean over {seeds} (lower is better except detected_within_7_days)")
        print(summary.loc[summary["scenario"] == scenario.name, ["design", *HEADLINE]].round(3).to_string(index=False))
        print("\nWIS by week ahead")
        weeks = by_week[by_week["scenario"] == scenario.name]
        print(weeks.pivot(index="design", columns="week", values="wis").add_prefix("week_").round(3).to_string())
        scenario_events = events[events["scenario"] == scenario.name] if len(events) else events
        if len(scenario_events):
            print("\nScheduled events (event days plus 14 days after, zones hit)")
            print(scenario_events[["event", "design", "aoi_mean", "mae", "false_decline_rate"]].round(3).to_string(index=False))
        here = paired[(paired["scenario"] == scenario.name) & paired["metric"].isin(["aoi_mean", "wis", "detection_delay_mean"])]
        if len(here):
            print(f"\nEach setup minus {reference}, paired by seed (beyond_noise = gap larger than its 95% interval)")
            print(here[["design", "metric", "difference", "ci95", "beyond_noise"]].round(3).to_string(index=False))
    print(f"\nSaved to {args.output_dir}")


def _rows(outputs: list[dict], key: str) -> pd.DataFrame:
    return pd.DataFrame([row for output in outputs for row in output[key]])


def _run_and_score(config: DesignConfig, series_seed: int) -> dict:
    run = run_design(config)
    keys = {"scenario": config.scenario.name, "design": config.design, "seed": config.seed}
    return {
        "scores": {**keys, **run_scores(run)},
        "zero": zero_baseline_scores(run),
        "weeks": [{**keys, **row} for row in week_scores(run)],
        "events": [{**keys, **row} for row in event_scores(run)],
        "rises": run.rises,
        "links": run.links,
        "series": outbreak_series(run) if config.seed == series_seed else None,
    }


if __name__ == "__main__":
    main()
