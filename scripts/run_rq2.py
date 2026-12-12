"""RQ2: does knowing how old each zone's data is beat the usual fixes for stale data?"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import pandas as pd

from outbreak.config import ForecastConfig
from outbreak.metrics import mean_with_ci, paired_differences
from outbreak.network import prepare_world
from outbreak.scenarios import Scenario, load_scenario
from outbreak.simulate import error_scores, forecast_rows, simulate
from outbreak.sync import SETUPS
from scripts.common import parse_args, run_jobs, write_tables

REFERENCE = "staleness"
CORRECTIONS = [REFERENCE, "no_correction", "drop_recent", "nowcast", "vintage"]
SMS_CORRECTIONS = ["staleness_sms", "sms_fill"]
BENCHMARKS = ["persistence", "always_zero"]
STALE_DAYS = 7


def main(argv: Sequence[str] | None = None) -> None:
    args, config = parse_args("Compare forecasters on stale data (RQ2).", "rq2", argv)
    scenarios = [load_scenario(path) for path in config.scenarios]
    jobs = [
        (*job, config.forecast) for job in product(scenarios, config.setups, args.seeds)
    ]
    scores = pd.concat(run_jobs(run_corrections, jobs, args.workers), ignore_index=True)
    by = ["scenario", "setup", "subset"]
    write_tables(
        {
            "scores": scores,
            "summary": mean_with_ci(
                scores,
                [*by, "week", "method"],
                ["mae", "wis", "false_decline_rate", "rows"],
            ),
            "paired": paired_differences(
                scores[scores["week"] == 1], by, "method", REFERENCE, ["wis", "mae"]
            ),
        },
        args.out,
    )


def run_corrections(
    scenario: Scenario, setup: str, seed: int, config: ForecastConfig
) -> pd.DataFrame:
    """Score every method on one network, on all forecasts and on the stale ones.

    A forecast is stale when the zone's full records are at least STALE_DAYS old.
    """
    methods = CORRECTIONS + (SMS_CORRECTIONS if SETUPS[setup].sms else [])
    trace = simulate(prepare_world(scenario, setup, seed), setup, methods, config)
    rows = []
    for method in [*methods, *BENCHMARKS]:
        forecasts = forecast_rows(trace, method)
        stale = forecasts[forecasts["age_full"] >= STALE_DAYS]
        for subset, part in (("all", forecasts), ("stale", stale)):
            for week, group in part.groupby("week"):
                keys = {
                    "scenario": scenario.name,
                    "setup": setup,
                    "seed": seed,
                    "method": method,
                }
                rows.append(
                    {
                        **keys,
                        "subset": subset,
                        "week": week,
                        "rows": len(group),
                        **error_scores(group),
                    }
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
