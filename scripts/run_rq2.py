"""RQ2 (Table III): does knowing how old each zone's data is beat the usual fixes for stale data?

Scores are one week ahead, on all forecasts and on the stale ones.
"""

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
from scripts.common import WEEKS, parse_args, run_jobs, write_tables

# Each is compared with every other method, paired by seed
REFERENCES = ["staleness", "staleness_sms"]
CORRECTIONS = ["staleness", "no_correction", "drop_recent", "nowcast", "vintage"]
SMS_CORRECTIONS = ["staleness_sms", "sms_fill"]
STALE_DAYS = 7
ERRORS = ["mae", "wis", "false_decline_rate"]
METRICS = [*ERRORS, "rows"]  # rows: how many forecasts were scored


def main(argv: Sequence[str] | None = None) -> None:
    args, config = parse_args(__doc__, "rq2", argv)
    scenarios = [load_scenario(path) for path in config.rq2_scenarios]
    jobs = [
        (*job, config.forecast) for job in product(scenarios, config.setups, args.seeds)
    ]
    runs = pd.concat(run_jobs(run_corrections, jobs, args.workers), ignore_index=True)
    by = ["scenario", "setup", "subset"]
    summary = mean_with_ci(runs, [*by, "method"], METRICS)
    paired = pd.concat(
        [paired_differences(runs, by, "method", name, ERRORS) for name in REFERENCES],
        ignore_index=True,
    )
    write_tables({"runs": runs, "summary": summary, "paired": paired}, args.out)


def run_corrections(
    scenario: Scenario, setup: str, seed: int, config: ForecastConfig
) -> pd.DataFrame:
    """Score every method one week ahead, on all forecasts and on the stale ones.

    A forecast is stale when the zone's full records are at least STALE_DAYS old.
    """
    methods = CORRECTIONS + (SMS_CORRECTIONS if SETUPS[setup].sms else [])
    world = prepare_world(scenario, setup, seed)
    trace = simulate(world, setup, methods, config, weeks=WEEKS)
    keys = {"scenario": scenario.name, "setup": setup, "seed": seed}
    rows = []
    for method in methods:
        forecasts = forecast_rows(trace, method)
        week1 = forecasts[forecasts["week"] == 1]
        stale = week1[week1["age_full"] >= STALE_DAYS]
        for subset, part in (("all", week1), ("stale", stale)):
            if part.empty:
                continue
            rows.append(
                {
                    **keys,
                    "method": method,
                    "subset": subset,
                    "rows": len(part),
                    **error_scores(part),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
