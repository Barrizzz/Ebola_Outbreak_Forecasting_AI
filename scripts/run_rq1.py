"""RQ1 (Table II): how the sync setups compare on data age, forecast error and detection.

Also runs the lost-texts variants, which only the setups with SMS take part in.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import pandas as pd

from outbreak.config import ForecastConfig
from outbreak.network import prepare_world
from outbreak.scenarios import Scenario, load_scenario
from outbreak.simulate import (
    ZONE_METRICS,
    error_scores,
    forecast_rows,
    network_scores,
    simulate,
    zone_scores,
)
from scripts.common import (
    WEEKS,
    compare,
    parse_args,
    run_jobs,
    setups_for,
    write_tables,
    zone_means,
)

METHOD = "ar"  # full records, and SMS counts where a setup has them
REFERENCE = "direct"
METRICS = [
    "aoi_mean",
    "aoi_worst_zone",
    "mae",
    "wis",
    "false_decline_rate",
    "detection_delay_capped",
    "detected_within_7_days",
    "missed_rises",
    "rises",
]


def main(argv: Sequence[str] | None = None) -> None:
    args, config = parse_args(__doc__, "rq1", argv)
    jobs = [
        (scenario, setup, seed, config.forecast)
        for scenario in map(load_scenario, config.rq1_scenarios)
        for seed, setup in product(
            args.seeds, setups_for(scenario, ["ideal", *config.setups])
        )
    ]
    outputs = run_jobs(run_setup, jobs, args.workers)
    runs = pd.DataFrame([scores for scores, _ in outputs])
    summary, paired = compare(runs, ["scenario"], "setup", [REFERENCE], METRICS)
    zones = pd.concat([zones for _, zones in outputs], ignore_index=True)
    zones = zone_means(zones, ["scenario", "setup", "province"], ZONE_METRICS)
    tables = {"runs": runs, "summary": summary, "paired": paired, "zones": zones}
    write_tables(tables, args.out)


def run_setup(
    scenario: Scenario, setup: str, seed: int, config: ForecastConfig
) -> tuple[dict, pd.DataFrame]:
    """Simulate one setup on one seed; score it overall and per zone."""
    world = prepare_world(scenario, setup, seed)
    trace = simulate(world, setup, [METHOD], config, weeks=WEEKS)
    forecasts = forecast_rows(trace, METHOD)
    keys = {"scenario": scenario.name, "setup": setup, "seed": seed}
    scores = {
        **keys,
        **network_scores(trace),
        **error_scores(forecasts[forecasts["week"] == 1]),
    }
    zones = zone_scores(trace).assign(**keys)
    return scores, zones.assign(province=zones["zone"].map(world.zone_hubs))


if __name__ == "__main__":
    main()
