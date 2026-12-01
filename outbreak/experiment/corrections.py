# What this file is for -------------------------------------------------------
# RQ2: does a forecaster that knows how old each zone's data is forecast better
# than the existing ways of correcting stale data?
#
# Every method runs on exactly the same network (same setup, same seed), so the
# only difference between them is how they treat the data that arrived. They
# are scored on all forecasts, and separately on the STALE ones: forecasts for
# zones whose full records were at least a week old at the time, which is
# where knowing the age should matter most.

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from outbreak.experiment.pipeline import Trace, benchmark_rows, forecast_rows, simulate
from outbreak.metrics import false_decline_rate, mae, wis_scores
from outbreak.scenario import Scenario
from outbreak.sim.env import SETUPS
from outbreak.sim.world import prepare_run

# The proposed method first, then the corrections from [7] and the ablation
RQ2_METHODS = ("staleness", "staleness_sms", "no_correction", "drop_recent", "nowcast", "sms_fill", "vintage")
NEEDS_SMS = ("staleness_sms", "sms_fill")
BENCHMARKS = ("persistence", "always_zero")
STALE_DAYS = 7  # a forecast is "stale" when the zone's full records are at least this old


def methods_for(setup: str, methods: Sequence[str] = RQ2_METHODS) -> list[str]:
    # The SMS methods only exist where the setup carries SMS
    has_sms = SETUPS[setup][1]
    return [method for method in methods if has_sms or method not in NEEDS_SMS]


def run_corrections(
    scenario: Scenario,
    setup: str,
    seed: int,
    methods: Sequence[str] = RQ2_METHODS,
    horizon_weeks: int = 4,
) -> pd.DataFrame:
    # One row per method, week ahead and subset ("all" or "stale")
    world = prepare_run(scenario, setup, seed)
    chosen = methods_for(setup, methods)
    trace = simulate(world, setup, methods=chosen, horizon_weeks=horizon_weeks)
    stale = np.repeat((trace.age_full[trace.origins] >= STALE_DAYS).reshape(-1), horizon_weeks)
    keys = {"scenario": scenario.name, "setup": setup, "seed": seed}
    rows = []
    for method in [*chosen, *BENCHMARKS]:
        table = forecast_rows(trace, method) if method in chosen else _benchmark(trace, method)
        for subset, mask in (("all", np.ones(len(table), dtype=bool)), ("stale", stale)):
            part = table[mask]
            for week, group in part.groupby("week"):
                rows.append(
                    {
                        **keys,
                        "method": method,
                        "subset": subset,
                        "week": int(week),
                        "rows": int(len(group)),
                        "mae": mae(group["y_true"], group["y_pred"]),
                        "wis": float(wis_scores(group).mean()),
                        "false_decline_rate": false_decline_rate(group),
                        "mean_pred": float(group["y_pred"].mean()),
                        "mean_true": float(group["y_true"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def _benchmark(trace: Trace, which: str) -> pd.DataFrame:
    return benchmark_rows(trace, which, view="all")
