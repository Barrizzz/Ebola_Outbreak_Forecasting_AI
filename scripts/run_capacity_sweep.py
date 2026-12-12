"""RQ3 at several daily capacities: where does choosing zones well stop mattering?"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import pandas as pd

from outbreak.config import check_unseen
from outbreak.scenarios import load_scenario
from scripts.common import (
    compare,
    models_for,
    parse_args,
    run_jobs,
    write_tables,
)
from scripts.run_rq3 import (
    METRICS,
    REFERENCE,
    UNLIMITED,
    evaluate_policy,
    find_models,
    pool_training_runs,
)

CAPACITIES = [2, 4, 8, 15, 29]
POLICIES = [REFERENCE, "max_age_sms", "max_weight"]


def main(argv: Sequence[str] | None = None) -> None:
    args, config = parse_args(__doc__, "capacity_sweep", argv, _options)
    check_unseen(args.seeds, config.dqn.train_seeds)
    scenario = load_scenario(config.policy_scenario)
    runs = [(UNLIMITED, config.daily_capacity)]  # the capacity is ignored here
    for capacity in args.capacities:
        models = find_models(models_for(args.models, capacity))
        runs += [(policy, capacity) for policy in [*POLICIES, *models]]
    jobs = [
        (scenario, setup, seed, policy, capacity, config.forecast)
        for setup, seed, (policy, capacity) in product(config.setups, args.seeds, runs)
    ]
    outputs = run_jobs(evaluate_policy, jobs, args.workers)
    per_run = pd.DataFrame([scores for scores, _ in outputs])
    write_tables({"per_run": per_run, "capacity_sweep": tidy_sweep(per_run)}, args.out)


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--capacities", type=int, nargs="+", default=CAPACITIES)
    parser.add_argument("--models", type=Path, default=Path("models"))


def tidy_sweep(per_run: pd.DataFrame) -> pd.DataFrame:
    """One row per setup, capacity, policy and metric, with its gap to max_age.

    The unlimited baseline has no capacity, so it appears once per setup.
    """
    by = ["setup", "daily_capacity"]
    limited = per_run[per_run["policy"] != UNLIMITED]
    pooled = pool_training_runs(limited, [*by, "seed"], METRICS)
    summary, paired = compare(pooled, by, "policy", [REFERENCE], METRICS)
    baseline = per_run[per_run["policy"] == UNLIMITED]
    unlimited, _ = compare(baseline, ["setup"], "policy", [], METRICS)
    table = _by_metric(pd.concat([summary, unlimited], ignore_index=True))
    gaps = paired.rename(
        columns={"difference": "vs_max_age", "ci95": "vs_max_age_ci95"}
    )
    columns = [*by, "policy", "metric"]
    gaps = gaps[[*columns, "vs_max_age", "vs_max_age_ci95", "beyond_noise"]]
    return table.merge(gaps, on=columns, how="left")


def _by_metric(summary: pd.DataFrame) -> pd.DataFrame:
    keys = summary[["setup", "daily_capacity", "policy", "seeds"]]
    parts = [
        keys.assign(metric=name, mean=summary[name], ci95=summary[f"{name}_ci95"])
        for name in METRICS
    ]
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    main()
