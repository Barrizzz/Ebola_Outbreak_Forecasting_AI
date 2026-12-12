"""RQ3, part 2: the trained DQN against fixed sync rules on unseen outages."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import pandas as pd

from outbreak.config import ForecastConfig, check_unseen
from outbreak.dqn import DQNPolicy
from outbreak.network import prepare_world
from outbreak.policies import RULES, Policy, make_rule
from outbreak.scenarios import Scenario, load_scenario
from outbreak.simulate import ZONE_METRICS, simulate, trace_scores, zone_scores
from scripts.common import compare, log, models_for, parse_args, run_jobs, write_tables

UNLIMITED = "unlimited"
REFERENCE = "max_age"
METHODS = ["ar", "staleness_sms"]
METRICS = [
    "aoi_mean",
    "aoi_worst_zone",
    "wis_staleness_sms",
    "mae_staleness_sms",
    "wis_ar",
    "mae_ar",
    "wis_week4_ar",
    "false_decline_rate_ar",
    "detection_delay_mean",
    "detection_delay_capped",
    "detected_within_7_days",
    "missed_rises",
]


def main(argv: Sequence[str] | None = None) -> None:
    args, config = parse_args(
        "Compare sync policies under a limited daily capacity (RQ3).",
        "rq3",
        argv,
        _options,
    )
    check_unseen(args.seeds, config.dqn.train_seeds)
    scenario = load_scenario(config.policy_scenario)
    daily_capacity = args.daily_capacity or config.daily_capacity
    models = find_models(models_for(args.models, daily_capacity))
    policies = [UNLIMITED, *RULES, *models]
    jobs = [
        (scenario, *job, daily_capacity, config.forecast)
        for job in product(config.setups, args.seeds, policies)
    ]
    outputs = run_jobs(evaluate_policy, jobs, args.workers)

    per_run = pd.DataFrame([scores for scores, _ in outputs])
    by_policy = pool_training_runs(per_run, ["setup", "seed"], METRICS)
    zones, zones_paired = compare(
        pool_training_runs(
            pd.concat([zones for _, zones in outputs]),
            ["setup", "zone", "seed"],
            ZONE_METRICS,
        ),
        ["setup", "zone"],
        "policy",
        [REFERENCE],
        ZONE_METRICS,
    )
    dqns = [name for name in by_policy["policy"].unique() if name.startswith("dqn_")]
    summary, paired = compare(
        by_policy, ["setup"], "policy", [REFERENCE, *dqns], METRICS
    )
    tables = {
        "per_run": per_run,
        "summary": summary,
        "paired": paired,
        "zones": zones,
        "zones_paired": zones_paired,
    }
    if dqns:
        single_runs = per_run[per_run["policy"].str.startswith(("dqn_", REFERENCE))]
        tables["dqn_runs"], tables["dqn_runs_paired"] = compare(
            single_runs, ["setup"], "policy", [REFERENCE], METRICS
        )
    write_tables(tables, args.out)


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--daily-capacity", type=int, help="default: the config's")
    parser.add_argument("--models", type=Path, default=Path("models"))


def find_models(folder: Path) -> list[Path]:
    models = sorted(folder.glob("dqn_*.npz"))
    if not models:
        log.warning(
            "No DQN models in %s; run scripts.train_dqn first. Evaluating the fixed rules only.",
            folder,
        )
    return models


def make_policy(policy: str | Path, seed: int) -> Policy | None:
    """A fixed rule by name, a DQN by path, or None for no daily limit."""
    if policy == UNLIMITED:
        return None
    return (
        DQNPolicy.load(policy) if isinstance(policy, Path) else make_rule(policy, seed)
    )


def evaluate_policy(
    scenario: Scenario,
    setup: str,
    seed: int,
    policy: str | Path,
    daily_capacity: int,
    config: ForecastConfig,
) -> tuple[dict, pd.DataFrame]:
    """Score one policy on one setup and one unseen seed, overall and per zone."""
    chooser = make_policy(policy, seed)
    world = prepare_world(scenario, setup, seed)
    trace = simulate(
        world,
        setup,
        METHODS,
        config,
        chooser,
        None if chooser is None else daily_capacity,
    )
    name = policy.stem if isinstance(policy, Path) else policy
    keys = {"scenario": scenario.name, "setup": setup, "seed": seed, "policy": name}
    limit = float("nan") if chooser is None else daily_capacity
    scores = {**keys, "daily_capacity": limit, **trace_scores(trace, METHODS)}
    return scores, zone_scores(trace).assign(**keys)


def pool_training_runs(
    table: pd.DataFrame, by: list[str], metrics: list[str]
) -> pd.DataFrame:
    """Average the DQN's training runs within each seed, so runs do not count as extra seeds."""
    policy = table["policy"].str.replace(r"_run\d+$", "", regex=True)
    groups = table.assign(policy=policy).groupby([*by, "policy"], as_index=False)
    return groups[metrics].mean()


if __name__ == "__main__":
    main()
