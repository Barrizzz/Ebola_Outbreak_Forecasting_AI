"""RQ3 (Table IV, Fig. 2 and 3): the trained DQN against fixed sync rules on unseen outages.

Only what the paper reports is run:

- at the main daily capacity (Table IV, Fig. 2), every rule and both rewards' agents,
  on each scenario's setups in rq3_scenarios (texts with one total or daily counts);
- at the other capacities (Fig. 3), the strongest rules and the Reward A agents, on
  the sweep_setups only.

SMS-first is the same rule as max-age without SMS, so it runs only where zones text.
All forecasts use the staleness-aware forecaster with SMS counts, one week ahead.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import pandas as pd

from outbreak.config import ExperimentConfig, ForecastConfig, check_unseen
from outbreak.dqn import DQNPolicy
from outbreak.network import prepare_world
from outbreak.policies import RULES, Policy, make_rule
from outbreak.scenarios import Scenario, load_scenario
from outbreak.simulate import (
    ZONE_METRICS,
    error_scores,
    focus_scores,
    forecast_rows,
    network_scores,
    simulate,
    zone_scores,
)
from outbreak.sync import SETUPS
from scripts.common import (
    WEEKS,
    compare,
    log,
    models_for,
    parse_args,
    run_jobs,
    write_tables,
    zone_means,
)

UNLIMITED = "unlimited"
FORECASTER = "staleness_sms"
REFERENCES = ["max_age", "dqn_A"]  # every policy is compared with each, paired by seed
SWEEP_RULES = ["max_age", "max_age_sms", "max_weight"]
POLICY_ORDER = [UNLIMITED, *RULES, "dqn_A", "dqn_B"]
ZONE_BY = ["scenario", "setup", "policy", "province"]
METRICS = [
    "aoi_mean",
    "aoi_worst_zone",
    "wis",
    "mae",
    "false_decline_rate",
    "detection_delay_capped",
    "detected_within_7_days",
    "missed_rises",
    "age_moving_zones",
    "age_other_zones",
    "syncs_to_moving_zones",
    "sms_share_of_syncs",
]


def main(argv: Sequence[str] | None = None) -> None:
    args, config = parse_args(__doc__, "rq3", argv, _options)
    check_unseen(args.seeds, config.dqn.train_seeds)
    capacities = args.capacities or list(config.capacities)
    jobs = [
        (scenario, setup, seed, policy, capacity, config.forecast)
        for path, setups in config.rq3_scenarios
        for scenario in [load_scenario(path)]
        for setup in setups
        for (policy, capacity), seed in product(
            policies_for(setup, capacities, config, args.models), args.seeds
        )
    ]
    outputs = run_jobs(evaluate_policy, jobs, args.workers)

    runs = pd.DataFrame([scores for scores, _ in outputs])
    by = ["scenario", "setup", "daily_capacity"]
    pooled = pool_training_runs(at_every_capacity(runs), [*by, "seed"], METRICS)
    summary, paired = compare(_ordered(pooled), by, "policy", REFERENCES, METRICS)
    # Zones only at the main capacity, for each training run and for their average
    zones = pd.concat(
        [
            zones
            for scores, zones in outputs
            if scores["policy"] == UNLIMITED
            or scores["daily_capacity"] == config.daily_capacity
        ],
        ignore_index=True,
    )
    pooled_zones = zones.assign(policy=_pooled_name(zones["policy"]))
    single_runs = zones[zones["policy"] != pooled_zones["policy"]]
    zones = pd.concat(
        [
            zone_means(pooled_zones, ZONE_BY, ZONE_METRICS),
            zone_means(single_runs, ZONE_BY, ZONE_METRICS),
        ],
        ignore_index=True,
    )
    tables = {"runs": runs, "summary": summary, "paired": paired, "zones": zones}
    write_tables(tables, args.out)


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--capacities", type=int, nargs="+", help="default: the config's capacities"
    )
    parser.add_argument("--models", type=Path, default=Path("models"))


def policies_for(
    setup: str, capacities: Sequence[int], config: ExperimentConfig, models: Path
) -> list[tuple[str | Path, int | None]]:
    """(policy, daily capacity) pairs to test on one setup; None is no daily limit."""
    texts = SETUPS[setup].sms
    policies: list[tuple[str | Path, int | None]] = [(UNLIMITED, None)]
    for capacity in capacities:
        if capacity == config.daily_capacity:
            rules, agents = list(RULES), "dqn_*.pt"
        elif setup in config.sweep_setups:
            rules, agents = SWEEP_RULES, "dqn_A_*.pt"
        else:
            continue
        rules = [rule for rule in rules if texts or rule != "max_age_sms"]
        agents = find_models(models_for(models, capacity), agents)
        policies += [(policy, capacity) for policy in [*rules, *agents]]
    return policies


def find_models(folder: Path, pattern: str = "dqn_*.pt") -> list[Path]:
    models = sorted(folder.glob(pattern))
    if not models:
        log.warning(
            "No DQN models in %s; run scripts.train_dqn first. Testing the fixed rules only.",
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
    daily_capacity: int | None,
    config: ForecastConfig,
) -> tuple[dict, pd.DataFrame]:
    """Score one policy on one setup and one unseen seed, overall and per zone."""
    chooser = make_policy(policy, seed)
    world = prepare_world(scenario, setup, seed)
    limit = None if chooser is None else daily_capacity
    trace = simulate(world, setup, [FORECASTER], config, chooser, limit, WEEKS)
    forecasts = forecast_rows(trace, FORECASTER)
    keys = {
        "scenario": scenario.name,
        "setup": setup,
        "daily_capacity": float("nan") if limit is None else limit,
        "policy": policy.stem if isinstance(policy, Path) else policy,
        "seed": seed,
    }
    scores = {
        **keys,
        **network_scores(trace),
        **error_scores(forecasts[forecasts["week"] == 1]),
        **focus_scores(trace),
    }
    zones = zone_scores(trace).assign(**keys)
    return scores, zones.assign(province=zones["zone"].map(world.zone_hubs))


def at_every_capacity(runs: pd.DataFrame) -> pd.DataFrame:
    """Copy the runs with no daily limit to each capacity their setup was tested at."""
    unlimited = runs["policy"] == UNLIMITED
    limited = runs[~unlimited]
    tested = limited[["scenario", "setup", "daily_capacity"]].drop_duplicates()
    copies = (
        runs[unlimited]
        .drop(columns="daily_capacity")
        .merge(tested, on=["scenario", "setup"])
    )
    return pd.concat([limited, copies[runs.columns]], ignore_index=True)


def pool_training_runs(
    table: pd.DataFrame, by: list[str], metrics: list[str]
) -> pd.DataFrame:
    """Average the DQN's training runs within each seed, so runs do not count as extra seeds."""
    groups = table.assign(policy=_pooled_name(table["policy"])).groupby(
        [*by, "policy"], as_index=False
    )
    return groups[metrics].mean()


def _pooled_name(policy: pd.Series) -> pd.Series:
    return policy.str.replace(r"_run\d+$", "", regex=True)


def _ordered(table: pd.DataFrame) -> pd.DataFrame:
    """Rows in the order of the paper: scenario and setup as run, then capacity and policy."""
    order = {
        "scenario": list(dict.fromkeys(table["scenario"])),
        "setup": ["direct", "relay", "sms", "relay_sms"],
        "policy": POLICY_ORDER,
    }
    keys = {
        column: table[column].map({value: i for i, value in enumerate(values)})
        for column, values in order.items()
    }
    rank = pd.DataFrame(keys).assign(daily_capacity=table["daily_capacity"])
    return table.loc[
        rank.sort_values(["scenario", "setup", "daily_capacity", "policy"]).index
    ]


if __name__ == "__main__":
    main()
