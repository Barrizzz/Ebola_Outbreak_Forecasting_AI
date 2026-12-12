"""RQ3, part 3: which zones each policy keeps fresh, and how often it texts."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from outbreak.config import check_unseen
from outbreak.data import rolling7
from outbreak.network import prepare_world
from outbreak.policies import RULES
from outbreak.scenarios import Scenario, load_scenario
from outbreak.sync import SKIP, SMS, SyncSimulator
from scripts.common import compare, models_for, parse_args, run_jobs, write_tables
from scripts.run_rq3 import REFERENCE, find_models, make_policy, pool_training_runs

MOVING_CASES = 3  # a zone is moving when its 7-day count changed by this much in a week
METRICS = [
    "age_moving_zones",
    "age_other_zones",
    "syncs_to_moving_zones",
    "sms_share_of_syncs",
]


def main(argv: Sequence[str] | None = None) -> None:
    args, config = parse_args(__doc__, "rq3_focus", argv, _options)
    check_unseen(args.seeds, config.dqn.train_seeds)
    scenario = load_scenario(config.policy_scenario)
    models = find_models(models_for(args.models, config.daily_capacity))
    jobs = [
        (scenario, *job, config.daily_capacity)
        for job in product(config.setups, args.seeds, [*RULES, *models])
    ]
    per_run = pd.DataFrame(run_jobs(describe_policy, jobs, args.workers))
    pooled = pool_training_runs(per_run, ["setup", "seed"], METRICS)
    dqns = [name for name in pooled["policy"].unique() if name.startswith("dqn_")]
    summary, paired = compare(pooled, ["setup"], "policy", [REFERENCE, *dqns], METRICS)
    write_tables({"summary": summary, "paired": paired}, args.out)


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", type=Path, default=Path("models"))


def describe_policy(
    scenario: Scenario, setup: str, seed: int, policy: str | Path, daily_capacity: int
) -> dict:
    """Run one policy on one unseen seed and split data age by where cases are moving."""
    chooser = make_policy(policy, seed)
    sim = SyncSimulator(prepare_world(scenario, setup, seed), setup, daily_capacity)
    actions, ages = [], []
    while not sim.done:
        actions.append(chooser.act(sim.observe()))
        sim.step(actions[-1])
        ages.append(sim.day - sim.as_of)
    actions, ages = np.array(actions), np.array(ages)
    weekly = rolling7(sim.truth)
    week_before = np.vstack([np.zeros((7, sim.n_zones)), weekly[:-7]])
    moving = np.abs(weekly - week_before) >= MOVING_CASES
    synced = actions != SKIP
    return {
        "setup": setup,
        "seed": seed,
        "policy": policy.stem if isinstance(policy, Path) else policy,
        "age_moving_zones": float(ages[moving].mean()),
        "age_other_zones": float(ages[~moving].mean()),
        "syncs_to_moving_zones": float(moving[synced].mean()),
        "sms_share_of_syncs": float((actions[synced] == SMS).mean()),
    }


if __name__ == "__main__":
    main()
