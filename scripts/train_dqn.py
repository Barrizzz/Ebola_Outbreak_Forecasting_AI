"""RQ3, part 1: train the DQN sync policy with both rewards."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import pandas as pd

from outbreak.env import TrainingRun, train_dqn
from outbreak.scenarios import load_scenario
from scripts.common import models_for, parse_args, run_jobs, write_tables


def main(argv: Sequence[str] | None = None) -> None:
    args, config = parse_args("Train the DQN sync policy (RQ3).", "dqn", argv, _options)
    scenario = load_scenario(config.policy_scenario)
    daily_capacity = args.daily_capacity or config.daily_capacity
    models = models_for(args.models, daily_capacity)
    jobs = [
        (
            TrainingRun(
                scenario, config.setups, reward, daily_capacity, run, config.dqn
            ),
            models,
        )
        for reward, run in product("AB", range(config.dqn.runs))
    ]
    models.mkdir(parents=True, exist_ok=True)
    logs = run_jobs(train_and_save, jobs, args.workers)
    write_tables({"training_log": pd.concat(logs, ignore_index=True)}, args.out)


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--daily-capacity", type=int, help="default: the config's")
    parser.add_argument("--models", type=Path, default=Path("models"))


def train_and_save(run: TrainingRun, models: Path) -> pd.DataFrame:
    agent, log = train_dqn(run)
    agent.save(models / f"dqn_{run.reward}_run{run.seed}.npz")
    return log


if __name__ == "__main__":
    main()
