"""RQ3, training: the DQN sync policy with both rewards, three runs each, at every capacity.

Checkpoints and the training log go to MODELS/capacity_K/.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import pandas as pd

from outbreak.env import TrainingRun, train_dqn
from outbreak.scenarios import load_scenario
from scripts.common import log, models_for, parse_args, run_jobs


def main(argv: Sequence[str] | None = None) -> None:
    args, config = parse_args(__doc__, None, argv, _options)
    scenario = load_scenario(config.train_scenario)
    capacities = args.capacities or list(config.capacities)
    jobs = [
        (
            TrainingRun(scenario, config.setups, reward, capacity, run, config.dqn),
            models_for(args.models, capacity),
        )
        for capacity, reward, run in product(capacities, "AB", range(config.dqn.runs))
    ]
    logs = pd.concat(run_jobs(train_and_save, jobs, args.workers), ignore_index=True)
    for capacity, part in logs.groupby("daily_capacity"):
        path = models_for(args.models, capacity) / "training_log.csv"
        part.to_csv(path, index=False)
        log.info("Saved %s", path)


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--capacities", type=int, nargs="+", help="default: the config's capacities"
    )
    parser.add_argument("--models", type=Path, default=Path("models"))


def train_and_save(run: TrainingRun, folder: Path) -> pd.DataFrame:
    agent, training_log = train_dqn(run)
    folder.mkdir(parents=True, exist_ok=True)
    agent.save(folder / f"dqn_{run.reward}_run{run.seed}.pt")
    return training_log


if __name__ == "__main__":
    main()
