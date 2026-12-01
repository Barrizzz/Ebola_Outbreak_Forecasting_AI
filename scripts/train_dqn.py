# RQ3, part 1: train the DQN sync policy with Reward A and Reward B.
#
#   python -m scripts.train_dqn
#   python -m scripts.train_dqn --reward A --runs 1 --episodes 40     # a quick try
#
# Each (reward, run) pair is trained independently from its own initial seed,
# so the spread between runs shows how much DQN results vary. Training uses
# outage seeds 100-119 by default; scripts/evaluate_policies.py tests on 0-9,
# so the DQN is always tested on outages it has never seen.
#
# Writes results/dqn/models/dqn_<reward>_run<k>.npz and results/dqn/training_log.csv.

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import pandas as pd

from outbreak.experiment.rl import RL_SETUPS, TrainConfig, train_dqn
from outbreak.scenario import load_scenario


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the DQN sync policy (RQ3).")
    parser.add_argument("--scenario", type=Path, default=Path("scenarios/baseline.json"))
    parser.add_argument("--reward", nargs="+", choices=["A", "B"], default=["A", "B"])
    parser.add_argument("--runs", type=int, default=3, help="independent training runs per reward")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--budget", type=int, default=4, help="zones the office can sync per day")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=list(range(100, 120)))
    parser.add_argument("--setups", nargs="+", choices=RL_SETUPS, default=list(RL_SETUPS))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--output-dir", type=Path, default=Path("results/dqn"))
    args = parser.parse_args(argv)

    scenario = load_scenario(args.scenario)
    configs = [
        TrainConfig(
            scenario=scenario,
            reward=reward,
            setups=tuple(args.setups),
            train_seeds=tuple(args.train_seeds),
            budget=args.budget,
            episodes=args.episodes,
            seed=run,
        )
        for reward, run in product(args.reward, range(args.runs))
    ]
    models = args.output_dir / "models"
    models.mkdir(parents=True, exist_ok=True)
    if args.workers > 1 and len(configs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(configs))) as pool:
            logs = list(pool.map(_train, configs, [models] * len(configs)))
    else:
        logs = [_train(config, models) for config in configs]

    log = pd.concat(logs, ignore_index=True)
    log.to_csv(args.output_dir / "training_log.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nTraining return per day (higher is better), mean over runs, by tenth of training")
    log["stage"] = (log["episode"] * 10 // args.episodes) + 1
    print(log.pivot_table(index="stage", columns="reward", values="return_per_day").round(3).to_string())
    print("\nMean data age while training (days)")
    print(log.pivot_table(index="stage", columns="reward", values="mean_aoi").round(2).to_string())
    print(f"\nSaved models to {models}")


def _train(config: TrainConfig, models: Path) -> pd.DataFrame:
    agent, history = train_dqn(config)
    agent.save(models / f"dqn_{config.reward}_run{config.seed}.npz")
    return history


if __name__ == "__main__":
    main()
