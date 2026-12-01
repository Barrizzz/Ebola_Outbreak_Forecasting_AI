# RQ3, part 2: the trained DQN against the fixed sync rules, on outage seeds the
# DQN never saw, under a daily sync budget.
#
#   python -m scripts.evaluate_policies
#   python -m scripts.evaluate_policies --budget 2 --setup sms relay_sms
#
# Policies: every rule in outbreak/policy/rules.py, every model in
# results/dqn/models/ (dqn_A_run0, ...), and "unlimited" (no budget at all, the
# RQ1 setting) as the reference for what the budget costs.
#
# Writes results/policies/: per_run.csv, summary.csv (mean over test seeds with
# 95% intervals; each DQN reward pooled over its training runs), dqn_runs.csv
# (each training run on its own, to show the spread), paired.csv (each DQN
# minus each rule, seed by seed) and rises.csv.

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import pandas as pd

from outbreak.experiment.rl import RL_SETUPS, build_policy, evaluate_policy
from outbreak.metrics import mean_with_ci, paired_differences
from outbreak.policy.rules import RULES
from outbreak.scenario import load_scenario

METRICS = [
    "aoi_mean",
    "wis_staleness_sms",
    "mae_staleness_sms",
    "wis_ar",
    "mae_ar",
    "wis_week4_ar",
    "false_decline_rate_ar",
    "detection_delay_mean",
    "detected_within_7_days",
    "missed_rises",
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the DQN and the fixed sync rules (RQ3).")
    parser.add_argument("--scenario", type=Path, default=Path("scenarios/baseline.json"))
    parser.add_argument("--setup", nargs="+", choices=RL_SETUPS, default=list(RL_SETUPS))
    parser.add_argument("--seed", type=int, nargs="+", default=list(range(10)), help="TEST outage seeds")
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--rules", nargs="+", choices=sorted(RULES), default=list(RULES))
    parser.add_argument("--models", type=Path, default=Path("results/dqn/models"))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--output-dir", type=Path, default=Path("results/policies"))
    args = parser.parse_args(argv)

    scenario = load_scenario(args.scenario)
    policies = [("unlimited", "unlimited", None)] + [("rule", name, None) for name in args.rules]
    policies += [("dqn", path.stem, str(path)) for path in sorted(args.models.glob("dqn_*.npz"))]
    if not any(kind == "dqn" for kind, _, _ in policies):
        print(f"No DQN models found in {args.models}; run python -m scripts.train_dqn first. Evaluating the rules only.")
    jobs = [(scenario, setup, seed, policy, args.budget) for setup, seed, policy in product(args.setup, args.seed, policies)]
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            outputs = list(pool.map(_run, jobs))
    else:
        outputs = [_run(job) for job in jobs]

    per_run = pd.DataFrame([scores for scores, _ in outputs])
    # dqn_A_run0, dqn_A_run1, ... -> dqn_A, averaged over runs within each seed
    per_run["family"] = per_run["policy"].str.replace(r"_run\d+$", "", regex=True)
    by_family = per_run.groupby(["setup", "seed", "family"], as_index=False)[METRICS].mean().rename(columns={"family": "policy"})
    summary = mean_with_ci(by_family, ["setup", "policy"], METRICS)
    dqn_runs = mean_with_ci(per_run[per_run["policy"].str.startswith("dqn_")], ["setup", "policy"], METRICS)
    dqn_names = sorted(by_family.loc[by_family["policy"].str.startswith("dqn_"), "policy"].unique())
    paired = pd.concat(
        [
            paired_differences(by_family[by_family["policy"].isin([dqn, *args.rules])], ["setup"], "policy", dqn, metric)
            for dqn in dqn_names
            for metric in METRICS
        ],
        ignore_index=True,
    ) if dqn_names else pd.DataFrame()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(args.output_dir / "per_run.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    dqn_runs.to_csv(args.output_dir / "dqn_runs.csv", index=False)
    if not paired.empty:
        paired.to_csv(args.output_dir / "paired.csv", index=False)
    pd.concat([rises for _, rises in outputs], ignore_index=True).to_csv(args.output_dir / "rises.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"\nRQ3, budget {args.budget} zones/day, {len(args.seed)} unseen test seeds, scenario {scenario.name}")
    for metric in ["wis_staleness_sms", "wis_ar", "detection_delay_mean", "missed_rises", "aoi_mean"]:
        print(f"\n{metric} (lower is better)")
        print(summary.pivot(index="policy", columns="setup", values=metric).round(3).to_string())
    if not paired.empty:
        print("\nEach rule minus the DQN, paired by seed (positive = the DQN is better; * = beyond noise)")
        show = paired[paired["metric"].isin(["wis_staleness_sms", "wis_ar", "detection_delay_mean"])].copy()
        show["value"] = show["difference"].round(3).astype(str) + show["beyond_noise"].map({True: "*", False: ""})
        print(show.pivot_table(index=["vs", "policy"], columns=["metric", "setup"], values="value", aggfunc="first").to_string())
    print(f"\nSaved to {args.output_dir}")


def _run(job):
    scenario, setup, seed, (kind, name, path), budget = job
    policy = build_policy(kind, name, path, seed=seed)
    return evaluate_policy(scenario, setup, seed, name, policy, budget)


if __name__ == "__main__":
    main()
