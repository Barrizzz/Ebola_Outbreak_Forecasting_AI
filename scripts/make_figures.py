# Draw the result figures for the paper from the CSV tables the experiments
# write. Run the experiments first; any missing table is skipped.
#
#   python -m scripts.make_figures
#
# Writes PNGs to results/figures/:
#   rq1_setups.png          data age, forecast error and detection delay per setup and scenario
#   rq2_corrections.png     each correction's WIS minus the staleness-aware forecaster's, paired by seed
#   rq3_policies.png        DQN vs fixed rules under the sync budget (unseen test seeds)
#   rq3_training.png        DQN training curves, Reward A vs Reward B
#
# Every bar or dot carries a 95% confidence interval over seeds.

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SETUP_ORDER = ["ideal", "direct", "sms", "relay", "relay_sms"]
SETUP_LABEL = {
    "ideal": "ideal (no outages)",
    "direct": "star, internet",
    "sms": "star, internet + SMS",
    "relay": "tree, internet",
    "relay_sms": "tree, internet + SMS",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlesize": 10,
            "axes.titlecolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "x",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def _bars(ax, labels, values, errors, colors, title, xlabel) -> None:
    # Horizontal bars, categories top to bottom, with a 95% interval whisker
    positions = range(len(labels))[::-1]
    ax.barh(list(positions), values, color=colors, height=0.6, xerr=errors, error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 2})
    ax.set_yticks(list(positions), labels)
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)


def seeds_label(table: pd.DataFrame) -> str:
    return f"{int(table['seeds'].max())} seeds"


def rq1(results: Path, out: Path) -> bool:
    path = results / "designs" / "summary.csv"
    if not path.exists():
        return False
    summary = pd.read_csv(path)
    summary = summary[summary["design"].isin(SETUP_ORDER)]
    scenarios = list(dict.fromkeys(summary["scenario"]))
    metrics = [("aoi_mean", "Data age (AoI), days"), ("wis", "Forecast error, WIS (1 week)"), ("detection_delay_mean", "Detection delay, days")]
    fig, axes = plt.subplots(len(scenarios), len(metrics), figsize=(11, 2.4 * len(scenarios)), squeeze=False)
    for row, scenario in enumerate(scenarios):
        here = summary[summary["scenario"] == scenario].set_index("design").reindex([s for s in SETUP_ORDER if s in set(summary["design"])])
        for col, (metric, label) in enumerate(metrics):
            colors = [GRAY if design == "ideal" else BLUE for design in here.index]
            _bars(axes[row, col], [SETUP_LABEL[d] for d in here.index], here[metric], here[f"{metric}_ci95"].fillna(0), colors, f"{scenario}: {label}" if col == 0 else label, "")
            if col > 0:
                axes[row, col].set_yticklabels([])
    fig.suptitle(f"RQ1: sync setups under the same outages (mean of {seeds_label(summary)}, 95% CI; gray = no-outage reference)", x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "rq1_setups.png")
    plt.close(fig)
    return True


def rq2(results: Path, out: Path) -> bool:
    path = results / "corrections" / "paired.csv"
    if not path.exists():
        return False
    paired = pd.read_csv(path)
    paired = paired[(paired["metric"] == "wis") & ~paired["method"].isin(["always_zero"])]
    scenarios = list(dict.fromkeys(paired["scenario"]))
    setups = [s for s in SETUP_ORDER if s in set(paired["setup"])]
    fig, axes = plt.subplots(len(scenarios), len(setups), figsize=(3.0 * len(setups), 2.6 * len(scenarios)), squeeze=False, sharey="row")
    methods = ["staleness_sms", "no_correction", "drop_recent", "nowcast", "sms_fill", "vintage", "persistence"]
    for row, scenario in enumerate(scenarios):
        for col, setup in enumerate(setups):
            ax = axes[row, col]
            here = paired[(paired["scenario"] == scenario) & (paired["setup"] == setup)]
            for offset, (subset, color) in enumerate([("all", BLUE), ("stale", ORANGE)]):
                part = here[here["subset"] == subset].set_index("method").reindex(methods)
                y = [len(methods) - 1 - i + (0.15 if offset == 0 else -0.15) for i in range(len(methods))]
                ax.errorbar(part["difference"], y, xerr=part["ci95"], fmt="o", color=color, markersize=4, elinewidth=1, capsize=2, label=f"{subset} forecasts")
            ax.axvline(0, color=TEXT, linewidth=0.8)
            ax.set_yticks(range(len(methods))[::-1], methods)
            ax.tick_params(axis="y", length=0)
            ax.set_title(f"{scenario}\n{SETUP_LABEL[setup]}" if col == 0 else SETUP_LABEL[setup], loc="left")
            if row == len(scenarios) - 1:
                ax.set_xlabel("WIS minus staleness-aware")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False)
    fig.suptitle("RQ2: right of 0 = the staleness-aware forecaster is better (paired by seed, 95% CI; stale = full records >= 7 days old)", x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "rq2_corrections.png")
    plt.close(fig)
    return True


def rq3(results: Path, out: Path) -> bool:
    path = results / "policies" / "summary.csv"
    if not path.exists():
        return False
    summary = pd.read_csv(path)
    setups = [s for s in SETUP_ORDER if s in set(summary["setup"])]
    order = ["unlimited", "fixed_rotation", "random", "max_age", "most_cases", "age_x_change", "dqn_A", "dqn_B"]
    policies = [p for p in order if p in set(summary["policy"])]
    metrics = [("wis_staleness_sms", "WIS (1 week)"), ("detection_delay_mean", "Detection delay, days"), ("aoi_mean", "Data age, days")]
    fig, axes = plt.subplots(len(setups), len(metrics), figsize=(11, 2.5 * len(setups)), squeeze=False)
    for row, setup in enumerate(setups):
        here = summary[summary["setup"] == setup].set_index("policy").reindex(policies)
        colors = [GRAY if p == "unlimited" else ORANGE if p.startswith("dqn") else BLUE for p in policies]
        for col, (metric, label) in enumerate(metrics):
            _bars(axes[row, col], policies, here[metric], here[f"{metric}_ci95"].fillna(0), colors, f"{SETUP_LABEL[setup]}: {label}" if col == 0 else label, "")
            if col > 0:
                axes[row, col].set_yticklabels([])
    fig.suptitle("RQ3: sync policies under a budget, unseen outage seeds (orange = DQN, blue = fixed rules, gray = no budget)", x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "rq3_policies.png")
    plt.close(fig)
    return True


def rq3_training(results: Path, out: Path) -> bool:
    path = results / "dqn" / "training_log.csv"
    if not path.exists():
        return False
    log = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for reward, color in [("A", BLUE), ("B", ORANGE)]:
        part = log[log["reward"] == reward]
        if part.empty:
            continue
        # One point per episode block of 4 (one pass over the four setups), so setups do not zig-zag the line
        part = part.assign(block=part["episode"] // 4)
        for col, (metric, label) in enumerate([("return_per_day", "Return per day (higher is better)"), ("mean_aoi", "Mean data age while training, days")]):
            per_run = part.groupby(["run", "block"])[metric].mean().unstack("run")
            axes[col].fill_between(per_run.index * 4, per_run.min(axis=1), per_run.max(axis=1), color=color, alpha=0.15, linewidth=0)
            axes[col].plot(per_run.index * 4, per_run.mean(axis=1), color=color, linewidth=2, label=f"Reward {reward}")
            axes[col].set_title(label, loc="left")
            axes[col].set_xlabel("episode")
            axes[col].grid(axis="y", color=GRID)
    axes[0].legend(frameon=False)
    fig.suptitle("DQN training (line = mean of training runs, band = range across runs)", x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "rq3_training.png")
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the result figures.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    out = args.results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    _style()
    for name, draw in [("rq1_setups", rq1), ("rq2_corrections", rq2), ("rq3_policies", rq3), ("rq3_training", rq3_training)]:
        print(f"{name}: {'written' if draw(args.results, out) else 'skipped (run its experiment first)'}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
