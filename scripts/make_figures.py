"""Draw the paper's figures from the tables the experiment scripts write."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from scripts.common import log

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SETUP_LABEL = {
    "ideal": "ideal (no outages)",
    "direct": "star, internet",
    "sms": "star, internet + SMS",
    "relay": "tree, internet",
    "relay_sms": "tree, internet + SMS",
}
POLICY_ORDER = [
    "unlimited",
    "fixed_rotation",
    "random",
    "max_age",
    "max_age_sms",
    "max_weight",
    "most_cases",
    "age_x_change",
    "dqn_A",
    "dqn_B",
]
SWEEP_STYLE = {  # one colour per family; line and marker tell its members apart
    "max_age": (BLUE, "-", "o"),
    "max_age_sms": (BLUE, ":", "s"),
    "max_weight": ("#00b894", "-", "^"),
    "dqn_A": (ORANGE, "-", "D"),
    "dqn_B": (ORANGE, ":", "v"),
}
CORRECTION_ORDER = [
    "staleness_sms",
    "no_correction",
    "drop_recent",
    "nowcast",
    "sms_fill",
    "vintage",
    "persistence",
]
STYLE = {
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlesize": 10,
    "axes.titlecolor": TEXT,
    "axes.titlelocation": "left",
    "axes.axisbelow": True,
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


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, help="default: RESULTS/figures")
    args = parser.parse_args(argv)
    out = args.out or args.results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    for name, (table, draw) in FIGURES.items():
        path = args.results / table
        if not path.exists():
            log.warning("Skipped %s: %s does not exist", name, path)
            continue
        fig = draw(pd.read_csv(path))
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        log.info("Wrote %s", out / f"{name}.png")


def seeds_label(table: pd.DataFrame) -> str:
    return f"{int(table['seeds'].max())} seeds"


def draw_setups(summary: pd.DataFrame) -> Figure:
    """RQ1: one row of bars per scenario, one column per metric."""
    metrics = {
        "aoi_mean": "Data age (AoI), days",
        "wis": "Forecast error, WIS (1 week)",
        "detection_delay_capped": "Detection delay, days (missed = 28)",
    }
    rows = {
        name: part.set_index("setup")
        for name, part in summary.groupby("scenario", sort=False)
    }
    fig = _bar_grid(rows, list(SETUP_LABEL), metrics, {"ideal": GRAY}, SETUP_LABEL)
    title = f"RQ1: sync setups under the same outages (mean of {seeds_label(summary)}, 95% CI)"
    return _finish(fig, title)


def draw_policies(summary: pd.DataFrame) -> Figure:
    """RQ3: one row of bars per setup, one column per metric."""
    metrics = {
        "wis_staleness_sms": "WIS (1 week)",
        "detection_delay_capped": "Detection delay, days (missed = 28)",
        "aoi_mean": "Data age, days",
    }
    rows = {
        SETUP_LABEL[setup]: part.set_index("policy")
        for setup, part in summary.groupby("setup", sort=False)
    }
    policies = [name for name in POLICY_ORDER if name in set(summary["policy"])]
    colors = {"unlimited": GRAY, "dqn_A": ORANGE, "dqn_B": ORANGE}
    fig = _bar_grid(rows, policies, metrics, colors, {})
    return _finish(
        fig,
        "RQ3: sync policies on unseen outages "
        "(orange = DQN, blue = fixed rules, gray = no daily limit)",
    )


def draw_corrections(paired: pd.DataFrame) -> Figure:
    """RQ2: each method's WIS minus the staleness-aware forecaster's."""
    paired = paired[paired["metric"] == "wis"]
    scenarios = list(paired["scenario"].unique())
    setups = [setup for setup in SETUP_LABEL if setup in set(paired["setup"])]
    size = (3.0 * len(setups), 2.6 * len(scenarios))
    fig, axes = plt.subplots(
        len(scenarios), len(setups), figsize=size, squeeze=False, sharey="row"
    )
    heights = range(len(CORRECTION_ORDER))[::-1]
    for (scenario, setup), here in paired.groupby(["scenario", "setup"]):
        ax = axes[scenarios.index(scenario), setups.index(setup)]
        for subset, color, shift in (("all", BLUE, 0.15), ("stale", ORANGE, -0.15)):
            part = here[here["subset"] == subset].set_index("method")
            part = part.reindex(CORRECTION_ORDER)
            ax.errorbar(
                part["difference"],
                [height + shift for height in heights],
                xerr=part["ci95"],
                fmt="o",
                color=color,
                markersize=4,
                elinewidth=1,
                capsize=2,
                label=f"{subset} forecasts",
            )
        ax.axvline(0, color=TEXT, linewidth=0.8)
        ax.set_yticks(heights, CORRECTION_ORDER)
        ax.tick_params(axis="y", length=0)
        first_column = setup == setups[0]
        ax.set_title(f"{scenario}\n" * first_column + SETUP_LABEL[setup])
        if scenario == scenarios[-1]:
            ax.set_xlabel("WIS minus staleness-aware")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="upper right", frameon=False
    )
    return _finish(
        fig,
        "RQ2: right of 0 = the staleness-aware forecaster is better "
        "(paired by seed, 95% CI; stale = full records at least 7 days old)",
    )


def draw_capacity_sweep(sweep: pd.DataFrame) -> Figure:
    """WIS and detection delay against daily capacity, one line per policy."""
    metrics = {
        "wis_staleness_sms": "WIS (1 week)",
        "detection_delay_capped": "Detection delay, days\n(missed rise = 28)",
    }
    setups = [setup for setup in SETUP_LABEL if setup in set(sweep["setup"])]
    fig, axes = plt.subplots(
        2, len(setups), figsize=(11, 5), squeeze=False, sharex=True, sharey="row"
    )
    for (metric, setup), part in sweep.groupby(["metric", "setup"]):
        if metric not in metrics:
            continue
        ax = axes[list(metrics).index(metric), setups.index(setup)]
        _draw_sweep_lines(ax, part.set_index("policy"), has_sms="sms" in setup)
        capacities = sorted(part["daily_capacity"].dropna())
        ax.set_xscale("log", base=2)
        ax.set_xticks(capacities, [f"{capacity:.0f}" for capacity in capacities])
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID)
    for ax, setup in zip(axes[0], setups):
        ax.set_title(SETUP_LABEL[setup])
    for ax, label in zip(axes[:, 0], metrics.values()):
        ax.set_ylabel(label)
    fig.supxlabel("daily capacity (zones synced per day)", color=MUTED, fontsize=9)
    entries = {}
    for ax in axes[0]:
        entries |= dict(zip(*ax.get_legend_handles_labels()[::-1]))
    fig.legend(
        entries.values(),
        entries,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncols=len(entries),
        frameon=False,
    )
    title = f"RQ3: policies by daily capacity (mean of {seeds_label(sweep)}, 95% CI)"
    fig.suptitle(title, x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def _draw_sweep_lines(ax: Axes, part: pd.DataFrame, has_sms: bool) -> None:
    ax.axhline(
        part.loc["unlimited", "mean"], color=GRAY, linestyle="--", label="unlimited"
    )
    for policy, (color, linestyle, marker) in SWEEP_STYLE.items():
        # Without SMS, texting first changes nothing and the line would hide max_age
        if policy not in part.index or (policy == "max_age_sms" and not has_sms):
            continue
        line = part.loc[[policy]].sort_values("daily_capacity")
        ax.errorbar(
            line["daily_capacity"],
            line["mean"],
            yerr=line["ci95"],
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=5,
            linewidth=2,
            elinewidth=1,
            label=policy,
        )


def draw_training(training_log: pd.DataFrame) -> Figure:
    """Learning curves of both rewards: the mean over training runs, and their range."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    panels = {
        "return_per_day": "Return per day (higher is better)",
        "mean_aoi": "Mean data age while training, days",
    }
    setups = training_log["setup"].nunique()
    # Averaging one pass over the setups keeps the line from zigzagging between them
    blocks = training_log.assign(first=training_log["episode"] // setups * setups)
    for reward, color in (("A", BLUE), ("B", ORANGE)):
        part = blocks[blocks["reward"] == reward]
        for ax, (metric, label) in zip(axes, panels.items()):
            runs = part.groupby(["run", "first"])[metric].mean().unstack("run")
            low, high = runs.min(axis=1), runs.max(axis=1)
            ax.fill_between(runs.index, low, high, color=color, alpha=0.15, linewidth=0)
            ax.plot(
                runs.mean(axis=1), color=color, linewidth=2, label=f"Reward {reward}"
            )
            ax.set_title(label)
            ax.set_xlabel("episode")
            ax.grid(axis="y", color=GRID)
    axes[0].legend(frameon=False)
    return _finish(fig, "DQN training (line = mean of runs, band = range across runs)")


FIGURES = {
    "rq1_setups": ("rq1/summary.csv", draw_setups),
    "rq2_corrections": ("rq2/paired.csv", draw_corrections),
    "rq3_policies": ("rq3/summary.csv", draw_policies),
    "rq3_capacity": ("capacity_sweep/capacity_sweep.csv", draw_capacity_sweep),
    "rq3_training": ("dqn/training_log.csv", draw_training),
}


def _bar_grid(
    rows: dict[str, pd.DataFrame],
    bars: list[str],
    metrics: dict[str, str],
    colors: dict[str, str],
    labels: dict[str, str],
) -> Figure:
    """Horizontal bars with 95% whiskers; unlisted bars are blue."""
    height = (0.4 + 0.27 * len(bars)) * len(rows)
    fig, axes = plt.subplots(
        len(rows), len(metrics), figsize=(11, height), squeeze=False, sharey=True
    )
    for row, (name, table) in enumerate(rows.items()):
        table = table.reindex(bars)
        for ax, (metric, title) in zip(axes[row], metrics.items()):
            _draw_bars(ax, table, metric, [colors.get(bar, BLUE) for bar in bars])
            ax.set_title(f"{name}: {title}" if ax is axes[row, 0] else title)
    axes[0, 0].set_yticks(range(len(bars)), [labels.get(bar, bar) for bar in bars])
    axes[0, 0].invert_yaxis()
    return fig


def _draw_bars(ax: Axes, table: pd.DataFrame, metric: str, colors: list[str]) -> None:
    ax.barh(
        range(len(table)),
        table[metric],
        color=colors,
        height=0.6,
        xerr=table[f"{metric}_ci95"].fillna(0),
        error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 2},
    )
    ax.tick_params(axis="y", length=0)


def _finish(fig: Figure, title: str) -> Figure:
    fig.suptitle(title, x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    main()
