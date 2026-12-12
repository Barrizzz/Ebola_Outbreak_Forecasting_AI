import pandas as pd

from scripts.make_figures import draw_capacity_sweep, seeds_label


def test_the_figure_title_reports_the_seeds_that_were_run():
    assert seeds_label(pd.DataFrame({"seeds": [3, 3, None]})) == "3 seeds"


def test_the_sweep_figure_draws_each_policy_once_per_panel():
    rows = [
        (setup, capacity, policy, metric, 10, 1.0, 0.1)
        for setup in ("direct", "sms")
        for metric in ("wis_staleness_sms", "detection_delay_capped", "aoi_mean")
        for policy, capacity in [
            ("unlimited", None),
            *(
                (name, k)
                for name in ("max_age", "max_age_sms", "dqn_A")
                for k in (2, 4)
            ),
        ]
    ]
    columns = ["setup", "daily_capacity", "policy", "metric", "seeds", "mean", "ci95"]
    figure = draw_capacity_sweep(pd.DataFrame(rows, columns=columns))
    labels = [set(ax.get_legend_handles_labels()[1]) for ax in figure.axes]
    direct, sms = {"unlimited", "max_age", "dqn_A"}, {"max_age_sms"}
    assert labels == [direct, direct | sms, direct, direct | sms]
