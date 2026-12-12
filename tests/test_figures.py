import pandas as pd

from scripts.make_figures import seeds_label


def test_the_figure_title_reports_the_seeds_that_were_run():
    assert seeds_label(pd.DataFrame({"seeds": [3, 3, None]})) == "3 seeds"
