import pandas as pd

from scripts.check_golden import compare_tables

GOLDEN = pd.DataFrame({"setup": ["direct", "sms"], "wis": [0.5, 0.6]})


def test_extra_rows_and_columns_are_allowed():
    fresh = pd.DataFrame(
        {"setup": ["sms", "relay", "direct"], "wis": [0.6, 1, 0.5], "x": 1}
    )
    assert compare_tables(GOLDEN, fresh) == []


def test_changes_and_losses_are_reported():
    assert "0.6 -> 0.7" in compare_tables(GOLDEN, GOLDEN.assign(wis=[0.5, 0.7]))[0]
    assert "rows are missing" in compare_tables(GOLDEN, GOLDEN.head(1))[0]
    assert "columns" in compare_tables(GOLDEN, GOLDEN[["setup"]])[0]
