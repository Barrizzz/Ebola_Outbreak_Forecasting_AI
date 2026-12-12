"""The Altair charts of the dashboard, drawn from the tables runner.py makes."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import runner

CONNECTION_COLORS = {"internet": "#9c9c9c", "phone only": "#f2a600", "cut": "#ec4647"}
# Line styles repeat what the colours say, so nothing depends on colour alone
CONNECTION_DASH = {"internet": [1, 0], "phone only": [6, 4], "cut": [2, 3]}
LINE_COLORS = {
    "true cases": "#257de0",
    "office's view": "#f47230",
    "forecast (made 7 days earlier)": "#00b894",
}
TEXT = "#191919"


def _connection_color(title: str) -> alt.Color:
    scale = alt.Scale(
        domain=list(CONNECTION_COLORS), range=list(CONNECTION_COLORS.values())
    )
    return alt.Color(
        "connection:N", scale=scale, legend=alt.Legend(title=title, orient="bottom")
    )


def _date_axis() -> alt.X:
    """The date axis shared by every chart over time."""
    axis = alt.Axis(
        format="%b %Y",
        tickCount={"interval": "month", "step": 3},
        labelAngle=0,
        labelOverlap=True,
    )
    return alt.X("date:T", title=None, axis=axis)


DATE_TOOLTIP = alt.Tooltip("date:T", title="date", format="%d %b %Y")

# Every chart over time reserves the same width for its left axis, so the
# charts stacked in the One zone tab line up exactly, day for day.
LEFT_AXIS_WIDTH = 40


def _value_axis(field: str, title: str) -> alt.Y:
    return alt.Y(field, title=title, axis=alt.Axis(minExtent=LEFT_AXIS_WIDTH))


def _day_marker(day: pd.Timestamp) -> alt.Chart:
    return (
        alt.Chart(pd.DataFrame({"date": [day]}))
        .mark_rule(color=TEXT, strokeDash=[4, 4])
        .encode(x="date:T")
    )


def network_chart(
    result: runner.RunResult, snapshot: pd.DataFrame, day: pd.Timestamp, tree: bool
) -> alt.LayerChart:
    """Every zone and its link on one day."""
    nodes, lines = runner.network_layout(result.trace.zones, result.zone_hubs, tree)
    lines["connection"] = runner.line_states(result, lines, day)
    nodes = nodes.merge(snapshot, left_on="name", right_on="zone", how="left")
    is_zone = nodes["kind"] == "zone"
    age = nodes["data age (days)"].fillna(0).astype(int).astype(str)
    nodes["label"] = np.where(is_zone, nodes["name"] + "  " + age + "d", nodes["name"])
    if not result.server_up[day]:
        nodes.loc[nodes["kind"] == "office", "label"] = "Central office (SERVER DOWN)"
    # Zone names sit just outside their circle; office and hub names just below their square
    labels = nodes.assign(
        x=nodes["x"] * np.where(is_zone, 1.17, 1.0),
        y=nodes["y"] * np.where(is_zone, 1.17, 1.0) - np.where(is_zone, 0, 0.09),
    )
    # Each layer gets only the columns it uses (the office and hubs have no zone numbers)
    labels = labels[["x", "y", "label"]]
    centres_table = nodes.loc[~is_zone, ["name", "x", "y"]]

    hidden = alt.Axis(labels=False, ticks=False, grid=False, title=None, domain=False)
    x = alt.X("x:Q", axis=hidden, scale=alt.Scale(domain=[-1.5, 1.5]))
    y = alt.Y("y:Q", axis=hidden, scale=alt.Scale(domain=[-1.3, 1.3]))
    dash = alt.StrokeDash(
        "connection:N",
        scale=alt.Scale(
            domain=list(CONNECTION_DASH), range=list(CONNECTION_DASH.values())
        ),
        legend=None,
    )
    links = (
        alt.Chart(lines)
        .mark_rule(strokeWidth=2)
        .encode(
            x=x,
            y=y,
            x2="x2:Q",
            y2="y2:Q",
            color=_connection_color("Link today"),
            strokeDash=dash,
            tooltip=["from:N", "to:N", "connection:N"],
        )
    )
    age_color = alt.Color(
        "data age (days):Q",
        scale=alt.Scale(scheme="blues", domain=[0, 21], clamp=True),
        legend=alt.Legend(title="Data age (days)", orient="bottom"),
    )
    zones = (
        alt.Chart(nodes.loc[is_zone, ["x", "y", *snapshot.columns]])
        .mark_circle(size=280, stroke="white", strokeWidth=2, opacity=1)
        .encode(
            x=x,
            y=y,
            color=age_color,
            tooltip=[
                f"{column}:N"
                if column in ("zone", "province", "connection", "synced today")
                else f"{column}:Q"
                for column in snapshot.columns
            ],
        )
    )
    centres = (
        alt.Chart(centres_table)
        .mark_square(size=420, color=TEXT)
        .encode(x=x, y=y, tooltip=["name:N"])
    )
    names = (
        alt.Chart(labels)
        .mark_text(fontSize=11, color=TEXT)
        .encode(x=x, y=y, text="label:N")
    )
    return (
        (links + zones + centres + names)
        .properties(height=640)
        .resolve_scale(color="independent")
    )


def cases_chart(history: pd.DataFrame, day: pd.Timestamp) -> alt.LayerChart:
    """One zone's true cases, the office's view and the forecast over time."""
    scale = alt.Scale(domain=list(LINE_COLORS), range=list(LINE_COLORS.values()))
    lines = (
        alt.Chart(history)
        .mark_line(strokeWidth=2)
        .encode(
            x=_date_axis(),
            y=_value_axis("cases (7-day total):Q", "cases, 7-day total"),
            color=alt.Color(
                "line:N", scale=scale, legend=alt.Legend(title=None, orient="top")
            ),
            tooltip=[
                DATE_TOOLTIP,
                "line:N",
                alt.Tooltip("cases (7-day total):Q", format=".1f"),
            ],
        )
    )
    return (lines + _day_marker(day)).properties(height=300)


def age_chart(timeline: pd.DataFrame, day: pd.Timestamp) -> alt.LayerChart:
    """How old the office's data for one zone was each day."""
    area = (
        alt.Chart(timeline)
        .mark_area(color="#257de0", opacity=0.6, line={"color": "#257de0"})
        .encode(
            x=_date_axis(),
            y=_value_axis("data age (days):Q", "data age, days"),
            tooltip=[DATE_TOOLTIP, "data age (days):Q", "connection:N"],
        )
    )
    return (area + _day_marker(day)).properties(height=160)


def connection_strip(timeline: pd.DataFrame, day: pd.Timestamp) -> alt.LayerChart:
    """One zone's connection each day, as a coloured strip."""
    # One row with an axis title ("link") like the charts above, so its left edge lines up with theirs
    lane = alt.Y(
        "lane:N",
        title="link",
        axis=alt.Axis(
            minExtent=LEFT_AXIS_WIDTH, labels=False, ticks=False, domain=False
        ),
    )
    strip = (
        alt.Chart(timeline.assign(lane=""))
        .mark_rect()
        .encode(
            x=_date_axis(),
            x2="end:T",
            y=lane,
            color=_connection_color("Connection"),
            tooltip=[DATE_TOOLTIP, "connection:N"],
        )
        .transform_calculate(end="datum.date + 86400000")
    )  # each day's block is one day (in milliseconds) wide
    return (strip + _day_marker(day)).properties(height=40)
