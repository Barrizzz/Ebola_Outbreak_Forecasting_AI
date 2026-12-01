# What this file is for -------------------------------------------------------
# The three pictures the tool draws. Each function takes tables made by
# app/runner.py and returns an Altair chart; app/main.py puts it on screen.
#
#   network_chart()  Network tab: every zone as a circle, its link as a line
#   cases_chart()    One zone tab: true cases vs the office's view vs the forecast
#   age_chart()      One zone tab: how old the office's data was each day
#   connection_strip()  One zone tab: the zone's connection each day
#
# Colours: data age goes from light (fresh) to dark (stale) blue. A connection
# is grey (internet), yellow (phone only) or red (cut), always with its own line
# style as well, so nothing depends on colour alone.

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

import runner

CONNECTION_COLORS = {"internet": "#9c9c9c", "phone only": "#f2a600", "cut": "#ec4647"}
CONNECTION_DASH = {"internet": [1, 0], "phone only": [6, 4], "cut": [2, 3]}
LINE_COLORS = {"true cases": "#257de0", "office's view": "#f47230", "forecast (made 7 days earlier)": "#00b894"}
TEXT = "#191919"


def _connection_color(title: str) -> alt.Color:
    # The same colour key for connections everywhere in the tool
    scale = alt.Scale(domain=list(CONNECTION_COLORS), range=list(CONNECTION_COLORS.values()))
    return alt.Color("connection:N", scale=scale, legend=alt.Legend(title=title, orient="bottom"))


# The date axis shared by every chart over time: a label every 3 months,
# written "Jan 2019", "Apr 2019", "Jul 2019", ...
def _date_axis() -> alt.X:
    axis = alt.Axis(format="%b %Y", tickCount={"interval": "month", "step": 3}, labelAngle=0, labelOverlap=True)
    return alt.X("date:T", title=None, axis=axis)


# Dates in tooltips, written "12 Apr 2019"
DATE_TOOLTIP = alt.Tooltip("date:T", title="date", format="%d %b %Y")

# Every chart over time reserves the same width for its left axis, so the
# charts stacked in the One zone tab line up exactly, day for day.
LEFT_AXIS_WIDTH = 40


def _value_axis(field: str, title: str) -> alt.Y:
    return alt.Y(field, title=title, axis=alt.Axis(minExtent=LEFT_AXIS_WIDTH))


def _day_marker(day: pd.Timestamp) -> alt.Chart:
    # A dashed vertical line at the day chosen with the slider
    return alt.Chart(pd.DataFrame({"date": [day]})).mark_rule(color=TEXT, strokeDash=[4, 4]).encode(x="date:T")


# The Network tab picture for one day. The central office is the black square
# in the middle (hub squares too, in a tree setup); every health zone is a
# circle on the ring, coloured and labelled by how old the office's data for it
# is. Each line is the zone's link that day. Hovering a circle shows the zone's
# row from the "Zones on this day" table.
def network_chart(result: runner.RunResult, snapshot: pd.DataFrame, day: pd.Timestamp, tree: bool) -> alt.LayerChart:
    nodes, lines = runner.network_layout(result.trace.zones, result.zone_hubs, tree)
    lines["connection"] = runner.line_states(result, lines, day)
    nodes = nodes.merge(snapshot, left_on="name", right_on="zone", how="left")
    is_zone = nodes["kind"] == "zone"
    age = nodes["data age (days)"].fillna(0).astype(int).astype(str)
    nodes["label"] = np.where(is_zone, nodes["name"] + "  " + age + "d", nodes["name"])
    if not result.server_up[day]:
        nodes.loc[nodes["kind"] == "office", "label"] = "Central office (SERVER DOWN)"
    # Zone names sit just outside their circle; office and hub names just below their square
    labels = nodes.assign(x=nodes["x"] * np.where(is_zone, 1.17, 1.0), y=nodes["y"] * np.where(is_zone, 1.17, 1.0) - np.where(is_zone, 0, 0.09))
    # Each layer gets only the columns it uses (the office and hubs have no zone numbers)
    labels = labels[["x", "y", "label"]]
    centres_table = nodes.loc[~is_zone, ["name", "x", "y"]]

    hidden = alt.Axis(labels=False, ticks=False, grid=False, title=None, domain=False)
    x = alt.X("x:Q", axis=hidden, scale=alt.Scale(domain=[-1.5, 1.5]))
    y = alt.Y("y:Q", axis=hidden, scale=alt.Scale(domain=[-1.3, 1.3]))
    dash = alt.StrokeDash("connection:N", scale=alt.Scale(domain=list(CONNECTION_DASH), range=list(CONNECTION_DASH.values())), legend=None)
    links = alt.Chart(lines).mark_rule(strokeWidth=2).encode(
        x=x, y=y, x2="x2:Q", y2="y2:Q", color=_connection_color("Link today"), strokeDash=dash, tooltip=["from:N", "to:N", "connection:N"]
    )
    age_color = alt.Color("data age (days):Q", scale=alt.Scale(scheme="blues", domain=[0, 21], clamp=True), legend=alt.Legend(title="Data age (days)", orient="bottom"))
    zones = alt.Chart(nodes.loc[is_zone, ["x", "y", *snapshot.columns]]).mark_circle(size=280, stroke="white", strokeWidth=2, opacity=1).encode(
        x=x, y=y, color=age_color, tooltip=[f"{column}:N" if column in ("zone", "province", "connection", "synced today") else f"{column}:Q" for column in snapshot.columns]
    )
    centres = alt.Chart(centres_table).mark_square(size=420, color=TEXT).encode(x=x, y=y, tooltip=["name:N"])
    names = alt.Chart(labels).mark_text(fontSize=11, color=TEXT).encode(x=x, y=y, text="label:N")
    return (links + zones + centres + names).properties(height=640).resolve_scale(color="independent")


# The One zone case chart: three weekly case lines (see runner.zone_history)
# and the chosen day. When orange (office's view) sits below blue (true cases),
# the office is missing cases.
def cases_chart(history: pd.DataFrame, day: pd.Timestamp) -> alt.LayerChart:
    scale = alt.Scale(domain=list(LINE_COLORS), range=list(LINE_COLORS.values()))
    lines = alt.Chart(history).mark_line(strokeWidth=2).encode(
        x=_date_axis(),
        y=_value_axis("cases (7-day total):Q", "cases, 7-day total"),
        color=alt.Color("line:N", scale=scale, legend=alt.Legend(title=None, orient="top")),
        tooltip=[DATE_TOOLTIP, "line:N", alt.Tooltip("cases (7-day total):Q", format=".1f")],
    )
    return (lines + _day_marker(day)).properties(height=300)


# The One zone data age chart: how many days old the office's data for the
# zone was on each day. It drops to 0 on days the zone syncs, and climbs while
# the zone is cut off.
def age_chart(timeline: pd.DataFrame, day: pd.Timestamp) -> alt.LayerChart:
    area = alt.Chart(timeline).mark_area(color="#257de0", opacity=0.6, line={"color": "#257de0"}).encode(
        x=_date_axis(), y=_value_axis("data age (days):Q", "data age, days"), tooltip=[DATE_TOOLTIP, "data age (days):Q", "connection:N"]
    )
    return (area + _day_marker(day)).properties(height=160)


# The coloured strip under the data age chart: the zone's connection on each
# day (grey internet, yellow phone only, red cut).
def connection_strip(timeline: pd.DataFrame, day: pd.Timestamp) -> alt.LayerChart:
    # One row with an axis title ("link") like the charts above, so its left edge lines up with theirs
    lane = alt.Y("lane:N", title="link", axis=alt.Axis(minExtent=LEFT_AXIS_WIDTH, labels=False, ticks=False, domain=False))
    strip = alt.Chart(timeline.assign(lane="")).mark_rect().encode(
        x=_date_axis(), x2="end:T", y=lane, color=_connection_color("Connection"), tooltip=[DATE_TOOLTIP, "connection:N"]
    ).transform_calculate(end="datum.date + 86400000")  # each day's block is one day (in milliseconds) wide
    return (strip + _day_marker(day)).properties(height=40)
