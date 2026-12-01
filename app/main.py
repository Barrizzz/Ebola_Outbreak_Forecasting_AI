# To run:
#     .venv\Scripts\streamlit run app\main.py
#
#   Sidebar  1 Outbreak data        built-in DRC Ebola data, or upload your own
#            2 Network              sync setup, seed, how good connections are
#            3 Cut zones            cut a zone off, or leave it phone signal only
#            4 Scheduled outages    blackouts and server failures on chosen dates
#            5 Connectivity file    upload a day-by-day connection file
#            6 Who decides syncs?   no budget, a fixed rule, or the trained DQN
#
#   Tabs     Network     the zones and their links on the chosen day
#            One zone    one zone's cases, data age and connection over time
#            Compare     all setups, or all sync policies, side by side
#
# Streamlit re-runs this file from top to bottom after every click. The slow
# simulation is cached (cached_run), so it only re-runs when a sidebar choice
# changes; moving the day slider is instant.
#
# The work is split over three files:
#   app/runner.py   runs the simulation and makes the tables
#   app/charts.py   turns those tables into the pictures
#   app/main.py     (this file) the sidebar and the screen layout

from __future__ import annotations

import datetime
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import charts  # noqa: E402
import runner  # noqa: E402

st.set_page_config(page_title="Outbreak sync simulator", layout="wide")

# Hide Streamlit's own "running" indicator at the top right (it cycles through
# little animated icons). Instead, every slow step below shows a plain spinning
# circle with a message saying what it is doing.
st.markdown('<style>[data-testid="stStatusWidget"] {display: none;}</style>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached steps (only re-run when their inputs change)
# ---------------------------------------------------------------------------

# Where the outbreak data lives: the built-in file, or your upload saved to disk.
@st.cache_data(show_spinner=False)
def data_path_for(upload: bytes | None) -> Path:
    return runner.DEFAULT_DATA if upload is None else runner.save_upload(upload)


@st.cache_data(show_spinner="Reading the outbreak data...")
def cached_zones(data_path: Path, provinces: tuple[str, ...]) -> dict[str, str]:
    return runner.zones_in(data_path, list(provinces))


# The simulation itself. The settings arrive as one JSON string so Streamlit
# can tell when anything changed.
@st.cache_data(show_spinner="Simulating the outbreak day by day...")
def cached_run(settings_json: str, data_path: Path, connectivity: bytes | None) -> runner.RunResult:
    table = pd.read_csv(io.BytesIO(connectivity)) if connectivity else None
    return runner.run(json.loads(settings_json), data_path, table)


# Run several versions one after another for the Compare tab, with a progress
# bar saying which run it is on. `variants` is a list of (name, settings); the
# data, connectivity file and forecaster are the ones chosen in the sidebar.
# Returns one row of headline numbers per version.
def compare_runs(variants: list[tuple[str, dict]], data_path: Path, connectivity_bytes: bytes | None, forecaster: str) -> pd.DataFrame:
    rows, progress = [], st.progress(0.0)
    for step, (name, variant) in enumerate(variants):
        progress.progress(step / len(variants), text=f"Running {step + 1} of {len(variants)}: {name}")
        run = cached_run(json.dumps(variant, sort_keys=True, default=str), data_path, connectivity_bytes)
        rows.append(runner.headline(name, run.scores, forecaster))
    progress.empty()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sidebar: every choice ends up in the `settings` dictionary
# ---------------------------------------------------------------------------

st.sidebar.title("Outbreak sync simulator")
st.sidebar.caption("Change anything below; the results on the right update.")

# 1 Outbreak data
st.sidebar.header("1  Outbreak data")
source = st.sidebar.radio("Data", ["DRC Ebola 2018-2020 (built in)", "Upload my own"], label_visibility="collapsed")
upload = None
if source == "Upload my own":
    file = st.sidebar.file_uploader("HDX health-zone CSV", type="csv", help="Same layout as data/raw/MOH-By-Health-Zone.csv: report_date, province, health_zone, total_cases, total_deaths, with the HXL tag row under the header.")
    if file is None:
        st.info("Upload an outbreak CSV in the sidebar, or switch back to the built-in data.")
        st.stop()
    upload = file.getvalue()
data_path = data_path_for(upload)
all_provinces = runner.provinces_in(data_path)
default_provinces = [p for p in runner.DEFAULT_PROVINCES if p in all_provinces] or all_provinces
provinces = st.sidebar.multiselect("Provinces to include", all_provinces, default=default_provinces)
if not provinces:
    st.warning("Pick at least one province.")
    st.stop()
zone_hubs = cached_zones(data_path, tuple(provinces))
targets = sorted(zone_hubs) + sorted(set(zone_hubs.values()))  # anything you can cut: a zone or a whole province

# 2 Network
st.sidebar.header("2  Network")
setup = st.sidebar.selectbox("Sync setup", list(runner.SETUPS), format_func=runner.SETUPS.get, help="Star: zones send straight to the central office. Tree: zones send to their province hub, which forwards the data a day later. SMS: on days with phone signal only, a zone texts its case count.")
seed = st.sidebar.number_input("Seed (which random network)", min_value=0, value=0, step=1, help="The same seed always gives the same outages, so you can compare setups fairly.")
internet = st.sidebar.slider("Chance of internet on a day", 0.0, 1.0, (0.3, 0.9), 0.05, help="Each zone draws its own chance from this range.")
phone = st.sidebar.slider("Chance of phone signal on a day without internet", 0.0, 1.0, (0.4, 0.8), 0.05)
spells = st.sidebar.checkbox("Random outage spells (short, medium, long)", value=True, help="Each zone also loses all connection for 1-2 days about 6 times a year, 3-7 days 3 times a year, and 14-30 days once a year.")
delay = st.sidebar.slider("Clinic reporting delay (mean days)", 0.0, 7.0, 3.0, 0.5, help="Clinics report cases to their zone a few days late, before any network problem.")

# 3 Cut zones
st.sidebar.header("3  Cut zones")
dead = st.sidebar.multiselect("Cut off completely", targets, help="No connection at all for the whole outbreak.")
phone_only = st.sidebar.multiselect("Phone signal only", targets, help="Never internet; SMS works in the SMS setups.")
full = st.sidebar.multiselect("Internet every day", targets)

# 4 Scheduled outages
st.sidebar.header("4  Scheduled outages")
st.sidebar.caption("Add, edit or delete rows. Targets: zone or province names, comma separated (blackouts only).")
default_events = pd.DataFrame(
    {
        "type": ["Blackout", "Server failure"],
        "targets": ["Beni, Kalunguta, Mabalako, Mutwanga, Oicha", ""],
        "start": [datetime.date(2018, 9, 22), datetime.date(2019, 4, 8)],
        "days": [4, 7],
    }
)
if source != "DRC Ebola 2018-2020 (built in)":
    default_events = default_events.iloc[0:0]
events = st.sidebar.data_editor(
    default_events,
    num_rows="dynamic",
    width="stretch",
    hide_index=True,
    column_config={
        "type": st.column_config.SelectboxColumn("type", options=["Blackout", "Server failure"], required=True),
        "start": st.column_config.DateColumn("start", required=True),
        "days": st.column_config.NumberColumn("days", min_value=1, step=1, required=True),
    },
)

# 5 Connectivity file
st.sidebar.header("5  Connectivity file")
st.sidebar.caption("Optional. A CSV with columns date, zone, level (none / phone / internet). Only the rows you include are changed. Download this run's file below, edit it, and upload it.")
connectivity_file = st.sidebar.file_uploader("Connectivity CSV", type="csv", label_visibility="collapsed")
download_box = st.sidebar.container()

# 6 Who decides syncs?
st.sidebar.header("6  Who decides which zones sync?")
policy = st.sidebar.selectbox("Sync policy", runner.policy_choices(), index=0, help="With a budget the office can sync only a few zones a day. A fixed rule or the trained DQN picks which ones, and by internet or SMS.")
budget = st.sidebar.slider("Budget: zones synced per day", 1, len(zone_hubs), min(4, len(zone_hubs)), disabled=policy == runner.NO_BUDGET)
forecaster = st.sidebar.radio("Forecaster shown", list(runner.FORECASTERS), format_func=runner.FORECASTERS.get)

settings = {
    "provinces": provinces,
    "setup": setup,
    "seed": int(seed),
    "internet": list(internet),
    "phone": list(phone),
    "spells": spells,
    "delay_mean": delay,
    "dead": dead,
    "phone_only": phone_only,
    "full": full,
    "events": events.dropna(subset=["type", "start", "days"]).to_dict("records"),
    "policy": policy,
    "budget": int(budget),
}


# ---------------------------------------------------------------------------
# Run (or fetch from the cache)
# ---------------------------------------------------------------------------

connectivity_bytes = connectivity_file.getvalue() if connectivity_file else None
try:
    result = cached_run(json.dumps(settings, sort_keys=True, default=str), data_path, connectivity_bytes)
except ValueError as problem:  # a typo in a target or the connectivity file: say what is wrong
    st.error(f"Cannot run these settings: {problem}")
    st.stop()

download_box.download_button("Download this run's connectivity", runner.connectivity_csv(result), "connectivity.csv", "text/csv")
trace = result.trace
scores = result.scores


# ---------------------------------------------------------------------------
# Headline numbers over the whole outbreak
# ---------------------------------------------------------------------------

st.subheader(f"{runner.SETUPS[setup]}  ·  {policy}" + (f"  ·  budget {budget}/day" if policy != runner.NO_BUDGET else ""))
columns = st.columns(5)
columns[0].metric("Data age (average)", f"{scores['aoi_mean']:.1f} days", help="Age of information: days since the newest data the office holds for a zone, averaged over zones and days.")
columns[1].metric("Forecast error (WIS)", f"{scores[f'wis_{forecaster}']:.3f}", help="Weighted interval score of the 1-week forecasts. Lower is better; predicting zero every time scores 1.249 on the built-in data.")
columns[2].metric("Detection delay", f"{scores['detection_delay_mean']:.1f} days", help="Days from a real rise in cases until the office's own data shows it (rises it saw).")
columns[3].metric("Rises seen within 7 days", f"{scores['detected_within_7_days']:.0%}", help="The 7-1-7 target: detect within 7 days. Missed rises count as failures here.")
columns[4].metric("Rises missed", f"{int(scores['missed_rises'])} of {int(scores['rises'])}", help="Rises the office had still not seen 28 days later.")

# The day slider: everything in the Network tab shows this day
dates = trace.dates
peak = dates[int(np.argmax(runner.rolling7(trace.truth).sum(axis=1)))]
day = pd.Timestamp(st.slider("Day", dates[0].date(), dates[-1].date(), peak.date(), datetime.timedelta(days=1), format="YYYY-MM-DD"))

network_tab, zone_tab, compare_tab = st.tabs(["Network", "One zone", "Compare"])


# ---------------------------------------------------------------------------
# Network tab: every zone (node) and its link on the chosen day
# ---------------------------------------------------------------------------

with network_tab:
    snapshot = runner.zone_snapshot(result, day, forecaster)
    counts = snapshot["connection"].value_counts()
    server = "up" if result.server_up[day] else "DOWN"
    st.markdown(
        f"**{day.date()}** · {counts.get('internet', 0)} zones on internet, {counts.get('phone only', 0)} phone only, "
        f"{counts.get('cut', 0)} cut · server **{server}** · {int(snapshot['synced today'].sum())} zones synced today"
    )
    tree = setup in ("relay", "relay_sms")
    st.altair_chart(charts.network_chart(result, snapshot, day, tree), width="stretch")
    st.caption("Each circle is a health zone, labelled with how many days old the office's data for it is (darker = staler). Each line is its link today. Hover for details.")

    st.markdown("**Zones on this day**")
    st.dataframe(snapshot, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# One zone tab: a zone's cases, data age and connection over the outbreak
# ---------------------------------------------------------------------------

with zone_tab:
    busiest = trace.zones[int(np.argmax(trace.truth.sum(axis=0)))]
    zone = st.selectbox("Zone", sorted(trace.zones), index=sorted(trace.zones).index(busiest))
    st.markdown(f"**Cases in {zone}** · when the orange line drops below the blue one, the office is missing cases")
    st.altair_chart(charts.cases_chart(runner.zone_history(result, zone, forecaster), day), width="stretch")
    st.markdown(f"**How old the office's data for {zone} was, and its connection each day**")
    timeline = runner.zone_timeline(result, zone)
    st.altair_chart(charts.age_chart(timeline, day), width="stretch")
    st.altair_chart(charts.connection_strip(timeline, day), width="stretch")


# ---------------------------------------------------------------------------
# Compare tab: the same outages, different setups or policies
# ---------------------------------------------------------------------------

with compare_tab:
    st.markdown("Run several versions on **exactly the same outages** (same seed and sidebar settings) and compare them. Each run takes a few seconds; finished runs are remembered.")
    left, right = st.columns(2)
    if left.button("Compare the four setups (no budget)"):
        variants = [(runner.SETUPS[name], {**settings, "setup": name, "policy": runner.NO_BUDGET}) for name in ["ideal", "direct", "sms", "relay", "relay_sms"]]
        st.session_state["compare"] = ("Setups, no budget", compare_runs(variants, data_path, connectivity_bytes, forecaster))
    if right.button(f"Compare every sync policy ({runner.SETUPS[setup]}, budget {budget}/day)"):
        variants = [(name, {**settings, "policy": name}) for name in runner.policy_choices()]
        st.session_state["compare"] = (f"Sync policies, {runner.SETUPS[setup]}, budget {budget}/day", compare_runs(variants, data_path, connectivity_bytes, forecaster))
    if "compare" in st.session_state:
        title, table = st.session_state["compare"]
        st.markdown(f"**{title}** (lower is better, except rises seen within 7 days)")
        st.dataframe(table, hide_index=True, width="stretch")
