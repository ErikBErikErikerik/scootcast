"""Shows "A real day in St. Gallen" on Home: the measured scooters of one day.

The replay plays one day hour by hour (one second per hour), so one sees how
the scooters move through the city. Any day since the start of the collection
(2026-11-02) can be chosen; the default is today up to the current hour. A
slider picks one hour by hand. It is measured data, not a forecast.

The app reads data/ directly, but only the two files of the chosen day
(analysis/load_data.read_day). It does not use iter_snapshots, because that
goes through all files of St. Gallen (about 92 MB) and would make the page far
too slow. For each hour the first saved snapshot is shown; usually that is
the one at :00, but on a few days the :00 snapshot is missing and :10 is used.
New data only appears after `git pull`, because the bot commits it to GitHub.

The map is a smooth heatmap like a rain radar: the cells flow into each other
from yellow (few scooters) to dark red (many). It only looks finer than our
data. We store just the number of scooters per 200 m cell (centre point), so
the smoothing spreads each cell's count around its centre; no detail below
200 m is real. The map centre comes from components/heatmap.py.

The colour scale is fixed for all hours and days (COLOR_DOMAIN). Without it deck.gl
rescales every frame so that its own maximum is dark red, and 03:00 would look
just as "hot" as 08:00. The weight of a cell stops growing at MAX_COUNT = 10,
because 90 % of the cells hold at most 4 scooters and 99 % at most 11
(maximum 24). Without this cap a few collection points would turn red and the
many cells with 1-4 scooters would disappear.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03 and reviewed by Moritz. The brighter colour and the
progress bar during Play were added with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03. The switch to a smooth HeatmapLayer (yellow to red)
was written with Claude Code (model Claude Opus 5.5, Anthropic) on 2026-12-03.
Choosing any day (read_day, is_scooter, count_per_hour, add_coordinates,
hours_with_data, hours_to_show, load_day) was written with Claude Code (model
Claude Opus 5.5, Anthropic) on 2026-12-03; is_scooter, count_per_hour and
add_coordinates moved here from model/build_replay.py.
"""

import sys
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pydeck as pdk
import streamlit as st

from components.heatmap import ST_GALLEN

# analysis/ and collector/ are plain folders, not packages, so they are put on
# the import path like in services/forecast.py.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "analysis"))
sys.path.insert(0, str(PROJECT_DIR / "collector"))

from load_data import read_day  # noqa: E402
from collect import cell_center  # noqa: E402

CITY = "st_gallen"
LOCAL_TIME = ZoneInfo("Europe/Zurich")

# First day of the collection; the data starts on its evening.
FIRST_DAY = date(2026, 11, 2)

# Columns of the table that make_deck draws.
COLUMNS = ["hour", "cell_id", "lat", "lon", "count"]

# Colours of the heatmap as [red, green, blue], from few scooters (yellow)
# to many scooters (dark red). Values chosen by Erik.
COLOR_RANGE = [[255, 255, 178], [254, 204, 92], [253, 141, 60], [240, 59, 32], [189, 0, 38]]

# How far (in screen pixels) one cell is smeared out. Large enough that
# neighbouring 200 m cells flow into each other at zoom 13.
RADIUS_PIXELS = 50

# Fixed colour scale [min, max] in weight units for every hour, so that the
# frames of the animation can be compared. Found by trying it out.
COLOR_DOMAIN = [1, 20]

# From this many scooters on, a cell gets no more weight.
MAX_COUNT = 10

# Shown under the map, because on the forecast heatmap red means "low chance".
LEGEND = "More e-scooters: yellow → red"

def is_scooter(vehicle_type_id):
    """Return True if a vehicle type id like "dott_st-gallen:dott_scooter" is a scooter."""
    return "scooter" in vehicle_type_id


def count_per_hour(rows, day):
    """Count the scooters per (hour, cell) in the first snapshot of each hour.

    rows = snapshot dicts as read_day returns them (local "time", int "count").
    Usually the first snapshot of an hour is the one at :00. On a few days it
    is missing and the one at :10 comes first, so "first" is used instead of
    "exactly :00". The first time of each hour is searched among ALL rows of
    the day (also bicycles), because every row of a snapshot has the same time.

    Only rows of the given day and of a scooter type are counted. Several rows
    of one cell (two providers or types) are added up. Returns a DataFrame with
    the columns hour, cell_id and count, only count > 0, sorted by hour and cell_id.
    """
    rows = [row for row in rows if row["time"].date() == day]

    # Step 1: {hour: earliest time in this hour}.
    first_time = {}
    for row in rows:
        hour = row["time"].hour
        if hour not in first_time or row["time"] < first_time[hour]:
            first_time[hour] = row["time"]

    # Step 2: keep only the scooter rows of exactly that first snapshot.
    kept = []
    for row in rows:
        snapshot_time = row["time"]
        if snapshot_time != first_time[snapshot_time.hour] or not is_scooter(row["vehicle_type_id"]):
            continue
        kept.append({"hour": snapshot_time.hour, "cell_id": row["cell_id"], "count": row["count"]})

    # columns=... keeps the three columns even if no row was kept.
    df = pd.DataFrame(kept, columns=["hour", "cell_id", "count"])
    # groupby makes hour and cell_id the index; reset_index turns them back into columns.
    df = df.groupby(["hour", "cell_id"])["count"].sum().reset_index()
    df = df[df["count"] > 0]
    return df.sort_values(["hour", "cell_id"]).reset_index(drop=True)


def add_coordinates(df):
    """Add the lat and lon of each cell's center and order the columns like COLUMNS."""
    df = df.copy()
    centers = [cell_center(cell_id) for cell_id in df["cell_id"]]
    df["lat"] = [lat for lat, lon in centers]
    df["lon"] = [lon for lat, lon in centers]
    return df[COLUMNS]


def hours_with_data(rows):
    """Return the sorted hours (0-23) that have at least one saved snapshot.

    An hour without any row was not collected (or lies in an outage). Then the
    app shows "No data for this hour" instead of an empty map that would look
    like "no scooters".
    """
    return sorted({row["time"].hour for row in rows})


def hours_to_show(day, now):
    """Return the hours the slider offers: until now for today, else all 24.

    now is a parameter instead of being read inside, so a test can give a fixed
    time; the app passes datetime.now(LOCAL_TIME).
    """
    if day == now.date():
        return list(range(now.hour + 1))
    return list(range(24))


def count_to_weight(count):
    """Return the heatmap weight of a cell with `count` scooters, capped at MAX_COUNT."""
    return min(count, MAX_COUNT)


def frame_title(day, hour, total):
    """Return the heading of one frame, e.g. "Thursday 19 November 2026, 08:00: 410 e-scooters".

    day.day instead of the format code %-d, because %-d does not work on Windows.
    """
    return f"{day:%A} {day.day} {day:%B %Y}, {hour:02d}:00: {total} e-scooters"


@st.cache_data(ttl=600)
def load_day(day):
    """Read one day from data/ and return (cells per hour, hours with data).

    Cached by Streamlit for 10 minutes (ttl=600) per day, so moving the slider
    does not read the files again, but new snapshots of today still appear.
    """
    rows = read_day(CITY, day)
    return add_coordinates(count_per_hour(rows, day)), hours_with_data(rows)


def make_deck(cells):
    """Build the map of one hour as a pydeck Deck with a smooth HeatmapLayer.

    cells = the rows of one hour as load_day returns them (lat, lon, count).
    Each cell centre counts with the weight count_to_weight(count); the colours
    use the fixed COLOR_DOMAIN, so all hours share one scale. A HeatmapLayer
    cannot show a tooltip, so there is none.
    Slider and Play both use this function, so every frame looks the same.
    """
    # Work on a copy, so the cached DataFrame from load_day is not changed.
    cells = cells.copy()
    cells["weight"] = cells["count"].apply(count_to_weight)

    # EXTERNAL: pydeck (deck.gl for Python), HeatmapLayer.
    layer = pdk.Layer(
        "HeatmapLayer",
        data=cells,
        get_position="[lon, lat]",      # deck.gl wants longitude first
        get_weight="weight",
        radius_pixels=RADIUS_PIXELS,
        color_range=COLOR_RANGE,
        color_domain=COLOR_DOMAIN,      # same colour scale for every hour
        aggregation="SUM",
    )
    view = pdk.ViewState(latitude=ST_GALLEN[0], longitude=ST_GALLEN[1], zoom=13)
    return pdk.Deck(layers=[layer], initial_view_state=view)


def show_replay():
    """Show the replay section on Home: day picker, hour slider, Play button and map.

    The day defaults to today; then only the hours until now can be chosen.
    Hours without any snapshot show "No data for this hour" instead of a map.
    During Play a progress bar shows which hour is playing, because the slider
    cannot move along while the loop runs. The bar is removed at the end.
    """
    st.subheader("A real day in St. Gallen")

    now = datetime.now(LOCAL_TIME)
    today = now.date()
    day = st.date_input("Day", value=today, min_value=FIRST_DAY, max_value=today)
    if day == today:
        st.caption(f"Today so far, until {now.hour:02d}:00")

    replay, hours_saved = load_day(day)
    hours = hours_to_show(day, now)

    # Start at 08:00 (morning rush) if that hour is offered, else at the last one.
    start_hour = 8 if 8 in hours else hours[-1]
    hour = st.select_slider("Hour", options=hours, value=start_hour,
                            format_func=lambda h: f"{h:02d}:00")
    play = st.button("▶️ Play")

    # A placeholder that every frame overwrites, so the map does not appear
    # once per hour below each other.
    frame = st.empty()

    # Streamlit cannot move the slider from inside the running loop without
    # restarting the script, so a progress bar shows the hour during Play.
    if play:
        bar = st.progress(0, text="Playing the day…")

    # Play runs through all offered hours, otherwise only the hour of the slider is drawn.
    for number, h in enumerate(hours if play else [hour], start=1):
        cells = replay[replay["hour"] == h]
        with frame.container():
            if h in hours_saved:
                st.markdown(f"**{frame_title(day, h, cells['count'].sum())}**")
                st.pydeck_chart(make_deck(cells))
            else:
                st.info("No data for this hour")
        if play:
            # st.progress wants a number from 0 to 1; the last hour gives len/len = 1.0.
            bar.progress(number / len(hours), text=f"Playing {h:02d}:00")
            time.sleep(1)

    if play:
        bar.empty()

    st.caption(LEGEND)
    st.caption("Measured data from our own collection, smoothed between 200 m cells. Not a forecast.")
