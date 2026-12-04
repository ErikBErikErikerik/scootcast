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

The map is a smooth picture like a rain radar, made by components/smooth_layer.py:
the 200 m cells are blurred into each other and coloured from light orange
(few scooters) to dark red (many). The picture lies on the map as a
BitmapLayer at fixed coordinates. The earlier HeatmapLayer measured its radius
in screen pixels and fell apart into single dots when one zoomed in; the
picture stays smooth at every zoom level. It only looks finer than our data:
we store just the number of scooters per 200 m cell, so no detail below 200 m
is real. The map centre comes from components/heatmap.py.

The colour scale is fixed for all hours and days (replay_colors in
smooth_layer.py): the colour is fully dark red from REPLAY_FULL scooters on,
so 03:00 does not look as "hot" as 08:00, and a few collection points with up
to 24 scooters cannot push the many cells with 1-4 scooters out of sight.
Alpha never goes above MAX_ALPHA (about 65 %), so the streets stay visible.
The picture of each day uses one fixed extent (all cells of the day), so it
does not jump while the day plays. Each picture is cached per (day, hour).

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03 and reviewed by Moritz. The brighter colour and the
progress bar during Play were added with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03. The switch to a smooth HeatmapLayer (yellow to red)
was written with Claude Code (model Claude Opus 5.5, Anthropic) on 2026-12-03.
Choosing any day (read_day, is_scooter, count_per_hour, add_coordinates,
hours_with_data, hours_to_show, load_day) was written with Claude Code (model
Claude Opus 5.5, Anthropic) on 2026-12-03; is_scooter, count_per_hour and
add_coordinates moved here from model/build_replay.py. The switch to the
smooth picture of components/smooth_layer.py (frame_image, make_deck with a
BitmapLayer, fixed extent per day, new colours and legend, progress bar above
the map) was written with Claude Code (model Claude Opus 5.5, Anthropic) on
2026-12-04.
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
from components.smooth_layer import grid_extent, replay_colors, smooth_image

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

# Shown under the map, because on the forecast heatmap the colours mean a chance,
# not a number of scooters. Erik's wording.
LEGEND = "🔴 E-scooters measured at this hour, darker = more"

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


def frame_title(day, hour, total):
    """Return the heading of one frame, e.g. "Thursday 19 November 2026, 08:00: 410 e-scooters".

    day.day instead of the format code %-d, because %-d does not work on Windows.
    """
    return f"{day:%A} {day.day} {day:%B %Y}, {hour:02d}:00: {total} e-scooters"


@st.cache_data(ttl=600)
def load_day(day):
    """Read one day from data/ and return (cells per hour, hours with data, day extent).

    The day extent is grid_extent() of every cell_id saved on this day (also
    bicycles), so all pictures of the day cover the same area and the map
    does not jump while it plays. It is None if the day has no data at all;
    then hours_with_data is empty and no picture is drawn.

    Cached by Streamlit for 10 minutes (ttl=600) per day, so moving the slider
    does not read the files again, but new snapshots of today still appear.
    """
    rows = read_day(CITY, day)
    cell_ids = {row["cell_id"] for row in rows}
    day_extent = grid_extent(cell_ids) if cell_ids else None
    return add_coordinates(count_per_hour(rows, day)), hours_with_data(rows), day_extent


@st.cache_data(ttl=600)
def frame_image(day, hour):
    """Return (url, bounds) of the smooth picture of one hour, cached per (day, hour).

    Only called for hours with data, so the day extent is never None here.
    The cache key is (day, hour), two small values, instead of a DataFrame.
    Blurring takes a moment, so Play runs smoothly the second time.
    """
    replay, _, day_extent = load_day(day)
    cells = replay[replay["hour"] == hour]
    return smooth_image(cells, "count", replay_colors, extent=day_extent)


def make_deck(url, bounds):
    """Build the map of one hour as a pydeck Deck with the picture as a BitmapLayer.

    url = "data:image/png;base64,..." and bounds = [west, south, east, north],
    as frame_image returns them. A BitmapLayer has no tooltip, so there is none.
    Slider and Play both use this function, so every frame looks the same.
    """
    # EXTERNAL: pydeck (deck.gl for Python), BitmapLayer. pdk.types.String keeps
    # the data: URL a plain string; otherwise pydeck reads it as a formula.
    layer = pdk.Layer(
        "BitmapLayer",
        id="replay",
        image=pdk.types.String(url),
        bounds=bounds,
    )
    view = pdk.ViewState(latitude=ST_GALLEN[0], longitude=ST_GALLEN[1], zoom=13)
    return pdk.Deck(layers=[layer], initial_view_state=view)


def show_replay():
    """Show the replay section on Home: day picker, hour slider, Play button and map.

    The day defaults to today; then only the hours until now can be chosen.
    Hours without any snapshot show "No data for this hour" instead of a map.
    During Play a progress bar above the map shows which hour is playing,
    because the slider cannot move along while the loop runs. The bar is
    removed at the end.
    """
    st.subheader("A real day in St. Gallen")

    now = datetime.now(LOCAL_TIME)
    today = now.date()
    day = st.date_input("Day", value=today, min_value=FIRST_DAY, max_value=today)
    if day == today:
        st.caption(f"Today so far, until {now.hour:02d}:00")

    replay, hours_saved, _ = load_day(day)
    hours = hours_to_show(day, now)

    # Start at 08:00 (morning rush) if that hour is offered, else at the last one.
    start_hour = 8 if 8 in hours else hours[-1]
    hour = st.select_slider("Hour", options=hours, value=start_hour,
                            format_func=lambda h: f"{h:02d}:00")
    play = st.button("▶️ Play")

    # Two placeholders, created in this order, so the bar always stands above
    # the map. Streamlit draws elements in the order they are created; st.empty()
    # reserves a place that can be filled (and refilled) later.
    # Streamlit cannot move the slider from inside the running loop without
    # restarting the script, so the bar shows the hour during Play.
    bar = st.empty()
    # Every frame overwrites this one, so the map does not appear once per hour below each other.
    frame = st.empty()

    if play:
        bar.progress(0, text="Playing the day…")

    # Play runs through all offered hours, otherwise only the hour of the slider is drawn.
    for number, h in enumerate(hours if play else [hour], start=1):
        cells = replay[replay["hour"] == h]
        with frame.container():
            if h in hours_saved:
                st.markdown(f"**{frame_title(day, h, cells['count'].sum())}**")
                url, edges = frame_image(day, h)
                st.pydeck_chart(make_deck(url, edges))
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
