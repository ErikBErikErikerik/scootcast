"""Shows "A real day in St. Gallen" on Home: the measured scooters of one day.

The replay plays one day snapshot by snapshot, i.e. every 10 minutes
(SECONDS_PER_FRAME per picture), so one sees how the scooters move through
the city. Any day since the start of the collection (2026-11-02) can be
chosen; the default is today up to the last saved snapshot. A slider picks
one time by hand. It is measured data, not a forecast.

The app reads data/ directly, but only the two files of the chosen day
(analysis/load_data.read_day). It does not use iter_snapshots, because that
goes through all files of St. Gallen (about 92 MB) and would make the page far
too slow. The slider and Play offer only the times that really have a saved
snapshot (snapshot_times). Gaps (a missed run of the bot, an outage from
analysis/outages.csv) are simply not in the list and are skipped while
playing, instead of showing an empty map that would look like "no scooters".
New data only appears after `git pull`, because the bot commits it to GitHub.

Against flickering during Play the map has two picture layers, "even" and
"odd". When the next picture arrives, only one layer gets it and is drawn on
top; the other keeps its old picture (same URL, so the browser does not load
it again) and lies below. While the new picture loads, the old one is still
visible underneath, so the map never goes blank between two frames. With only
one layer, every frame would remove the old picture before the new one is
ready, and the map would blink. This was Erik's tested solution.

The map is a smooth picture like a rain radar, made by components/smooth_layer.py:
the 200 m cells are blurred into each other and coloured from light orange
(few scooters) to dark red (many). The picture lies on the map as a
BitmapLayer at fixed coordinates. The earlier HeatmapLayer measured its radius
in screen pixels and fell apart into single dots when one zoomed in; the
picture stays smooth at every zoom level. It only looks finer than our data:
we store just the number of scooters per 200 m cell, so no detail below 200 m
is real. The map centre comes from components/heatmap.py.

The colour scale is fixed for all times and days (replay_colors in
smooth_layer.py): the colour is fully dark red from REPLAY_FULL scooters on,
so 03:00 does not look as "hot" as 08:00, and a few collection points with up
to 24 scooters cannot push the many cells with 1-4 scooters out of sight.
Alpha never goes above MAX_ALPHA (about 65 %), so the streets stay visible.
The picture of each day uses one fixed extent (all cells of the day), so it
does not jump while the day plays. Each picture is cached per (day, time).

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
2026-12-04. The switch to every 10-minute snapshot (count_per_snapshot,
snapshot_times, frame_image per time) and the two layers against flickering
(layer_order, make_deck with a list of pictures) were written with Claude Code
(model Claude Opus 5.5, Anthropic) on 2026-12-04.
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

# Columns of the table of one day (one row per time and cell).
COLUMNS = ["time", "cell_id", "lat", "lon", "count"]

# Seconds each picture stays on screen during Play. 144 snapshots a day give
# about 30 seconds for a whole day.
SECONDS_PER_FRAME = 0.2

# Shown under the map, because on the forecast heatmap the colours mean a chance,
# not a number of scooters. Erik's wording.
LEGEND = "🔴 E-scooters measured at this time, darker = more"

def is_scooter(vehicle_type_id):
    """Return True if a vehicle type id like "dott_st-gallen:dott_scooter" is a scooter."""
    return "scooter" in vehicle_type_id


def count_per_snapshot(rows, day):
    """Count the scooters per (time, cell) in every snapshot of the day.

    rows = snapshot dicts as read_day returns them (local "time", int "count").
    Only rows of the given day and of a scooter type are counted. Several rows
    of one cell at the same time (two providers or types) are added up.
    Returns a DataFrame with the columns time (local datetime), cell_id and
    count, only count > 0, sorted by time and cell_id.
    """
    kept = []
    for row in rows:
        if row["time"].date() != day or not is_scooter(row["vehicle_type_id"]):
            continue
        kept.append({"time": row["time"], "cell_id": row["cell_id"], "count": row["count"]})

    # columns=... keeps the three columns even if no row was kept.
    df = pd.DataFrame(kept, columns=["time", "cell_id", "count"])
    # groupby makes time and cell_id the index; reset_index turns them back into columns.
    df = df.groupby(["time", "cell_id"])["count"].sum().reset_index()
    df = df[df["count"] > 0]
    return df.sort_values(["time", "cell_id"]).reset_index(drop=True)


def add_coordinates(df):
    """Add the lat and lon of each cell's center and order the columns like COLUMNS."""
    df = df.copy()
    centers = [cell_center(cell_id) for cell_id in df["cell_id"]]
    df["lat"] = [lat for lat, lon in centers]
    df["lon"] = [lon for lat, lon in centers]
    return df[COLUMNS]


def snapshot_times(rows):
    """Return the sorted local times that have a saved snapshot, without duplicates.

    Taken from ALL rows (also bicycles): a snapshot with bicycles but no
    scooter is still a real measurement and means "0 scooters". A time without
    any row was not collected (or lies in an outage) and is left out, so the
    slider and Play skip it.
    """
    # A set removes the duplicates (every cell of a snapshot has the same time).
    return sorted({row["time"] for row in rows})


def frame_title(day, t, total):
    """Return the heading of one frame, e.g. "Thursday 19 November 2026, 07:40: 412 e-scooters".

    t is the time of the snapshot (a datetime). day.day instead of the format
    code %-d, because %-d does not work on Windows.
    """
    return f"{day:%A} {day.day} {day:%B %Y}, {t:%H:%M}: {total} e-scooters"


def layer_order(i):
    """Return the two layer ids for frame number i, bottom first and top last.

    Frame 0, 2, 4, ... puts its new picture on "even", frame 1, 3, 5, ... on
    "odd". The layer with the new picture comes last, so it is drawn on top;
    the other one keeps the previous picture underneath.
    """
    if i % 2 == 0:
        return ("odd", "even")
    return ("even", "odd")


@st.cache_data(ttl=600)
def load_day(day):
    """Read one day from data/ and return (cells per snapshot, snapshot times, day extent).

    The day extent is grid_extent() of every cell_id saved on this day (also
    bicycles), so all pictures of the day cover the same area and the map
    does not jump while it plays. It is None if the day has no data at all;
    then the list of snapshot times is empty and no picture is drawn.

    Cached by Streamlit for 10 minutes (ttl=600) per day, so moving the slider
    does not read the files again, but new snapshots of today still appear.
    """
    rows = read_day(CITY, day)
    cell_ids = {row["cell_id"] for row in rows}
    day_extent = grid_extent(cell_ids) if cell_ids else None
    return add_coordinates(count_per_snapshot(rows, day)), snapshot_times(rows), day_extent


@st.cache_data(ttl=600)
def frame_image(day, t):
    """Return (url, bounds) of the smooth picture of one snapshot, cached per (day, time).

    Only called for times with a snapshot, so the day extent is never None here.
    st.cache_data needs arguments it can hash; a date and a datetime work,
    a DataFrame would be slow. Blurring takes a moment, so Play runs smoothly
    the second time.
    """
    replay, _, day_extent = load_day(day)
    cells = replay[replay["time"] == t]
    return smooth_image(cells, "count", replay_colors, extent=day_extent)


def make_deck(images):
    """Build the map as a pydeck Deck with one BitmapLayer per picture.

    images = list of up to two (layer_id, url, bounds), bottom first: the last
    layer in the list is drawn on top. url = "data:image/png;base64,..." and
    bounds = [west, south, east, north], as frame_image returns them. A
    BitmapLayer has no tooltip, so there is none. Slider and Play both use
    this function, so every frame looks the same.
    """
    # EXTERNAL: pydeck (deck.gl for Python), BitmapLayer. pdk.types.String keeps
    # the data: URL a plain string; otherwise pydeck reads it as a formula.
    layers = [
        pdk.Layer("BitmapLayer", id=layer_id, image=pdk.types.String(url), bounds=edges)
        for layer_id, url, edges in images
    ]
    view = pdk.ViewState(latitude=ST_GALLEN[0], longitude=ST_GALLEN[1], zoom=13)
    return pdk.Deck(layers=layers, initial_view_state=view)


def show_replay():
    """Show the replay section on Home: day picker, time slider, Play button and map.

    The day defaults to today; then the slider ends at the last saved
    snapshot. Only times with a snapshot are offered, so gaps are skipped.
    "No data for this time" only appears if the day has no snapshot at all.
    During Play a progress bar above the map shows which time is playing,
    because the slider cannot move along while the loop runs. The bar is
    removed at the end.
    """
    st.subheader("A real day in St. Gallen")

    today = datetime.now(LOCAL_TIME).date()
    day = st.date_input("Day", value=today, min_value=FIRST_DAY, max_value=today)

    replay, times, _ = load_day(day)
    if not times:
        # select_slider cannot be built without options, so stop here.
        st.info("No data for this time")
        return
    if day == today:
        st.caption(f"Today so far, until {times[-1]:%H:%M}")

    # Start at 08:00 (morning rush) if that snapshot exists, else at the last one.
    start = next((t for t in times if t.hour == 8 and t.minute == 0), times[-1])
    chosen = st.select_slider("Time", options=times, value=start,
                              format_func=lambda t: f"{t:%H:%M}")
    play = st.button("▶️ Play")

    # Two placeholders, created in this order, so the bar always stands above
    # the map. Streamlit draws elements in the order they are created; st.empty()
    # reserves a place that can be filled (and refilled) later.
    # Streamlit cannot move the slider from inside the running loop without
    # restarting the script, so the bar shows the time during Play.
    bar = st.empty()
    # Every frame overwrites this one, so the map does not appear once per time below each other.
    frame = st.empty()

    if play:
        bar.progress(0, text="Playing the day…")

    # The picture each layer shows right now: {"even": (url, bounds), "odd": (url, bounds)}.
    shown = {}
    # Play runs through all snapshot times, otherwise only the time of the slider is drawn.
    for i, t in enumerate(times if play else [chosen]):
        # Only the layer of this frame gets the new picture; the other keeps its old one.
        new_layer = "even" if i % 2 == 0 else "odd"
        shown[new_layer] = frame_image(day, t)
        # Bottom first, the new picture last (on top). In the first frame "odd"
        # has no picture yet, so it is left out; without Play there is only "even".
        images = [(layer_id, *shown[layer_id]) for layer_id in layer_order(i) if layer_id in shown]

        total = replay.loc[replay["time"] == t, "count"].sum()
        with frame.container():
            st.markdown(f"**{frame_title(day, t, total)}**")
            st.pydeck_chart(make_deck(images))
        if play:
            # st.progress wants a number from 0 to 1; the last frame gives len/len = 1.0.
            bar.progress((i + 1) / len(times), text=f"Playing {t:%H:%M}")
            time.sleep(SECONDS_PER_FRAME)

    if play:
        bar.empty()

    st.caption(LEGEND)
    st.caption("Measured data from our own collection, smoothed between 200 m cells. Not a forecast.")
