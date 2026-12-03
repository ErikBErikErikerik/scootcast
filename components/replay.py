"""Shows "A real day in St. Gallen" on Home: the measured scooters of one day.

The replay plays Thursday, 2026-11-19 hour by hour (24 hours in 24 seconds),
so one sees how the scooters move through the city during a day. A slider
picks one hour by hand. The data comes from model/artifacts/replay_day.csv,
which model/build_replay.py computed once from our own collection, so the app
never reads data/. It is measured data, not a forecast.

The map is a smooth heatmap like a rain radar: the cells flow into each other
from yellow (few scooters) to dark red (many). It only looks finer than our
data. We store just the number of scooters per 200 m cell (centre point), so
the smoothing spreads each cell's count around its centre; no detail below
200 m is real. The map centre comes from components/heatmap.py.

The colour scale is fixed for all 24 hours (COLOR_DOMAIN). Without it deck.gl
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
"""

import time
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from components.heatmap import ST_GALLEN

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

# Written once by model/build_replay.py: hour, cell_id, lat, lon, count.
REPLAY_FILE = Path(__file__).resolve().parent.parent / "model" / "artifacts" / "replay_day.csv"


def count_to_weight(count):
    """Return the heatmap weight of a cell with `count` scooters, capped at MAX_COUNT."""
    return min(count, MAX_COUNT)


def frame_title(hour, total):
    """Return the heading of one frame, e.g. "Thursday 19 November 2026, 08:00: 410 e-scooters"."""
    return f"Thursday 19 November 2026, {hour:02d}:00: {total} e-scooters"


@st.cache_data
def load_replay():
    """Read the replay day from REPLAY_FILE once and keep it in Streamlit's cache."""
    return pd.read_csv(REPLAY_FILE)


def make_deck(cells):
    """Build the map of one hour as a pydeck Deck with a smooth HeatmapLayer.

    cells = the rows of replay_day.csv for one hour (lat, lon, count).
    Each cell centre counts with the weight count_to_weight(count); the colours
    use the fixed COLOR_DOMAIN, so all hours share one scale. A HeatmapLayer
    cannot show a tooltip, so there is none.
    Slider and Play both use this function, so every frame looks the same.
    """
    # Work on a copy, so the cached DataFrame from load_replay is not changed.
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
    """Show the replay section on Home: heading, hour slider, Play button and map.

    During Play a progress bar shows which hour is playing, because the slider
    cannot move along while the loop runs. The bar is removed at the end.
    """
    st.subheader("A real day in St. Gallen")
    replay = load_replay()

    hour = st.select_slider("Hour", options=list(range(24)), value=8,
                            format_func=lambda h: f"{h:02d}:00")
    play = st.button("▶️ Play")

    # A placeholder that every frame overwrites, so the map does not appear
    # 24 times below each other.
    frame = st.empty()

    # Streamlit cannot move the slider from inside the running loop without
    # restarting the script, so a progress bar shows the hour during Play.
    if play:
        bar = st.progress(0, text="Playing the day…")

    # Play runs through all 24 hours, otherwise only the hour of the slider is drawn.
    hours = range(24) if play else [hour]
    for h in hours:
        cells = replay[replay["hour"] == h]
        with frame.container():
            st.markdown(f"**{frame_title(h, cells['count'].sum())}**")
            st.pydeck_chart(make_deck(cells))
        if play:
            # st.progress wants a number from 0 to 1; hour 23 gives 24/24 = 1.0.
            bar.progress((h + 1) / 24, text=f"Playing {h:02d}:00")
            time.sleep(1)

    if play:
        bar.empty()

    st.caption(LEGEND)
    st.caption("Measured data from our own collection, smoothed between 200 m cells. Not a forecast.")
