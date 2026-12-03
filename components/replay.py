"""Shows "A real day in St. Gallen" on Home: the measured scooters of one day.

The replay plays Thursday, 2026-11-19 hour by hour (24 hours in 24 seconds),
so one sees how the scooters move through the city during a day. A slider
picks one hour by hand. The data comes from model/artifacts/replay_day.csv,
which model/build_replay.py computed once from our own collection, so the app
never reads data/. It is measured data, not a forecast.

The squares use the same 200 m cells and the same map centre as the forecast
heatmap (imported from components/heatmap.py). They are light violet on
purpose: red, orange and blue already mean probabilities on Home, and a light
colour stays visible on the dark map. More scooters make a square stronger. The strength stops growing at MAX_COUNT = 10, because 90 % of
the cells hold at most 4 scooters and 99 % at most 11 (maximum 24). Without
this cap almost every square would look pale.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03 and reviewed by Moritz. The brighter colour and the
progress bar during Play were added with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-03.
"""

import time
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from components.heatmap import ST_GALLEN, cell_corners

# The one colour of the replay as [red, green, blue]. Light violet, because
# red, orange and blue stand for probabilities on the forecast heatmap, and a
# light colour stays visible on the dark map even for cells with 1-2 scooters.
REPLAY_RGB = [199, 125, 255]

# From this many scooters on, a square is fully opaque.
MAX_COUNT = 10

# Start of the opacity scale (0 = invisible, 255 = opaque). The formula in
# count_to_color gives exactly this value at 0 scooters, so even a cell with
# one scooter (alpha 134) is clearly visible.
MIN_ALPHA = 120

# Written once by model/build_replay.py: hour, cell_id, lat, lon, count.
REPLAY_FILE = Path(__file__).resolve().parent.parent / "model" / "artifacts" / "replay_day.csv"


def count_to_color(count):
    """Return the colour [r, g, b, alpha] of a square with `count` scooters.

    The colour is always REPLAY_RGB. Only the transparency (alpha) changes:
    from MIN_ALPHA for one scooter up to 255 at MAX_COUNT or more.
    """
    capped = min(count, MAX_COUNT)
    alpha = int(round(MIN_ALPHA + (255 - MIN_ALPHA) * capped / MAX_COUNT))
    return REPLAY_RGB + [alpha]


def frame_title(hour, total):
    """Return the heading of one frame, e.g. "Thursday 19 November 2026, 08:00: 410 e-scooters"."""
    return f"Thursday 19 November 2026, {hour:02d}:00: {total} e-scooters"


@st.cache_data
def load_replay():
    """Read the replay day from REPLAY_FILE once and keep it in Streamlit's cache."""
    return pd.read_csv(REPLAY_FILE)


def make_deck(cells):
    """Build the map of one hour as a pydeck Deck.

    cells = the rows of replay_day.csv for one hour (lat, lon, count).
    Slider and Play both use this function, so every frame looks the same.
    """
    # Work on a copy, so the cached DataFrame from load_replay is not changed.
    cells = cells.copy()
    cells["color"] = cells["count"].apply(count_to_color)
    cells["square"] = [cell_corners(lat, lon) for lat, lon in zip(cells["lat"], cells["lon"])]

    # EXTERNAL: pydeck (deck.gl for Python), same layer settings as show_heatmap.
    layer = pdk.Layer(
        "PolygonLayer",
        data=cells,
        get_polygon="square",
        get_fill_color="color",
        stroked=False,          # no border lines between the squares
        pickable=True,          # needed for the tooltip
    )
    view = pdk.ViewState(latitude=ST_GALLEN[0], longitude=ST_GALLEN[1], zoom=13)
    return pdk.Deck(layers=[layer], initial_view_state=view,
                    tooltip={"text": "{count} e-scooters"})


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

    st.caption("Measured data from our own collection, not a forecast.")
