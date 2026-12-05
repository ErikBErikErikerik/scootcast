"""this shows the live scooters as dots on the map

AI citation: this file was written with help from Claude (model Claude Opus 5.5,
Anthropic) on 2026-11-25, updated 2026-12-05, and reviewed by the project team.
"""

import pandas as pd
import pydeck as pdk
import streamlit as st

from components.heatmap import COLOR_HIGH, ST_GALLEN

# same red as "high" on the heatmap: red = a scooter is there
DOT_COLOR = COLOR_HIGH[:3] + [200]


def show_map(scooters, center=ST_GALLEN, zoom=13):
    """shows a list of scooters on the map

    scooters: list of dictionaries with the keys 'lat' and 'lon'
    """
    # show message instead of empty map when no scooters
    if len(scooters) == 0:
        st.write('No e-scooters available.')
        return

    # collect the coordinates in a pandas table with the columns 'lat' and 'lon'
    coordinates = pd.DataFrame({
        'lat': [scooter['lat'] for scooter in scooters],
        'lon': [scooter['lon'] for scooter in scooters],
    })

    # EXTERNAL: pydeck ScatterplotLayer and st.pydeck_chart (Streamlit docs).
    # The radius is in meters, so the dots grow when you zoom in,
    # but never smaller than 3 or bigger than 15 pixels on the screen.
    dots = pdk.Layer(
        'ScatterplotLayer',
        data=coordinates,
        get_position='[lon, lat]',     # pydeck wants longitude first
        get_radius=12,                 # meters
        radius_min_pixels=3,           # far away: still visible
        radius_max_pixels=15,          # close up: not huge
        get_fill_color=DOT_COLOR,
    )
    view = pdk.ViewState(latitude=center[0], longitude=center[1], zoom=zoom)
    st.pydeck_chart(pdk.Deck(layers=[dots], initial_view_state=view))