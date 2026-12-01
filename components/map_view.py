"""this shows the live scooters as dots on the map

AI citation: this file was written with help from Claude (model Claude Opus 5.5,
Anthropic) on 2026-11-25 and reviewed by the project team.
"""

import pandas as pd
import streamlit as st


def show_map(scooters):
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

    # EXTERNAL: st.map (Streamlit docs). It needs the column names 'lat' and 'lon'.
    st.map(coordinates)