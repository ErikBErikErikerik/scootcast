""" Home Page for ScootCast

AI citation: this file was written with help from Claude (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by the project team.
"""

import streamlit as st

from components.map_view import show_map
from services.scooter_api import get_scooters

st.title('ScootCast')

scooters = get_scooters()
if scooters is None:
    st.info('Live data is currently unavailable.')
else:
    st.write(f'**{len(scooters)}** e-scooters available right now')
    show_map(scooters)