""" homepage for ScootCast

Shows where in St. Gallen you will probably find an e-scooter at a chosen time
today or tomorrow, and where the scooters are right now
(Start the app with:   streamlit run Home.py)

AI citation: this file was generated with Claude (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by the project team.
Updated 2026-12-04 with Claude (model Claude Opus 5.5, Anthropic).
"""

import streamlit as st

from components.heatmap import THRESHOLD_HIGH, format_percent, show_heatmap
from components.replay import show_replay
from components.map_view import show_map
from components.time_picker import choose_time
from model.predict import predict_grid
from services.scooter_api import get_scooters

# Page settings, must be the first Streamlit command (as in streamlit_demo_full.py, Unit 4)
st.set_page_config(page_title='ScootCast', page_icon='🛴', layout='centered')


@st.cache_data(ttl=600)
def cached_grid(when):
    """Return predict_grid(when), computed only once per chosen time.
    after 600 seconds the result is thrown away, so the forecast follows the newest data

    EXTERNAL: st.cache_data (Streamlit docs).
    """
    return predict_grid(when)


# title & problem
st.title('ScootCast 🛴')
st.write('Need an e-scooter tomorrow morning? ScootCast predicts where in St. Gallen '
         'you will find one, based on data we collected ourselves since 2 November 2026.')

# Forecast heatmap
st.header('Forecast', divider='rainbow')
when = choose_time(key='home')
grid = cached_grid(when)

st.write(f'Chance of finding at least one e-scooter in each 200 m cell, '
         f'{when.strftime("%A")} at **{when.strftime("%H:%M")}**:')
show_heatmap(grid)

# how many cells have a good chance? (the limit comes from heatmap.py, not typed in here)
good_cells = len(grid[grid['probability'] >= THRESHOLD_HIGH])
st.write(f'**{good_cells}** of {len(grid)} cells have a good chance '
         f'({format_percent(THRESHOLD_HIGH)} or more)')

# live map
st.header('Right now', divider='gray')

# EXTERNAL: st.toggle (Streamlit docs, also used in the course demo)
if st.toggle('Show live e-scooters', value=False):
    scooters = get_scooters()
    if scooters is None:
        st.info('Live data is currently unavailable.')
    else:
        st.write(f'**{len(scooters)}** e-scooters available right now')
        show_map(scooters)
        st.caption('🔴 One dot = one available e-scooter right now')

# replay of a real day (built by Moritz in components/replay.py)
st.divider()
show_replay()

# data note
st.caption('Data: sharedmobility.ch, collected every 10 minutes since 2 November 2026. '
           'The scooter fleet has been shrinking since late November.')