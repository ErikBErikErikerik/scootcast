""" homepage for ScootCast

Shows where in St. Gallen you will probably find an e-scooter at a chosen time
today or tomorrow, and where the scooters are right now
(Start the app with:   streamlit run app.py)

AI citation: this file was generated with Claude (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by the project team.
"""

import streamlit as st

from components.heatmap import format_percent, show_heatmap
from components.map_view import show_map
from components.time_picker import choose_time
from model.predict import predict_grid
from services.scooter_api import get_scooters

# Page settings, must be the first Streamlit command (as in streamlit_demo_full.py, Unit 4)
st.set_page_config(page_title='ScootCast', page_icon=':scooter:', layout='centered')


@st.cache_data
def cached_grid(when):
    """Return predict_grid(when), computed only once per chosen time.

    EXTERNAL: st.cache_data (Streamlit docs).
    """
    return predict_grid(when)


# title & problem
st.title('ScootCast :scooter:')
st.write('Need an e-scooter tomorrow morning? ScootCast predicts where in St. Gallen '
         'you will find one, based on data we collected ourselves since 2 November 2026.')

# Forecast heatmap
st.header('Forecast', divider='rainbow')
when = choose_time(key='home')
grid = cached_grid(when)

st.write(f'Chance of finding at least one e-scooter in each 200 m cell, '
         f'{when.strftime("%A")} at **{when.strftime("%H:%M")}**:')
show_heatmap(grid)

best = grid['probability'].max()
st.write(f'Best cell at this time: **{format_percent(best)}**')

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

# data note
st.caption('Data: sharedmobility.ch, collected every 10 minutes since 2 November 2026. '
           'The scooter fleet has been shrinking since late November.')