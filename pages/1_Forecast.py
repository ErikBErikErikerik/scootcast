"""Forecast page: the chance of finding an e-scooter at one address

The user types an address and picks a day and time. The page looks up the
address, finds its 200 m cell and shows the predicted chance for that cell.
Streamlit shows every file in pages/ as its own page in the sidebar.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-02 and reviewed by the project team.
"""

from datetime import datetime

import streamlit as st

from components.heatmap import format_percent, show_heatmap
from components.time_picker import LOCAL_TIME, choose_time
from model.predict import predict_grid
from services.forecast import best_nearby_cell, describe_chance, find_cell, in_area
from services.geocode import geocode

# Page settings, must be the first Streamlit command (same as on the Home page)
st.set_page_config(page_title='ScootCast', page_icon=':scooter:', layout='centered')


@st.cache_data
def cached_grid(when):
    """Return predict_grid(when), computed only once per chosen time (same as in app.py).

    EXTERNAL: st.cache_data (Streamlit docs).
    """
    return predict_grid(when)


@st.cache_data(show_spinner=False)
def cached_geocode(address):
    """Return geocode(address), asking Nominatim only once per address.

    Nominatim allows at most one request per second, so we never ask twice.
    EXTERNAL: st.cache_data (Streamlit docs).
    """
    return geocode(address)


# title & explanation
st.title('Forecast for your address')
st.write('Type the address where you want to start your ride and choose when. '
         'ScootCast tells you how likely it is that an e-scooter is waiting there.')

# inputs: address, day and time
address = st.text_input('Address', placeholder='Dufourstrasse 50, St. Gallen')
when = choose_time(key='forecast')

# 'today' or 'tomorrow' for the result sentence
if when.date() == datetime.now(LOCAL_TIME).date():
    day_word = 'today'
else:
    day_word = 'tomorrow'

# The page goes through the possible cases one after the other:
# no address -> not found -> outside our area -> no scooter ever seen here -> forecast
if address.strip() == '':
    st.info('Enter an address to see the forecast.')
else:
    position = cached_geocode(address)

    if position is None:
        st.error('Address not found. Please check the spelling.')
    else:
        lat, lon = position

        if not in_area(lat, lon):
            st.warning('This address is outside our St. Gallen area.')
        else:
            grid = cached_grid(when)
            probability = find_cell(grid, lat, lon)

            # inside our area, but no scooter has ever been seen in this cell:
            # that is a real 0%, not "outside"
            if probability is None:
                probability = 0.0
                verdict = 'Unlikely, scooters are rarely parked here'
            else:
                verdict = describe_chance(probability)

            # the main result, shown big
            # EXTERNAL: st.metric (Streamlit docs)
            st.metric('Chance of a scooter', format_percent(probability))
            st.write(f'**{format_percent(probability)}** chance of a scooter in this 200 m cell '
                     f'{day_word} at **{when.strftime("%H:%M")}**: {verdict}.')

            # a better cell close by, if there is one
            best = best_nearby_cell(grid, lat, lon, radius_m=300)
            if best is not None and best[1] > probability:
                distance, best_probability = best
                st.write(f'Better nearby: **{distance:.0f} m away: {format_percent(best_probability)}**')

            # small map around the address, coloured like on the Home page, address as a black dot
            show_heatmap(grid, center=(lat, lon), zoom=15, marker=(lat, lon))

            st.caption('The number is the probability that at least one scooter is in this '
                       '200 m cell. It is not a guarantee.')