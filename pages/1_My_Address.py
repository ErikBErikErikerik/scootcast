"""My Address page: the chance of finding an e-scooter at one address

The user types an address and picks a day and time. The page looks up the
address, finds its 200 m cell and shows the predicted chance for that cell.
Streamlit shows every file in pages/ as its own page in the sidebar.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-02, 2026-12-03 and 2026-12-04 and reviewed by the project team.
"""

from datetime import datetime

import streamlit as st

from components.heatmap import format_percent, show_heatmap
from components.time_picker import LOCAL_TIME, choose_time
from model.predict import predict_grid
from services.forecast import (
    best_nearby_cell,
    describe_chance,
    direction,
    find_cell,
    in_area,
    worth_walking,
)
from services.geocode import GeocodingUnavailable, geocode, short_name

# Page settings, must be the first Streamlit command (same as on the Home page)
st.set_page_config(page_title='ScootCast', page_icon='🛴', layout='centered')

# how far we look for a better cell around the address
NEARBY_RADIUS_M = 300


@st.cache_data(ttl=600)
def cached_grid(when):
    """Return predict_grid(when), computed only once per chosen time (same as in Home.py).

    ttl=600: after 600 seconds (10 minutes) the result is thrown away and computed again,
    because the forecast uses the live scooters, which the bot counts every 10 minutes.
    EXTERNAL: st.cache_data (Streamlit docs).
    """
    return predict_grid(when)


@st.cache_data(show_spinner='Searching address…')
def cached_geocode(address):
    """Return geocode(address), asking Nominatim only once per address.

    Nominatim allows at most one request per second, so we never ask twice.
    st.cache_data only stores answers, not errors: if geocode() raises
    GeocodingUnavailable, the next try asks Nominatim again.
    EXTERNAL: st.cache_data (Streamlit docs).
    """
    return geocode(address)


# title & explanation
st.title('Forecast for your address')
st.write('Type the address where you want to start your ride and choose when. '
         'ScootCast tells you how likely it is that an e-scooter is waiting there.')

# inputs: address, day and time
address = st.text_input('Address', placeholder='Dufourstrasse 50, St. Gallen')
# Nominatim's usage policy requires this credit wherever its results are shown
st.caption('Address search: © OpenStreetMap contributors')
when = choose_time(key='forecast')

# 'today' or 'tomorrow' for the result sentence
if when.date() == datetime.now(LOCAL_TIME).date():
    day_word = 'today'
else:
    day_word = 'tomorrow'

# The page goes through the possible cases one after the other:
# no address -> search not working -> not found -> outside our area
# -> no scooter ever seen here -> forecast
if address.strip() == '':
    st.info('Enter an address to see the forecast.')
else:
    # EXTERNAL: try/except (Python docs "Errors and Exceptions").
    # a failed search (no internet, timeout) is not the same as "address not found"
    try:
        position = cached_geocode(address)
        search_failed = False
    except GeocodingUnavailable:
        position = None
        search_failed = True

    if search_failed:
        st.warning('Address search is not available right now. Please try again in a moment.')
    elif position is None:
        st.error('Address not found. Please check the spelling.')
    else:
        lat, lon, name = position
        # show which place Nominatim chose, e.g. for "Marktplatz" without a city
        st.caption(f'Found: {short_name(name)}')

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
            # the number is already in the metric above, so the sentence only gives the verdict
            st.write(f'{day_word.capitalize()} at **{when.strftime("%H:%M")}** '
                     f'in this 200 m cell: **{verdict}**.')

            # a better cell close by, but only if it is really worth the walk
            best = best_nearby_cell(grid, lat, lon, radius_m=NEARBY_RADIUS_M)
            if best is not None and worth_walking(probability, best[1]):
                distance, best_probability, best_lat, best_lon = best
                way = direction(lat, lon, best_lat, best_lon)
                st.write(f'Better nearby: **{distance:.0f} m {way}, {format_percent(best_probability)}**')
            else:
                st.write(f'No better spot within {NEARBY_RADIUS_M} m.')

            # small map around the address, coloured like on the Home page, address as a black dot
            show_heatmap(grid, center=(lat, lon), zoom=15, marker=(lat, lon))

            st.caption('The number is the probability that at least one scooter is in this '
                       '200 m cell. It is not a guarantee.')