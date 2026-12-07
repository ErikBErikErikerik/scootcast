"""draws the predicted chance of finding a scooter as one smooth picture on the map

The picture (like a rain radar) comes from Moritz' components/smooth_layer.py.
Invisible 200 m squares on top keep the tooltip. The legend uses the same three colours on every page:
blue = low (under 30%), orange = medium (30-70%), red = high (70% and more).

AI citation: this file was generated with Claude (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by the project team. The marker parameter
of show_heatmap was added with Claude Code (model Claude Opus 5.5) on 2026-12-02.
Updated 2026-12-04, 2026-12-05 and 2026-12-07 with Claude (model Claude Opus 5.5, Anthropic).
"""

import math
import pydeck as pdk
import streamlit as st
from components.smooth_layer import forecast_colors, smooth_image

# centre of St. Gallen (latitude, longitude)
ST_GALLEN = (47.4245, 9.3767)

# size of one grid cell in meters (same as CELL_SIZE_M in collector/collect.py)
CELL_SIZE_M = 200

# limits between the three levels. they are defined only here: every page
# (including describe_chance on the forecast page) imports them from this file
THRESHOLD_MEDIUM = 0.3
THRESHOLD_HIGH = 0.7

# colours as [red, green, blue, transparency]
# one colour language for all maps: red = scooter there / likely there, blue = likely none.
# no green, because red and green are hard to tell apart for colour-blind people.
COLOR_LOW = [44, 123, 182, 200]      # blue
COLOR_MEDIUM = [253, 174, 97, 180]   # orange
COLOR_HIGH = [215, 48, 39, 160]      # red

# colour of the address marker: black with a white border, so it stands out on every square
COLOR_MARKER = [0, 0, 0, 255]
COLOR_MARKER_BORDER = [255, 255, 255, 255]

# the legend is built from the limits above, so it always matches the colours
LEGEND = (f'🔵 Low (under {THRESHOLD_MEDIUM:.0%})   '
          f'🟠 Medium ({THRESHOLD_MEDIUM:.0%}-{THRESHOLD_HIGH:.0%})   '
          f'🔴 High ({THRESHOLD_HIGH:.0%} and more)')
          

def probability_to_color(probability):
    """return the colour for probability between 0 and 1."""
    if probability >= THRESHOLD_HIGH:
        return COLOR_HIGH
    elif probability >= THRESHOLD_MEDIUM:
        return COLOR_MEDIUM
    else:
        return COLOR_LOW

def format_percent(probability):
    """return probability as a percent string without decimals e.g. 0.78 -> '78%'."""
    return f'{probability:.0%}'

def cell_corners(lat, lon):
    """return the 4 corners (lon, lat) of the 200m square around a cell centre"""
    # half a cell (100m) converted to degrees. one degree of latitude is about 111,320m
    # one degree of longitude is shorter, by the factor cos(latitude)
    half_lat = (CELL_SIZE_M / 2) / 111_320
    half_lon = (CELL_SIZE_M / 2) / (111_320 * math.cos(math.radians(lat)))
    return [
        [lon - half_lon, lat - half_lat],   # bottom left
        [lon + half_lon, lat - half_lat],   # bottom right
        [lon + half_lon, lat + half_lat],   # top right
        [lon - half_lon, lat + half_lat],   # top left
    ]


@st.cache_data(ttl=600)
def cached_smooth_image(grid):
    """Return (url, bounds) of the smooth forecast picture, made once per grid.

    EXTERNAL: st.cache_data (Streamlit docs). Streamlit compares the grid with
    the grids it has already seen; for the same grid it returns the saved picture.
    """
    return smooth_image(grid, 'probability', forecast_colors)

def show_heatmap(grid, center=ST_GALLEN, zoom=13, marker=None):
    """show a prediction grid on the map

    grid = DataFrame with the columns lat, lon and probability (from predict_grid)
    marker = optional (lat, lon), drawn as a black dot, e.g. the address on the My Address page.
             Without it the map looks exactly as before.
    """
    # work on a copy, so the cached DataFrame from predict_grid is not changed
    cells = grid.copy()
    cells['chance'] = cells['probability'].apply(format_percent)

    # one square per cell, list of its 4 corners
    cells['square'] = [cell_corners(lat, lon) for lat, lon in zip(cells['lat'], cells['lon'])]

    # 1. the smooth picture (blue -> orange -> red), made by Moritz' smooth_image().
    # It is cached (see cached_smooth_image), because one picture takes about 60 ms.
    url, edges = cached_smooth_image(grid)
    # EXTERNAL: deck.gl BitmapLayer via pydeck. pdk.types.String keeps the
    # image URL a plain string (see components/smooth_layer.py).
    smooth = pdk.Layer(
        'BitmapLayer',
        id='smooth',
        image=pdk.types.String(url),
        bounds=edges,
    )

    # 2. invisible squares on top: they show nothing, but keep the tooltip,
    # because a picture (BitmapLayer) cannot have one
    squares = pdk.Layer(
        'PolygonLayer',
        data=cells,
        get_polygon='square',
        get_fill_color=[0, 0, 0, 0],   # transparency 0 = invisible
        stroked=False,
        pickable=True,                 # needed for the tooltip
    )

    # order = drawing order: picture at the bottom, squares above, marker on top
    layers = [smooth, squares]

    # only if a marker is given: one black dot on top of the squares
    if marker is not None:
        marker_layer = pdk.Layer(
            'ScatterplotLayer',
            data=[{'lat': marker[0], 'lon': marker[1]}],
            get_position='[lon, lat]',      # pydeck wants longitude first
                        # EXTERNAL: radius_units / line_width_units (deck.gl ScatterplotLayer docs).
            # pdk.types.String is needed, otherwise pydeck reads 'pixels' as a formula
            radius_units=pdk.types.String('pixels'),      # same size on screen at every zoom
            get_radius=9,                                 # radius in pixels
            get_fill_color=COLOR_MARKER,
            get_line_color=COLOR_MARKER_BORDER,
            stroked=True,
            line_width_units=pdk.types.String('pixels'),  # border also in pixels, so it never covers the dot
            get_line_width=2,
        )
        layers.append(marker_layer)

    view = pdk.ViewState(latitude=center[0], longitude=center[1], zoom=zoom)
    deck = pdk.Deck(layers=layers, initial_view_state=view,
                    tooltip={'text': 'Chance of a scooter: {chance}'})
    st.pydeck_chart(deck)
    st.caption(LEGEND)
    st.caption('Forecast per 200 m cell, smoothed between cells for display.')