"""draws the predicted chance of finding a scooter as coloured squares on the map

Every square is one 200 m grid cell. The same three colours are used on every page
red = low (under 30%), orange = medium (30-70%), blue = high (70% and more).

AI citation: this file was generated with Claude (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by the project team. The marker parameter
of show_heatmap was added with Claude Code (model Claude Opus 5.5) on 2026-12-02.
"""

import math
import pydeck as pdk
import streamlit as st

# centre of St. Gallen (latitude, longitude)
ST_GALLEN = (47.4245, 9.3767)

# size of one grid cell in meters (same as CELL_SIZE_M in collector/collect.py)
CELL_SIZE_M = 200

# limits between the three levels. they are defined only here: every page
# (including describe_chance on the forecast page) imports them from this file
THRESHOLD_MEDIUM = 0.3
THRESHOLD_HIGH = 0.7

# colours as [red, green, blue, transparency]
# High is blue, not green. red and green are hard to tell apart for colour-blind people.
COLOR_LOW = [215, 48, 39, 160]       # red
COLOR_MEDIUM = [253, 174, 97, 180]   # orange
COLOR_HIGH = [44, 123, 182, 200]     # blue

# colour of the address marker: black with a white border, so it stands out on every square
COLOR_MARKER = [0, 0, 0, 255]
COLOR_MARKER_BORDER = [255, 255, 255, 255]

# the legend is built from the limits above, so it always matches the colours
LEGEND = (f'🔴 Low (under {THRESHOLD_MEDIUM:.0%})   '
          f'🟠 Medium ({THRESHOLD_MEDIUM:.0%}-{THRESHOLD_HIGH:.0%})   '
          f'🔵 High ({THRESHOLD_HIGH:.0%} and more).   '
          f'Cells where no scooter has been seen at this time are not shown.')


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

def show_heatmap(grid, center=ST_GALLEN, zoom=13, marker=None):
    """show a prediction grid on the map

    grid = DataFrame with the columns lat, lon and probability (from predict_grid)
    cells with probability 0 had no scooter at this time in our data and are left out
    marker = optional (lat, lon), drawn as a black dot, e.g. the address on the Forecast page.
             Without it the map looks exactly as before.
    """
    # work on a copy, so the cached DataFrame from predict_grid is not changed
    cells = grid[grid['probability'] > 0].copy()
    cells['color'] = cells['probability'].apply(probability_to_color)
    cells['chance'] = cells['probability'].apply(format_percent)

    # one square per cell, list of its 4 corners
    cells['square'] = [cell_corners(lat, lon) for lat, lon in zip(cells['lat'], cells['lon'])]

    # EXTERNAL: pydeck (deck.gl for Python) and st.pydeck_chart (Streamlit docs)
    # one 200m square per cell, coloured by the probability
    layer = pdk.Layer(
        'PolygonLayer',
        data=cells,
        get_polygon='square',
        get_fill_color='color',
        stroked=False,          # no border lines between the squares
        pickable=True,          # needed for the tooltip
    )

    layers = [layer]

    # only if a marker is given: one black dot on top of the squares
    if marker is not None:
        marker_layer = pdk.Layer(
            'ScatterplotLayer',
            data=[{'lat': marker[0], 'lon': marker[1]}],
            get_position='[lon, lat]',      # pydeck wants longitude first
            get_radius=25,                  # radius in meters
            get_fill_color=COLOR_MARKER,
            get_line_color=COLOR_MARKER_BORDER,
            stroked=True,
            line_width_min_pixels=2,
        )
        layers.append(marker_layer)

    view = pdk.ViewState(latitude=center[0], longitude=center[1], zoom=zoom)
    deck = pdk.Deck(layers=layers, initial_view_state=view,
                    tooltip={'text': 'Chance of a scooter: {chance}'})
    st.pydeck_chart(deck)
    st.caption(LEGEND)