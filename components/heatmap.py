"""draws the predicted chance of finding a scooter as coloured squares on the map

Every square is one 200 m grid cell. The same three colours are used on every page
red = low (under 30%), orange = medium (30-70%), green = high (70% and more).

AI citation: this file was generated with Claude (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by the project team.
"""

import math
import pydeck as pdk
import streamlit as st

# centre of St. Gallen (latitude, longitude)
ST_GALLEN = (47.4245, 9.3767)

# size of one grid cell in meters (same as CELL_SIZE_M in collector/collect.py)
CELL_SIZE_M = 200

# Colours as [red, green, blue, transparency]
COLOR_LOW = [215, 48, 39, 160]
COLOR_MEDIUM = [253, 174, 97, 180]
COLOR_HIGH = [26, 152, 80, 200]

LEGEND = ':red_circle: Low (under 30%)   :large_orange_circle: Medium (30-70%)   :large_green_circle: High (70% and more)'


def probability_to_color(probability):
    """Return the colour for a probability between 0 and 1."""
    if probability >= 0.7:
        return COLOR_HIGH
    elif probability >= 0.3:
        return COLOR_MEDIUM
    else:
        return COLOR_LOW


def format_percent(probability):
    """Return a probability as a percent string without decimals, e.g. 0.78 -> '78%'."""
    return f'{probability:.0%}'

def cell_corners(lat, lon):
    """Return the 4 corners [lon, lat] of the 200 m square around a cell centre."""
    # Half a cell (100 m) converted to degrees. One degree of latitude is about
    # 111,320 m; one degree of longitude is shorter, by the factor cos(latitude).
    half_lat = (CELL_SIZE_M / 2) / 111_320
    half_lon = (CELL_SIZE_M / 2) / (111_320 * math.cos(math.radians(lat)))
    return [
        [lon - half_lon, lat - half_lat],   # bottom left
        [lon + half_lon, lat - half_lat],   # bottom right
        [lon + half_lon, lat + half_lat],   # top right
        [lon - half_lon, lat + half_lat],   # top left
    ]

def show_heatmap(grid, center=ST_GALLEN, zoom=13):
    """Show a prediction grid on a map.

    grid: DataFrame with the columns lat, lon and probability (from predict_grid).
    Cells with probability 0 had no scooter at this time in our data and are left out.
    """
    # Work on a copy, so the cached DataFrame from predict_grid is not changed
    cells = grid[grid['probability'] > 0].copy()
    cells['color'] = cells['probability'].apply(probability_to_color)
    cells['chance'] = cells['probability'].apply(format_percent)

    # One square per cell: list of its 4 corners
    cells['square'] = [cell_corners(lat, lon) for lat, lon in zip(cells['lat'], cells['lon'])]

    # EXTERNAL: pydeck (deck.gl for Python) and st.pydeck_chart (Streamlit docs).
    # One 200 m square per cell, coloured by the probability.
    layer = pdk.Layer(
        'PolygonLayer',
        data=cells,
        get_polygon='square',
        get_fill_color='color',
        stroked=False,          # no border lines between the squares
        pickable=True,          # needed for the tooltip
    )

    view = pdk.ViewState(latitude=center[0], longitude=center[1], zoom=zoom)
    deck = pdk.Deck(layers=[layer], initial_view_state=view,
                    tooltip={'text': 'Chance of a scooter: {chance}'})
    st.pydeck_chart(deck)
    st.caption(LEGEND)
    