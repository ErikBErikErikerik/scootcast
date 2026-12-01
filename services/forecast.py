"""helpers for the Forecast page: find the cell of an address and describe the chance

All functions work on the grid that model.predict.predict_grid() returns:
a DataFrame with one row per 200 m cell and the columns
cell_id, lat, lon and probability.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by the project team.
"""

import math

# cell_id(lat, lon) turns a position into the ID of its 200 m cell.
# It comes from collector/collect.py; model/predict.py already imports it,
# so we take it from there instead of changing anything in collector/.
from model.predict import cell_id

# meters per degree of latitude (same value as in collector/collect.py)
METERS_PER_DEGREE = 111_320


def find_cell(grid, lat, lon):
    """Return the probability of the cell that contains (lat, lon), or None.

    None means the position lies in none of the grid's cells, i.e. outside
    our St. Gallen area. This is different from a probability of 0.
    """
    cell = cell_id(lat, lon)
    rows = grid[grid['cell_id'] == cell]
    if len(rows) == 0:
        return None
    return float(rows['probability'].iloc[0])


def distance_m(lat1, lon1, lat2, lon2):
    """Return the distance between two positions in meters (good enough for a city).

    One degree of longitude is shorter than one degree of latitude,
    by the factor cos(latitude), the same idea as cell_corners() in components/heatmap.py.
    """
    north_south = (lat2 - lat1) * METERS_PER_DEGREE
    east_west = (lon2 - lon1) * METERS_PER_DEGREE * math.cos(math.radians(lat1))
    # Pythagoras: the direct distance is the hypotenuse
    return math.sqrt(north_south ** 2 + east_west ** 2)


def best_nearby_cell(grid, lat, lon, radius_m=300):
    """Return (distance in m, probability) of the best cell within radius_m, or None.

    Only cells with a higher chance than 0 are considered.
    """
    best = None
    # go through every cell of the grid, one row at a time
    for cell_lat, cell_lon, probability in zip(grid['lat'], grid['lon'], grid['probability']):
        distance = distance_m(lat, lon, cell_lat, cell_lon)
        if distance <= radius_m and probability > 0:
            # keep the cell if it is the first one or better than the best so far
            if best is None or probability > best[1]:
                best = (distance, probability)
    return best


def describe_chance(probability):
    """Return a short verdict in words, with the same limits as the heatmap colours."""
    if probability >= 0.7:
        return 'Good chance'
    elif probability >= 0.3:
        return 'Uncertain, have a plan B'
    else:
        return 'Unlikely'