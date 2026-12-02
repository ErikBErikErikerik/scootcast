"""helpers for the Forecast page: find the cell of an address and describe the chance

All functions work on the grid that model.predict.predict_grid() returns:
a DataFrame with one row per 200 m cell and the columns
cell_id, lat, lon and probability.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and 2026-12-02 and reviewed by the project team.
"""

import math
import sys
from pathlib import Path

# the limits between low / medium / high are defined only once, in components/heatmap.py,
# so the words on the Forecast page always match the colours on the map
from components.heatmap import THRESHOLD_HIGH, THRESHOLD_MEDIUM

# collector/ has no __init__.py, so Python cannot import from it directly.
# We add the folder to Python's search path, the same way model/predict.py does.
COLLECTOR_DIR = Path(__file__).resolve().parent.parent / 'collector'
sys.path.insert(0, str(COLLECTOR_DIR))

# cell_id(lat, lon) turns a position into the ID of its 200 m cell,
# CITIES holds the area in which the bot counts the scooters.
from collect import CITIES, cell_id  # noqa: E402

# our St. Gallen area as (south, north, west, east), taken from collect.py, not copied
SOUTH, NORTH, WEST, EAST = CITIES['st_gallen']['box']

# meters per degree of latitude (same value as in collector/collect.py)
METERS_PER_DEGREE = 111_320


def in_area(lat, lon):
    """Return True if the position lies inside the area where our bot counts scooters."""
    return SOUTH <= lat <= NORTH and WEST <= lon <= EAST


def find_cell(grid, lat, lon):
    """Return the probability of the cell that contains (lat, lon), or None.

    None means the grid has no row for this cell: no scooter has ever been
    seen there. The page decides with in_area() whether that means
    "outside our area" or "inside, but scooters are rarely parked here".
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
    if probability >= THRESHOLD_HIGH:
        return 'Good chance'
    elif probability >= THRESHOLD_MEDIUM:
        return 'Uncertain, have a plan B'
    else:
        return 'Unlikely'