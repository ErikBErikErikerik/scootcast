"""Draws grid values as one smooth picture on the map, like a rain radar.

Why not the HeatmapLayer: deck.gl's HeatmapLayer measures its radius in screen
pixels, so when one zooms in, the heat falls apart into single dots. Here the
picture is made before it goes to the map: the 200 m cells are put into a
numpy array, blown up to PIXELS_PER_CELL pixels per cell, blurred with a
Gaussian kernel and coloured. The finished PNG is laid onto the map with a
BitmapLayer at fixed coordinates, so it stays smooth at every zoom level.

Used by the replay on Home (replay_colors) and by Steven's forecast heatmap
(forecast_colors). The forecast is blue up to 20 %, orange from 33 to 55 %
and red from 70 %, with smooth blends in between (FORECAST_STOPS). smooth_layer itself has no cache, because DataFrames are bad
cache keys; callers cache smooth_image per (day, time) instead.

Pitfalls:
- pdk.types.String: the image is passed as a "data:image/png;base64,..." URL.
  Without pdk.types.String pydeck treats a plain string as a formula
  (an accessor expression) and the map fails with "Unexpected ':'".
- np.flipud: in our grid, row 0 is the southernmost row (smallest latitude).
  An image starts at the top, which on the map is north. So the array is
  flipped upside down before it becomes a PNG, otherwise the map would show
  St. Gallen mirrored from south to north.
- Normalised smoothing for the forecast: in the forecast an empty cell means
  "no data", not "0 %". If we blurred only the probabilities, the empty cells
  around would pull every value towards 0 and the edges would look too blue.
  So we also blur the coverage (1 where we have a cell, else 0) and divide:
  p = blurred values / blurred coverage. This is a weighted mean of the
  neighbouring cells that only counts cells that really exist.

The BitmapLayer has no tooltip. Whoever needs one lays invisible squares
(PolygonLayer with alpha 0 and pickable=True) on top of the picture.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-04 and reviewed by Moritz. The forecast colour stops
(FORECAST_STOPS) were changed with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-04.
"""

import base64
import io
import math
import sys
from pathlib import Path

import numpy as np
import pydeck as pdk
from PIL import Image

# collector/ is a plain folder, not a package, so it is put on the import path
# like in components/replay.py.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "collector"))

# Imported, not copied: the same three numbers define cell_center(), so the
# edges of the picture lie exactly on the edges of our cells.
from collect import CELL_SIZE_M, METERS_PER_DEGREE_LAT, METERS_PER_DEGREE_LON  # noqa: E402

# Size of the picture: every 200 m cell becomes PIXELS_PER_CELL x PIXELS_PER_CELL pixels.
PIXELS_PER_CELL = 10
# Empty cells added around our cells, so the blur can fade out before the edge.
MARGIN_CELLS = 3
# Width of the Gaussian blur in cell widths (0.5 cells = 5 pixels).
SIGMA_CELLS = 0.5
# Highest alpha (255 = solid). 165 is about 65 %, so the map stays visible below.
MAX_ALPHA = 165

# Replay: blurred number of scooters.
# From this blurred value on the colour is fully dark red. The blur keeps about
# 0.47 of a cell's count in its middle, so 3 means about 6 scooters in one cell.
# Tried on 2026-11-19: with 6 only 0.5 % of the picture at 08:00 was dark red
# (a cell needed about 13 scooters); with 3 the collection points stand out.
REPLAY_FULL = 3
REPLAY_ALPHA_FULL = 0.4    # from this value the picture is fully opaque (see replay_colors)
REPLAY_MIN_VALUE = 0.05    # below this value the pixel is fully transparent

# Forecast: pixels where less than this share of the blur comes from our cells are transparent.
FORECAST_MIN_COVERAGE = 0.05
# Forecast colour stops: blue up to 20 %, orange from 33 to 55 %, red from 70 %.
# Cells just above 30 % should already look orange; with the old stops
# (30 %, 50 %, 70 %) a cell with 35 % was only a quarter of the way to orange.
# On purpose these stops do not follow THRESHOLD_MEDIUM / THRESHOLD_HIGH of the
# legend in heatmap.py (Erik's wish from 2026-12-04: orange earlier and wider).
FORECAST_STOPS = [0.20, 0.33, 0.55, 0.70]

# Colours as [red, green, blue]. They should match COLOR_* in heatmap.py.
REPLAY_LIGHT = [254, 178, 76]     # light orange, few scooters
REPLAY_DARK = [189, 0, 38]        # dark red, many scooters
FORECAST_LOW = [44, 123, 182]     # blue
FORECAST_MEDIUM = [253, 174, 97]  # orange
FORECAST_HIGH = [215, 48, 39]     # red


def grid_extent(cell_ids, margin=MARGIN_CELLS):
    """Return (row_min, row_max, col_min, col_max) of the cells plus a margin.

    cell_ids are strings like "237_563" (row_column). Both ends are included,
    e.g. ["100_200", "102_205"] with margin 3 gives (97, 105, 197, 208).
    """
    rows = [int(cell.split("_")[0]) for cell in cell_ids]
    columns = [int(cell.split("_")[1]) for cell in cell_ids]
    return (min(rows) - margin, max(rows) + margin,
            min(columns) - margin, max(columns) + margin)


def to_grid(cells, value_column, extent):
    """Put the cells into two arrays of shape (rows, columns): values and coverage.

    values holds value_column at the place of each cell and 0 everywhere else.
    coverage is 1 where one of our cells lies and 0 elsewhere. Index [0, 0] is
    the cell (row_min, col_min), i.e. the south-west corner. Cells outside the
    extent are left out.
    """
    row_min, row_max, col_min, col_max = extent
    shape = (row_max - row_min + 1, col_max - col_min + 1)
    values = np.zeros(shape)
    coverage = np.zeros(shape)

    for cell, value in zip(cells["cell_id"], cells[value_column]):
        row, column = (int(part) for part in cell.split("_"))
        # position inside the arrays, counted from the south-west corner
        i, j = row - row_min, column - col_min
        if 0 <= i < shape[0] and 0 <= j < shape[1]:
            values[i, j] = value
            coverage[i, j] = 1
    return values, coverage


def upsample(grid):
    """Blow up every cell to a PIXELS_PER_CELL x PIXELS_PER_CELL block of pixels.

    np.kron repeats each entry of grid as a block of ones times that entry,
    so a (3, 4) grid becomes a (30, 40) image.
    """
    return np.kron(grid, np.ones((PIXELS_PER_CELL, PIXELS_PER_CELL)))


def gaussian_kernel(sigma_px):
    """Return the 1-D Gaussian kernel exp(-x^2 / (2 sigma^2)), normalised to sum 1.

    It has 2 * ceil(3 sigma) + 1 entries: 3 sigma on each side holds almost all
    of the weight. Because the weights sum to 1, blurring keeps the total.
    """
    half = math.ceil(3 * sigma_px)
    x = np.arange(-half, half + 1)
    kernel = np.exp(-x ** 2 / (2 * sigma_px ** 2))
    return kernel / kernel.sum()


def gaussian_blur(image, sigma_px):
    """Blur a 2-D array with a Gaussian of width sigma_px pixels.

    The 2-D Gaussian is separable: blurring every row and then every column
    with the 1-D kernel gives the same result as one 2-D blur, but is much
    faster. np.convolve with mode="same" keeps the length of each line.
    The image must be at least as long as the kernel in both directions;
    with MARGIN_CELLS around the cells this is always true.
    """
    kernel = gaussian_kernel(sigma_px)
    if min(image.shape) < len(kernel):
        raise ValueError(f"image {image.shape} is smaller than the blur kernel ({len(kernel)})")

    def blur_line(line):
        """Blur one row or column with the 1-D kernel."""
        return np.convolve(line, kernel, mode="same")

    blurred = np.apply_along_axis(blur_line, 1, image)    # every row
    return np.apply_along_axis(blur_line, 0, blurred)     # every column


def bounds(extent):
    """Return [west, south, east, north] in degrees for the corners of the extent.

    Same formula as cell_center() in collector/collect.py, but for the outer
    edges: the north and east edge lie at the end of the last cell (+ 1).
    """
    row_min, row_max, col_min, col_max = extent
    west = col_min * CELL_SIZE_M / METERS_PER_DEGREE_LON
    east = (col_max + 1) * CELL_SIZE_M / METERS_PER_DEGREE_LON
    south = row_min * CELL_SIZE_M / METERS_PER_DEGREE_LAT
    north = (row_max + 1) * CELL_SIZE_M / METERS_PER_DEGREE_LAT
    return [west, south, east, north]


def to_png_url(rgba):
    """Turn an RGBA array of shape (H, W, 4) into a "data:image/png;base64,..." URL.

    Row 0 of the array is south, but an image starts at the top (north),
    so the array is flipped with np.flipud first.
    """
    picture = Image.fromarray(np.flipud(rgba).astype(np.uint8), "RGBA")
    buffer = io.BytesIO()          # a file in memory, nothing is written to disk
    picture.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def blend(start, end, t):
    """Mix two colours: t = 0 gives start, t = 1 gives end, values between mix linearly.

    t is an array of shape (H, W); the result has shape (H, W, 3).
    """
    start, end = np.array(start), np.array(end)
    return start + (end - start) * t[..., np.newaxis]


def replay_colors(values, coverage):
    """Colour the blurred number of scooters for the replay, as RGBA (H, W, 4).

    Light orange for few scooters, dark red from REPLAY_FULL scooters on.
    Alpha grows up to MAX_ALPHA at REPLAY_ALPHA_FULL. The blur leaves only
    about half (0.47) of a single scooter in the middle of its cell, so with
    0.4 one scooter is still clearly visible. Below REPLAY_MIN_VALUE the
    pixel is transparent. coverage is ignored: an empty cell really means
    0 scooters here.
    """
    t = np.clip(values / REPLAY_FULL, 0, 1)
    rgba = np.zeros(values.shape + (4,))
    rgba[..., :3] = blend(REPLAY_LIGHT, REPLAY_DARK, t)
    alpha = MAX_ALPHA * np.clip(values / REPLAY_ALPHA_FULL, 0, 1)
    alpha[values < REPLAY_MIN_VALUE] = 0
    rgba[..., 3] = alpha
    return rgba


def forecast_colors(values, coverage):
    """Colour blurred probabilities for the forecast, as RGBA (H, W, 4).

    Empty cells mean "no data", so the probability is the normalised blur
    p = values / coverage (see the file docstring). The colour follows
    FORECAST_STOPS: blue up to 20 %, a smooth blend to orange at 33 %,
    plain orange up to 55 %, a smooth blend to red at 70 % and red above.
    Alpha follows the coverage only, so low chances stay
    blue and visible; only outside our cells the picture fades out.
    """
    inside = coverage > FORECAST_MIN_COVERAGE
    # divide only where coverage is big enough, elsewhere keep 0 (no division by 0)
    p = np.divide(values, coverage, out=np.zeros_like(values), where=inside)

    # one colour per stop; orange appears twice, so it stays flat from 33 to 55 %.
    # np.interp holds the end colours outside the range: blue below, red above
    stop_colors = [FORECAST_LOW, FORECAST_MEDIUM, FORECAST_MEDIUM, FORECAST_HIGH]
    rgba = np.zeros(values.shape + (4,))
    for channel in range(3):
        channel_stops = [color[channel] for color in stop_colors]
        rgba[..., channel] = np.interp(p, FORECAST_STOPS, channel_stops)

    alpha = MAX_ALPHA * np.clip(coverage, 0, 1)
    alpha[~inside] = 0
    rgba[..., 3] = alpha
    return rgba


def smooth_image(cells, value_column, colors, extent=None):
    """Make the smooth picture and return (url, bounds) for a BitmapLayer.

    cells: DataFrame with cell_id ("row_column") and value_column.
    colors: a function colors(values, coverage) -> RGBA array, e.g.
    replay_colors or forecast_colors. Both arrays are blurred before.
    extent: optional (row_min, row_max, col_min, col_max). Without it the
    extent comes from the cells plus MARGIN_CELLS. The replay passes one fixed
    extent for the whole day, so the picture does not jump while it plays.
    This is the function callers cache (with st.cache_data).
    """
    if extent is None:
        extent = grid_extent(cells["cell_id"])
    values, coverage = to_grid(cells, value_column, extent)

    sigma_px = SIGMA_CELLS * PIXELS_PER_CELL
    values_blur = gaussian_blur(upsample(values), sigma_px)
    coverage_blur = gaussian_blur(upsample(coverage), sigma_px)

    rgba = colors(values_blur, coverage_blur)
    # never more opaque than MAX_ALPHA, whatever the colour function returns
    rgba[..., 3] = np.clip(rgba[..., 3], 0, MAX_ALPHA)
    return to_png_url(rgba), bounds(extent)


def smooth_layer(cells, value_column, colors, extent=None, layer_id="smooth"):
    """Return a pydeck BitmapLayer with the smooth picture of the cells.

    The arguments are the same as for smooth_image. layer_id names the layer;
    two layers with different ids ("even"/"odd") let the replay fade from one
    picture to the next. No tooltip: whoever needs one lays invisible squares
    (alpha 0, pickable=True) on top.
    """
    url, edges = smooth_image(cells, value_column, colors, extent)
    # EXTERNAL: deck.gl BitmapLayer via pydeck. pdk.types.String keeps the
    # data: URL a plain string instead of a formula (see file docstring).
    return pdk.Layer(
        "BitmapLayer",
        id=layer_id,
        image=pdk.types.String(url),
        bounds=edges,
    )
