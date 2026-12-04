"""Tests for components/smooth_layer.py: the smooth grid picture for the map.

Run them with: python -m unittest discover tests

No test needs real data: all cells are hand-made DataFrames.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-04 and reviewed by Moritz. test_forecast_colour_bands
was added with Claude Code (model Claude Opus 5.5, Anthropic) on 2026-12-04.
"""

import base64
import io
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
# The project folder itself, so that the package components can be imported.
sys.path.insert(0, str(PROJECT_DIR))

from components.smooth_layer import (  # noqa: E402
    CELL_SIZE_M,
    FORECAST_HIGH,
    FORECAST_LOW,
    FORECAST_MEDIUM,
    MAX_ALPHA,
    METERS_PER_DEGREE_LAT,
    METERS_PER_DEGREE_LON,
    PIXELS_PER_CELL,
    bounds,
    forecast_colors,
    gaussian_blur,
    grid_extent,
    replay_colors,
    smooth_image,
    smooth_layer,
    to_grid,
    upsample,
)


def decode(url):
    """Turn a "data:image/png;base64,..." URL back into an RGBA numpy array (H, W, 4)."""
    png = base64.b64decode(url.split(",", 1)[1])
    return np.array(Image.open(io.BytesIO(png)).convert("RGBA"))


class TestGrid(unittest.TestCase):
    """Tests for grid_extent, to_grid, upsample and bounds."""

    def test_grid_extent_adds_margin(self):
        """The extent spans all cells plus the margin on every side."""
        self.assertEqual(grid_extent(["100_200", "102_205"], margin=3), (97, 105, 197, 208))

    def test_to_grid_places_values(self):
        """Every value lands at (row - row_min, column - col_min), coverage is 1 exactly there."""
        cells = pd.DataFrame({"cell_id": ["10_20", "11_22", "12_21"], "count": [1, 2, 3]})
        values, coverage = to_grid(cells, "count", (10, 12, 20, 23))

        self.assertEqual(values.shape, (3, 4))
        self.assertEqual(coverage.shape, (3, 4))
        self.assertEqual(values[0, 0], 1)
        self.assertEqual(values[1, 2], 2)
        self.assertEqual(values[2, 1], 3)
        self.assertEqual(values.sum(), 6)

        expected = np.zeros((3, 4))
        expected[0, 0] = expected[1, 2] = expected[2, 1] = 1
        np.testing.assert_array_equal(coverage, expected)

    def test_upsample_shape(self):
        """Every cell becomes a block of PIXELS_PER_CELL x PIXELS_PER_CELL pixels."""
        image = upsample(np.arange(6).reshape(2, 3))
        self.assertEqual(image.shape, (2 * PIXELS_PER_CELL, 3 * PIXELS_PER_CELL))
        # the block of cell (1, 2) holds its value everywhere
        self.assertTrue((image[PIXELS_PER_CELL:, 2 * PIXELS_PER_CELL:] == 5).all())

    def test_bounds_match_cell_size(self):
        """One cell is exactly CELL_SIZE_M high and wide in degrees."""
        west, south, east, north = bounds((100, 100, 200, 200))
        self.assertAlmostEqual(north - south, CELL_SIZE_M / METERS_PER_DEGREE_LAT)
        self.assertAlmostEqual(east - west, CELL_SIZE_M / METERS_PER_DEGREE_LON)


class TestBlur(unittest.TestCase):
    """Tests for gaussian_blur."""

    def setUp(self):
        """Make a 61 x 61 image with a single bright point in the middle."""
        self.image = np.zeros((61, 61))
        self.image[30, 30] = 100

    def test_sum_stays_the_same(self):
        """The kernel sums to 1, so blurring does not add or lose anything (far from the edge)."""
        blurred = gaussian_blur(self.image, 5)
        self.assertAlmostEqual(blurred.sum(), 100, places=6)

    def test_point_gets_wider_and_lower(self):
        """The single point spreads to its neighbours and its peak goes down."""
        blurred = gaussian_blur(self.image, 5)
        self.assertLess(blurred.max(), 100)
        self.assertEqual(blurred.argmax(), 30 * 61 + 30)   # the peak stays in the middle
        self.assertGreater(blurred[30, 35], 0)              # 5 pixels away there is something now
        self.assertGreater(blurred[25, 30], 0)


class TestSmoothImage(unittest.TestCase):
    """Tests for smooth_image, the two colour functions and smooth_layer."""

    def test_replay_image_size_and_alpha(self):
        """The PNG has 10 pixels per cell, an empty corner is transparent, alpha never above MAX_ALPHA."""
        cells = pd.DataFrame({"cell_id": ["100_200", "101_202"], "count": [1, 8]})
        url, edges = smooth_image(cells, "count", replay_colors)
        rgba = decode(url)

        # extent (97, 104, 197, 205): 8 rows and 9 columns
        picture = Image.fromarray(rgba)
        self.assertEqual(picture.size, (9 * PIXELS_PER_CELL, 8 * PIXELS_PER_CELL))
        self.assertEqual(rgba[0, 0, 3], 0)
        self.assertLessEqual(rgba[..., 3].max(), MAX_ALPHA)
        self.assertGreater(rgba[..., 3].max(), 0)
        self.assertEqual(edges, bounds((97, 104, 197, 205)))

    def test_forecast_zero_is_blue_and_visible(self):
        """A cell with 0 % is visible and blue in its middle, outside it the picture is transparent."""
        cells = pd.DataFrame({"cell_id": ["100_200"], "probability": [0.0]})
        url, _ = smooth_image(cells, "probability", forecast_colors)
        rgba = decode(url)

        # extent (97, 103, 197, 203): the cell is the 4th of 7, its middle is pixel 35
        middle = rgba[35, 35]
        self.assertGreater(middle[3], 0)
        self.assertEqual(list(middle[:3]), FORECAST_LOW)
        self.assertEqual(rgba[0, 0, 3], 0)
        self.assertLessEqual(rgba[..., 3].max(), MAX_ALPHA)

    def test_forecast_colour_bands(self):
        """In the middle of a big even area 35 % is plain orange, 10 % blue and 80 % red."""
        # 5 x 5 cells (rows 100-104, columns 200-204): the middle cell is two
        # cells away from every edge, so the blur only sees cells with the same value
        cell_ids = [f"{row}_{column}" for row in range(100, 105) for column in range(200, 205)]
        for probability, expected in [(0.35, FORECAST_MEDIUM),
                                      (0.10, FORECAST_LOW),
                                      (0.80, FORECAST_HIGH)]:
            with self.subTest(probability=probability):
                cells = pd.DataFrame({"cell_id": cell_ids, "probability": probability})
                url, _ = smooth_image(cells, "probability", forecast_colors)
                rgba = decode(url)
                # extent (97, 107, 197, 207): the middle cell is the 6th of 11, its middle is pixel 55
                self.assertEqual(list(rgba[55, 55, :3]), expected)

    def test_south_is_at_the_bottom(self):
        """A cell in the southernmost row lands in the bottom rows of the picture (np.flipud)."""
        cells = pd.DataFrame({"cell_id": ["100_203"], "count": [5]})
        url, _ = smooth_image(cells, "count", replay_colors, extent=(100, 106, 200, 206))
        rgba = decode(url)

        # 7 rows of 10 pixels: the southern row is image rows 60-69, its middle 65
        self.assertGreater(rgba[65, 35, 3], 0)
        self.assertEqual(rgba[5, 35, 3], 0)

    def test_smooth_layer_is_bitmap(self):
        """smooth_layer returns a BitmapLayer with the given id."""
        cells = pd.DataFrame({"cell_id": ["100_200"], "count": [3]})
        layer = smooth_layer(cells, "count", replay_colors, layer_id="even")
        self.assertEqual(layer.type, "BitmapLayer")
        self.assertEqual(layer.id, "even")


if __name__ == "__main__":
    unittest.main()
