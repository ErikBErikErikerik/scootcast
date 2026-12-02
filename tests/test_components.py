"""tests for the app components (time picker and heatmap)
run them with 'python3 -m unittest discover tests'

AI citation: this file was generated with Claude (model Claude Opus 5.5,
Anthropic) on 2026-12-02 and reviewed by the project team.
"""

import math
import unittest
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from components.heatmap import (
    COLOR_HIGH,
    COLOR_LOW,
    COLOR_MEDIUM,
    cell_corners,
    format_percent,
    probability_to_color,
)
from components.time_picker import selectable_times

LOCAL_TIME = ZoneInfo('Europe/Zurich')


class TimePickerTests(unittest.TestCase):
    def test_tomorrow_has_all_48_half_hours(self):
        now = datetime(2026, 12, 2, 14, 10, tzinfo=LOCAL_TIME)
        times = selectable_times(date(2026, 12, 3), now)
        self.assertEqual(len(times), 48)
        self.assertEqual(times[0].strftime('%H:%M'), '00:00')
        self.assertEqual(times[-1].strftime('%H:%M'), '23:30')

    def test_today_offers_no_past_times(self):
        now = datetime(2026, 12, 2, 14, 10, tzinfo=LOCAL_TIME)
        times = selectable_times(date(2026, 12, 2), now)
        self.assertEqual(times[0].strftime('%H:%M'), '14:30')
        for time in times:
            self.assertGreaterEqual(time, now)

    def test_steps_are_30_minutes(self):
        now = datetime(2026, 12, 2, 0, 0, tzinfo=LOCAL_TIME)
        times = selectable_times(date(2026, 12, 3), now)
        for earlier, later in zip(times, times[1:]):
            self.assertEqual(later - earlier, timedelta(minutes=30))


class HeatmapTests(unittest.TestCase):
    def test_colours_at_the_limits(self):
        self.assertEqual(probability_to_color(0.29), COLOR_LOW)
        self.assertEqual(probability_to_color(0.30), COLOR_MEDIUM)
        self.assertEqual(probability_to_color(0.69), COLOR_MEDIUM)
        self.assertEqual(probability_to_color(0.70), COLOR_HIGH)

    def test_percent_has_no_decimals(self):
        self.assertEqual(format_percent(0.78), '78%')
        self.assertEqual(format_percent(0.0), '0%')
        self.assertEqual(format_percent(1.0), '100%')

    def test_square_is_200_m_wide_and_high(self):
        lat, lon = 47.4245, 9.3767
        corners = cell_corners(lat, lon)
        width_m = (corners[1][0] - corners[0][0]) * 111_320 * math.cos(math.radians(lat))
        height_m = (corners[2][1] - corners[1][1]) * 111_320
        self.assertAlmostEqual(width_m, 200, delta=1)
        self.assertAlmostEqual(height_m, 200, delta=1)


if __name__ == '__main__':
    unittest.main()