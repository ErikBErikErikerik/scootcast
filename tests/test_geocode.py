"""Tests for services/geocode.py. Run them with: python3 -m unittest discover tests

The tests never use the internet: unittest.mock replaces requests.get with a
fake that returns a prepared answer, so they also run offline.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-02, 2026-12-03 and 2026-12-04 and reviewed by the project team.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services import geocode  # noqa: E402


def fake_response(status_code, results):
    """Return a fake response object like the one requests.get gives back."""
    response = mock.Mock()
    response.status_code = status_code
    response.json.return_value = results
    return response


class GeocodeTests(unittest.TestCase):
    def test_found_address_gives_coordinates_and_name(self):
        """A match from Nominatim is turned into (lat, lon, name), with numbers for lat and lon."""
        name = 'Universität St. Gallen, Dufourstrasse 50, St. Gallen, Schweiz'
        answer = fake_response(200, [{'lat': '47.4300025', 'lon': '9.3722184', 'display_name': name}])
        with mock.patch('services.geocode.requests.get', return_value=answer):
            self.assertEqual(geocode.geocode('Dufourstrasse 50, St. Gallen'),
                             (47.4300025, 9.3722184, name))

    def test_empty_answer_gives_none(self):
        """Nominatim answers with an empty list when it finds nothing."""
        with mock.patch('services.geocode.requests.get', return_value=fake_response(200, [])):
            self.assertIsNone(geocode.geocode('qwertzuiop'))

    def test_network_error_raises_unavailable(self):
        """No internet connection raises GeocodingUnavailable, not None (= not found)."""
        error = requests.ConnectionError('no internet')
        with mock.patch('services.geocode.requests.get', side_effect=error):
            with self.assertRaises(geocode.GeocodingUnavailable):
                geocode.geocode('Dufourstrasse 50, St. Gallen')

    def test_timeout_raises_unavailable(self):
        """A timeout (Nominatim too slow) is also 'not available', not 'not found'."""
        error = requests.Timeout('too slow')
        with mock.patch('services.geocode.requests.get', side_effect=error):
            with self.assertRaises(geocode.GeocodingUnavailable):
                geocode.geocode('Rosenbergstrasse 51, St. Gallen')

    def test_bad_status_raises_unavailable(self):
        """A status other than 200 (e.g. 429 = too many requests) raises GeocodingUnavailable."""
        with mock.patch('services.geocode.requests.get', return_value=fake_response(429, [])):
            with self.assertRaises(geocode.GeocodingUnavailable):
                geocode.geocode('Dufourstrasse 50, St. Gallen')

    def test_empty_address_does_not_ask_nominatim(self):
        """An empty address returns None without sending a request at all."""
        with mock.patch('services.geocode.requests.get') as fake_get:
            self.assertIsNone(geocode.geocode('   '))
            fake_get.assert_not_called()


class ShortNameTests(unittest.TestCase):
    def test_keeps_first_three_parts(self):
        """Only the first three parts of the long name are shown."""
        name = ('Marktplatz, St. Jakob, St. Gallen, Wahlkreis St. Gallen, St. Gallen, 9004, '
                'Schweiz / Suisse / Svizzera / Svizra')
        self.assertEqual(geocode.short_name(name), 'Marktplatz, St. Jakob, St. Gallen')

    def test_house_number_goes_behind_street(self):
        """Nominatim puts the house number first, we put it behind the street."""
        name = '51, Rosenbergstrasse, Rosenberg, St. Gallen, 9000, Schweiz'
        self.assertEqual(geocode.short_name(name), 'Rosenbergstrasse 51, Rosenberg, St. Gallen')

    def test_short_name_stays_the_same(self):
        """A name with fewer than three parts is returned unchanged."""
        self.assertEqual(geocode.short_name('St. Gallen'), 'St. Gallen')


if __name__ == '__main__':
    unittest.main()