"""Tests for services/geocode.py. Run them with: python3 -m unittest discover tests

The tests never use the internet: unittest.mock replaces requests.get with a
fake that returns a prepared answer, so they also run offline.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-02 and reviewed by the project team.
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
    def test_found_address_gives_coordinates(self):
        """A match from Nominatim is turned into a (lat, lon) tuple of numbers."""
        answer = fake_response(200, [{'lat': '47.4300025', 'lon': '9.3722184'}])
        with mock.patch('services.geocode.requests.get', return_value=answer):
            self.assertEqual(geocode.geocode('Dufourstrasse 50, St. Gallen'), (47.4300025, 9.3722184))

    def test_empty_answer_gives_none(self):
        """Nominatim answers with an empty list when it finds nothing."""
        with mock.patch('services.geocode.requests.get', return_value=fake_response(200, [])):
            self.assertIsNone(geocode.geocode('qwertzuiop'))

    def test_network_error_gives_none(self):
        """No internet connection must not crash the app."""
        error = requests.ConnectionError('no internet')
        with mock.patch('services.geocode.requests.get', side_effect=error):
            self.assertIsNone(geocode.geocode('Dufourstrasse 50, St. Gallen'))

    def test_bad_status_gives_none(self):
        """A status other than 200 (e.g. 429 = too many requests) gives None."""
        with mock.patch('services.geocode.requests.get', return_value=fake_response(429, [])):
            self.assertIsNone(geocode.geocode('Dufourstrasse 50, St. Gallen'))

    def test_empty_address_does_not_ask_nominatim(self):
        """An empty address returns None without sending a request at all."""
        with mock.patch('services.geocode.requests.get') as fake_get:
            self.assertIsNone(geocode.geocode('   '))
            fake_get.assert_not_called()


if __name__ == '__main__':
    unittest.main()