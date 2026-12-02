"""Tests for services/scooter_api.py. Run them with: python3 -m unittest discover tests

The live API is replaced by a fake answer (unittest.mock), so the tests run offline.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-02 and reviewed by the project team.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services import scooter_api  # noqa: E402


def api_entry(scooter_id, lat, lon):
    """Return one scooter as the sharedmobility.ch API sends it."""
    return {
        'id': scooter_id,
        'geometry': {'x': lon, 'y': lat},
        'attributes': {'provider_name': 'Dott st.-gallen', 'available': True},
    }


def fake_response(status_code, entries):
    """Return a fake response object like the one requests.get gives back."""
    response = mock.Mock()
    response.status_code = status_code
    response.json.return_value = entries
    return response


class GetScootersTests(unittest.TestCase):
    def setUp(self):
        # get_scooters() is cached for 60 s, so every test starts with an empty cache
        scooter_api.get_scooters.clear()

    def test_duplicate_id_is_kept_once(self):
        """The same scooter on the answer twice must appear only once."""
        answer = fake_response(200, [
            api_entry('dott:1', 47.42, 9.37),
            api_entry('dott:1', 47.42, 9.37),   # same id again
            api_entry('dott:2', 47.43, 9.38),
        ])
        with mock.patch('services.scooter_api.requests.get', return_value=answer):
            scooters = scooter_api.get_scooters()
        self.assertEqual(len(scooters), 2)
        self.assertEqual(sorted(s['id'] for s in scooters), ['dott:1', 'dott:2'])

    def test_network_error_gives_none(self):
        error = requests.ConnectionError('no internet')
        with mock.patch('services.scooter_api.requests.get', side_effect=error):
            self.assertIsNone(scooter_api.get_scooters())

    def test_bad_status_gives_none(self):
        with mock.patch('services.scooter_api.requests.get', return_value=fake_response(500, [])):
            self.assertIsNone(scooter_api.get_scooters())


if __name__ == '__main__':
    unittest.main()