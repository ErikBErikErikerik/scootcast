"""turns an address into a position (latitude, longitude)

Data source: Nominatim, the free address search of OpenStreetMap
(https://nominatim.openstreetmap.org). No API key is needed, but Nominatim
blocks requests without a User-Agent header and allows at most one request
per second. The Forecast page therefore caches every address it looks up.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by the project team.
"""

# library for sending requests to the internet (as in the Poke API example, Unit 6)
import requests

# address of the Nominatim search
SEARCH_URL = 'https://nominatim.openstreetmap.org/search'

# Nominatim wants to know who is asking, otherwise it blocks the request
USER_AGENT = 'ScootCast HSG student project'

# Area around St. Gallen as "west,north,east,south" (same box as in collector/collect.py).
# Nominatim prefers matches inside this box, so "Bahnhofplatz" finds the one in
# St. Gallen and not the one in Rapperswil, which is also in the canton of St. Gallen. Addresses outside are still found.
ST_GALLEN_BOX = '9.28,47.46,9.44,47.38'


def geocode(address):
    """Return the position of an address as a tuple (lat, lon), or None.

    None is returned if the address is empty, if Nominatim finds nothing
    or if the internet connection fails, so the app can show a message
    instead of crashing.
    """
    # an empty address (or only spaces) cannot be found, no need to ask
    if address.strip() == '':
        return None

    # request parameters, names taken from the Nominatim documentation
    params = {
        'q': address,           # the address the user typed
        'format': 'json',       # we want the answer as JSON
        'limit': 1,             # only the best match
        'countrycodes': 'ch',   # only search in Switzerland
        'viewbox': ST_GALLEN_BOX,  # prefer matches in St. Gallen
    }
    headers = {'User-Agent': USER_AGENT}

    # EXTERNAL: try/except (Python docs "Errors and Exceptions").
    # no internet connection or timeout returns None instead of crashing
    try:
        response = requests.get(SEARCH_URL, params=params, headers=headers, timeout=10)
    except requests.RequestException:
        return None

    # any status other than 200 (OK) means Nominatim has a problem
    if response.status_code != 200:
        return None

    # parse the JSON response -> list of matches (empty if nothing was found)
    results = response.json()
    if len(results) == 0:
        return None

    # Nominatim sends the coordinates as text, e.g. "47.4300025", so convert them
    best = results[0]
    return float(best['lat']), float(best['lon'])


# Test: only runs when this file is started directly (python3 -m services.geocode)
if __name__ == '__main__':
    print(geocode('Dufourstrasse 50, St. Gallen'))
