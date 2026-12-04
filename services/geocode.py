"""turns an address into a position (latitude, longitude)

Data source: Nominatim, the free address search of OpenStreetMap
(https://nominatim.openstreetmap.org). No API key is needed, but Nominatim
blocks requests without a User-Agent header and allows at most one request
per second. The My Address page therefore caches every address it looks up.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-01, 2026-12-03 and 2026-12-04 and reviewed by the project team.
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


class GeocodingUnavailable(Exception):
    """Raised when Nominatim cannot be reached or does not answer properly.

    This is a different case from "address not found": the address may be fine,
    the search just did not work this time, so the page asks to try again later.
    EXTERNAL: own exception class (Python docs "Errors and Exceptions", User-defined Exceptions).
    """


def geocode(address):
    """Return (lat, lon, name) of an address, or None if Nominatim finds nothing.

    name is the full address Nominatim found, e.g. "Marktplatz, St. Gallen, ...",
    so the user can see which place was chosen.
    Raises GeocodingUnavailable if there is no connection, a timeout or a
    status other than 200, so a failed search is not mistaken for "not found".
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

    # EXTERNAL: try/except and raise (Python docs "Errors and Exceptions").
    # no internet connection or timeout: raise our own error instead of returning None
    try:
        response = requests.get(SEARCH_URL, params=params, headers=headers, timeout=10)
    except requests.RequestException:
        raise GeocodingUnavailable('Nominatim could not be reached')

    # any status other than 200 (OK) means Nominatim has a problem, not the address
    if response.status_code != 200:
        raise GeocodingUnavailable(f'Nominatim answered with status {response.status_code}')

    # parse the JSON response -> list of matches (empty if nothing was found)
    # only here, when Nominatim really answered, does None mean "not found"
    results = response.json()
    if len(results) == 0:
        return None

    # Nominatim sends the coordinates as text, e.g. "47.4300025", so convert them
    best = results[0]
    return float(best['lat']), float(best['lon']), best['display_name']


def short_name(display_name, parts=3):
    """Return only the first parts of Nominatim's long display_name.

    "Marktplatz, St. Jakob, St. Gallen, Wahlkreis St. Gallen, ..., Schweiz / Suisse / ..."
    becomes "Marktplatz, St. Jakob, St. Gallen".
    If the first part is a house number ("51, Rosenbergstrasse, ..."), it is put
    behind the street, as we write it in Switzerland: "Rosenbergstrasse 51, ...".
    """
    # the parts of display_name are separated by a comma and a space
    pieces = display_name.split(', ')
    # isdigit() is True if the text only has digits, e.g. "51"
    if len(pieces) > 1 and pieces[0].isdigit():
        pieces = [pieces[1] + ' ' + pieces[0]] + pieces[2:]
    # take the first parts and glue them back together
    return ', '.join(pieces[:parts])


# Test: only runs when this file is started directly (python3 -m services.geocode)
if __name__ == '__main__':
    print(geocode('Dufourstrasse 50, St. Gallen'))