"""this loads the scooters available in St. Gallen right now

Data source: live map API of sharedmobility.ch 

AI citation: this file was written with help from Claude (model Claude Opus 5.5,
Anthropic) on 2026-11-25 and 2026-12-01 and reviewed by the project team.
"""

# library for sending requests to the internet 
import requests
import streamlit as st

# base adress of sharedmobility.ch (API)
BASE_URL = "https://api.sharedmobility.ch/v1/sharedmobility/identify"

# The API returns max 50 results per one page
PAGE_SIZE = 50

# safety limit so broken api cant loop code forever 
MAX_PAGES = 40


@st.cache_data(ttl=60)
def get_scooters():
    """returns the scooters around st. gallen as a list of dictionaries

    each dictionary has id, lat, lon, provider and available
    returns None, so that it does not crash and shows a message instead if live API cant be reached
    The result is cached for 60 seconds (st.cache_data, EXTERNAL: Streamlit docs),
    so that no new requests are sent when clicking around in the app
    """
    # dictionary instead of a list: the key is the scooter id, so a scooter that
    # appears on two pages is stored only once (same idea as fetch_fallback_bikes
    # in collector/collect.py)
    scooters_by_id = {}

    for page in range(MAX_PAGES):
        # request parameters, names taken from the API
        params = {
            "Geometry": "9.3767,47.4245",   # center point: Marktplatz St. Gallen (longitude, latitude)
            "Tolerance": 3000,               # search radius in meters
            "offset": page * PAGE_SIZE,      # start position (0, 50, 100, ...)
            "geometryFormat": "esrijson",    # format of the coordinates in the response
            "filters": "ch.bfe.sharedmobility.vehicle_type=E-Scooter",  # only e-scooters
        }

        # EXTERNAL: try/except (Python docs "Errors and Exceptions").
        # no internet connection or timeout returns None instead of crashing
        try:
            response = requests.get(BASE_URL, params=params, timeout=10)
        except requests.RequestException:
            return None

        # Any status other than 200 (OK) means the API has a problem
        if response.status_code != 200:
            return None

        # Parse the JSON response -> list of scooters
        data = response.json()

        # go through every scooter in the response
        for entry in data:
            # keep only the information we need, in a simple dictionary
            scooters_by_id[entry["id"]] = {
                "id": entry["id"],                                    # unique id
                "lat": entry["geometry"]["y"],                        # latitude (north/south)
                "lon": entry["geometry"]["x"],                        # longitude (east/west)
                "provider": entry["attributes"]["provider_name"],     # e.g. "Dott st.-gallen"
                "available": entry["attributes"]["available"],        # True = can be rented
            }

        # fewer than 50 results -> this was the last page, stop
        if len(data) < PAGE_SIZE:
            break

    # Return every scooter once, as a list
    return list(scooters_by_id.values())


# Test: only runs when this file is started directly (python3 -m services.scooter_api)
if __name__ == "__main__":
    all_scooters = get_scooters()
    if all_scooters is None:
        print("Live API not reachable")
    else:
        print("Number of scooters:", len(all_scooters))