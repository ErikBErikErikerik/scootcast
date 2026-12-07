"""Operator page: where will scooters be missing tomorrow morning?

The page is written for the operator (Dott). It predicts which cells in
St. Gallen will probably be empty tomorrow at the chosen time and suggests
where moving scooters overnight pays off most. The cost logic lives in
services/rebalancing.py so it can be tested without Streamlit.

It is an illustration with adjustable, made-up costs, not a real calculation
of the operator. Predictions come only from model.predict.predict_grid, so
the page keeps working when the baseline is replaced by the real model.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by Johannes. On 2026-12-07 the
"Fleet over time" section was moved into an expander with Claude Code
(model Claude Opus 5.5, Anthropic).
"""

import sys
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pydeck as pdk
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from components.heatmap import (  # noqa: E402
    LEGEND, ST_GALLEN, cell_corners, probability_to_color,
)
from model.predict import predict_grid  # noqa: E402
from services.rebalancing import plan_moves, relevance, score_cells  # noqa: E402

LOCAL_TIME = ZoneInfo("Europe/Zurich")
FLEET_CHART = PROJECT_DIR / "analysis" / "output" / "fleet_over_time.png"

# Hours used for the "usual level" of a cell: hourly from 06:00 to 22:00.
RELEVANCE_HOURS = range(6, 23)

# Map view centred on St. Gallen, same centre and zoom as the Home heatmap.
ST_GALLEN_VIEW = pdk.ViewState(latitude=ST_GALLEN[0], longitude=ST_GALLEN[1], zoom=13)

# Suggested target cells are at least this far apart, so one move does not
# just fill the neighbour of another suggested cell (two cells apart = 400 m).
MIN_DISTANCE_M = 400

# Suggested cells keep their usual colour (from components/heatmap.py) and get
# a thick black outline. Orange is not used, because it means "medium" on Home.
SUGGESTED_OUTLINE = [0, 0, 0, 255]
SUGGESTED_OUTLINE_PX = 4


def time_options():
    """Return the selectable times for tomorrow: 05:00 to 10:00 in 30-minute steps."""
    start = datetime.combine(datetime.today(), time(5, 0))
    return [(start + timedelta(minutes=30 * i)).time() for i in range(11)]


def tomorrow():
    """Return tomorrow's date in Europe/Zurich."""
    return (datetime.now(LOCAL_TIME) + timedelta(days=1)).date()


# ttl=600: the prediction depends on the live scooter state, so it is
# refreshed every 10 minutes (same as on the other map pages).
@st.cache_data(show_spinner=False, ttl=600)
def cached_grid(when):
    """Return predict_grid(when) for scooters, cached per point in time for 10 minutes."""
    return predict_grid(when, vehicle="scooter")


@st.cache_data(show_spinner=False)
def cached_relevance(day):
    """Return the usual scooter level per cell for the given day.

    Runs the 17 hourly predictions (06:00 to 22:00) only once per day,
    because the result does not depend on any slider.
    """
    grids = [
        cached_grid(datetime.combine(day, time(hour, 0), tzinfo=LOCAL_TIME))
        for hour in RELEVANCE_HOURS
    ]
    return relevance(grids)


def percent(value):
    """Format a probability between 0 and 1 as a whole percent, e.g. '78%'."""
    return f"{value * 100:.0f}%"


def chf(value):
    """Format an amount of money without decimals, e.g. 'CHF 120'."""
    return f"CHF {value:,.0f}".replace(",", "'")


def build_map(cells, plan, time_label):
    """Return a pydeck map of all cells with the suggested cells outlined.

    cells:      every cell with probability and relevance (from score_cells).
    plan:       the suggested cells (from plan_moves).
    time_label: the chosen time as 'HH:MM', used in the tooltip.

    Looks like the Home heatmap: 200-m squares in the colours of
    components/heatmap.py, default base map, cells with probability 0 left out
    (except suggested cells, which are always shown).
    """
    suggested_ids = set(plan["cell_id"])
    # Copy, so the cached DataFrame is not changed.
    shown = cells[(cells["probability"] > 0) | cells["cell_id"].isin(suggested_ids)].copy()
    shown["color"] = shown["probability"].apply(probability_to_color)
    shown["square"] = [cell_corners(lat, lon) for lat, lon in zip(shown["lat"], shown["lon"])]
    # Pre-formatted text, because the pydeck tooltip cannot format numbers.
    shown["tooltip"] = [
        f"Chance at {time_label}: {percent(p)} | Usual level: {percent(r)} | "
        f"Suggested: {'yes' if cell in suggested_ids else 'no'}"
        for cell, p, r in zip(shown["cell_id"], shown["probability"], shown["relevance"])
    ]
    highlighted = shown[shown["cell_id"].isin(suggested_ids)]

    all_cells = pdk.Layer(
        "PolygonLayer",
        data=shown,
        get_polygon="square",
        get_fill_color="color",
        stroked=False,
        pickable=True,
    )
    # Second layer on top: only the outline of the suggested squares, no fill,
    # so their colour still shows the predicted chance.
    suggested = pdk.Layer(
        "PolygonLayer",
        data=highlighted,
        get_polygon="square",
        filled=False,
        stroked=True,
        get_line_color=SUGGESTED_OUTLINE,
        line_width_min_pixels=SUGGESTED_OUTLINE_PX,
        pickable=True,
    )
    return pdk.Deck(
        layers=[all_cells, suggested],
        initial_view_state=ST_GALLEN_VIEW,
        tooltip={"text": "{tooltip}"},
    )


def plan_table(plan, time_label):
    """Return the suggested cells as a formatted table for display."""
    return pd.DataFrame({
        "Rank": range(1, len(plan) + 1),
        "Cell": plan["cell_id"],
        f"Chance at {time_label}": plan["probability"].apply(percent),
        "Usual level": plan["relevance"].apply(percent),
        "Expected benefit": plan["expected_benefit"].apply(lambda v: f"CHF {v:.2f}"),
    })


def summary_sentence(summary):
    """Return one sentence that sums up the plan for the reader."""
    if summary["n_moves"] == 0:
        return ("With these settings, moving a scooter costs more than it is "
                "expected to bring anywhere, so no move is suggested.")
    filled = round(summary["expected_filled_cells"])
    return (f"Moving {summary['n_moves']} scooters costs {chf(summary['total_cost'])} "
            f"and is expected to fill {filled} cells that would otherwise be empty.")


def main():
    """Draw the operator page."""
    st.set_page_config(page_title="ScootCast", page_icon=":scooter:", layout="wide")
    st.title("Operator view")
    st.write("Scooters are often missing where commuters need them in the morning. "
             "This page suggests where moving scooters overnight pays off most.")

    # --- Inputs in the sidebar ---
    st.sidebar.header("Operator settings")
    chosen_time = st.sidebar.select_slider(
        "Time tomorrow",
        options=time_options(),
        value=time(7, 0),
        format_func=lambda t: t.strftime("%H:%M"),
    )
    n_scooters = st.sidebar.slider("Scooters you can move overnight", 0, 100, 20)
    cost_per_move = st.sidebar.slider("Cost per moved scooter (CHF)", 1, 30, 5)
    value_per_cell = st.sidebar.slider(
        "Value of a filled cell (CHF)", 1, 50, 25,
        help="Rough value of the rides a scooter enables when it is where people need it.",
    )

    day = tomorrow()
    time_label = chosen_time.strftime("%H:%M")
    when = datetime.combine(day, chosen_time, tzinfo=LOCAL_TIME)

    # --- Predictions (cached) ---
    try:
        grid = cached_grid(when)
        usual = cached_relevance(day)
    except Exception as error:  # show a readable message instead of a stack trace
        st.error(f"The prediction model could not be loaded, so no suggestions can be "
                 f"shown right now. Details: {error}")
        return

    cells = score_cells(grid, usual, value_per_cell)
    plan, summary = plan_moves(grid, usual, n_scooters, cost_per_move, value_per_cell,
                               min_distance_m=MIN_DISTANCE_M)

    st.subheader(f"Where will scooters be missing on {day:%a %d.%m.} at {time_label}?")

    # --- Key figures ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Scooters to move", summary["n_moves"])
    col2.metric("Total cost", chf(summary["total_cost"]))
    col3.metric("Expected filled cells", f"{summary['expected_filled_cells']:.0f}")
    col4.metric("Net benefit", chf(summary["net_benefit"]))

    # --- Map ---
    st.pydeck_chart(build_map(cells, plan, time_label))
    st.caption(f"Chance of a scooter in each 200-m cell at {time_label}. {LEGEND} "
               "Cells with a thick black outline are the suggested targets and are always shown.")

    # --- Suggested cells ---
    st.markdown(f"**{summary_sentence(summary)}**")
    if not plan.empty:
        st.dataframe(plan_table(plan, time_label), hide_index=True, width="stretch")

    # --- Explanation ---
    with st.expander("How this works"):
        st.write(
            "The usual level of a cell is its average chance of holding a scooter "
            "between 06:00 and 22:00 tomorrow; a high value marks a place where "
            "scooters are normally present. The need of a cell is its usual level "
            "times the chance that it is empty at the chosen time, so busy places "
            "that will probably be empty come first. A cell gets one scooter only "
            "if its need times the value of a filled cell is higher than the cost "
            "of moving the scooter, up to the number of scooters you can move. "
            f"Suggested cells are at least {MIN_DISTANCE_M} m apart, so the "
            "scooters are spread over the city instead of piling up in one spot."
        )
        st.write(
            "Limits: all costs and values are illustrative, not Dott's real "
            "numbers. We only see parked scooters, not rentals, so the usual level "
            "is a proxy for demand. Each cell has its own probability, so the "
            "expected number of filled cells is a sum of separate chances, not a "
            "guarantee."
        )

    # --- Fleet over time (folded, below the explanation) ---
    with st.expander("Fleet over time"):
        st.write("The scooter fleet in St. Gallen has been shrinking since late November, "
                 "so placing the remaining scooters well matters more.")
        if FLEET_CHART.exists():
            st.image(str(FLEET_CHART), width="stretch")
        else:
            st.info("The fleet chart is not available yet. Create it with "
                    "analysis/fleet_over_time.py.")


main()
