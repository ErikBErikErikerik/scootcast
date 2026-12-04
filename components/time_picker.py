"""lets user choose a day and time in 30 min steps 

the model predicts from the state of the evening before, so only times from now until the end of tomorrow are offered

AI citation: this file was generated with Claude (model Claude Opus 5.5,
Anthropic) on 2026-12-01 and reviewed by the project team.
Updated 2026-12-04 with Claude (model Claude Opus 5.5, Anthropic).
"""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import streamlit as st

LOCAL_TIME = ZoneInfo('Europe/Zurich')
STEP_MINUTES = 30


def selectable_times(day, now):
    """return all times of `day` in 30 minute steps that arent in the past

    day: a date, now: the current datetime in Europe/Zurich.
    """
    midnight = datetime(day.year, day.month, day.day, tzinfo=LOCAL_TIME)
    # 48 steps of 30 minutes = one whole day
    times = [midnight + timedelta(minutes=STEP_MINUTES * i) for i in range(48)]
    return [time for time in times if time >= now]


def choose_time(key='time'):
    """Show the day and time widgets and return the chosen datetime (Europe/Zurich).

    key: a name that makes the widgets unique, needed if two pages use them.
    """
    now = datetime.now(LOCAL_TIME)
    today = now.date()
    tomorrow = today + timedelta(days=1)

    # Dictionary: day label -> list of times the user may pick
    options = {}
    today_times = selectable_times(today, now)
    if len(today_times) > 0:          # late in the evening, today has no times left
        options['Today'] = today_times
    options['Tomorrow'] = selectable_times(tomorrow, now)

    col1, col2 = st.columns([1, 3])
    with col1:
        # EXTERNAL: st.radio (Streamlit docs)
        # index = position of the preselected option: the last one, i.e. Tomorrow
        day_label = st.radio('Day', list(options.keys()), index=len(options) - 1,
                             horizontal=True, key=f'{key}_day')
    times = options[day_label]

    # start tomorrow at 07:30 (the typical commute), today at the next free slot
    default = times[0]
    for time in times:
        if day_label == 'Tomorrow' and time.strftime('%H:%M') == '07:30':
            default = time

    with col2:
        # EXTERNAL: st.select_slider (Streamlit docs). format_func shows 07:30 instead of the full date.
        chosen = st.select_slider('Time', options=times, value=default,
                                  format_func=lambda time: time.strftime('%H:%M'),
                                  key=f'{key}_{day_label}')
    return chosen
