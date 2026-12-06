"""Model page: how good is our forecast, compared with simple baselines?

All numbers come from model_report() in model/predict.py, which reads the JSON
file that model/train.py writes. Nothing is typed in by hand, so the page shows
the final numbers automatically after the last training run.

AI citation: this file was generated with Claude Code (model Claude Opus 5.5,
Anthropic) on 2026-12-02, 2026-12-03, 2026-12-04, 2026-12-05 and 2026-12-06 and reviewed by the project team.
"""

from datetime import date

import pandas as pd
import streamlit as st

from components.heatmap import THRESHOLD_HIGH, THRESHOLD_MEDIUM, format_percent
from model.predict import model_report

# Page settings, must be the first Streamlit command (same as on the other pages)
st.set_page_config(page_title='ScootCast', page_icon='🛴', layout='centered')

# readable names for the methods in the report; unknown names are shown as they are
METHOD_NAMES = {
    'baseline_evening': 'Evening baseline',
    'logistic_regression': 'Logistic regression',
    'hist_gradient_boosting': 'Gradient boosting',
}


def method_name(key, final_model):
    """Return a readable name for a method key and mark the model the app uses."""
    name = METHOD_NAMES.get(key, key)
    if key == final_model:
        name = name + ' (our model)'
    return name


def days_between(first, last):
    """Return the number of days from first to last (both 'YYYY-MM-DD'), both included."""
    return (date.fromisoformat(last) - date.fromisoformat(first)).days + 1


report = model_report()

st.title('How good is the forecast?')

# The report only has the scores once model_report() reads the trained model's JSON
if 'metrics' not in report:
    st.info('The model report is not available yet.')
else:
    # --- what the model does, all numbers from the report ---
    # days that really have data (outages left out); older reports without n_days
    # fall back to counting all days from the first to the last day
    n_days = report.get('n_days', days_between(report['train_from'], report['train_to']))

    st.write(report['description'])
    st.write(f'It covers **{report["n_cells"]}** cells of 200 m in St. Gallen and was trained on '
             f'**{n_days} days** of our own data '
             f'({report["train_from"]} to {report["train_to"]}).')

    # --- comparison table ---
    st.header('Model against baselines', divider='rainbow')

    # the report scores three groups of days separately; the user picks one
    # EXTERNAL: st.radio (Streamlit docs)
    segments = report['segments']               # e.g. {'workday': 'Workdays', ...}
    labels = list(segments.values())
    chosen_label = st.radio('Days', labels, horizontal=True, key='model_segment')
    chosen_segment = list(segments.keys())[labels.index(chosen_label)]

    # one row per method for the chosen days (pandas, as in Unit 8)
    metrics = pd.DataFrame(report['metrics'])
    rows = metrics[metrics['segment'] == chosen_segment].sort_values('brier')

    table = pd.DataFrame({
        'Method': [method_name(key, report['model']) for key in rows['model']],
        'Brier score': rows['brier'].round(3),
        'Brier skill score': [format_percent(skill) for skill in rows['bss_evening']],
        'False alarm rate': [format_percent(rate) for rate in rows['false_alarm']],
    })
    # EXTERNAL: st.dataframe (Streamlit docs)
    st.dataframe(table, hide_index=True)
    st.caption(f'Tested on {rows["n"].iloc[0]:,} predictions from days the model never saw. '
               'Brier skill score: how much better than the evening baseline (0% = just as good). '
               'False alarm rate: share of all predictions that said 70% or more, '
               'but no scooter was there.')

    # --- bar chart of the Brier score ---
    # EXTERNAL: st.bar_chart (Streamlit docs)
    st.bar_chart(table, x='Method', y='Brier score', horizontal=True)
    st.caption('Brier score per method. Lower is better.')

    # calibration: does the average predicted chance match how often a scooter was really there?
    # both numbers come from the report (our model, workdays), nothing is typed in
    final = metrics[metrics['model'] == report['model']]
    workdays = final[final['segment'] == 'workday']
    if len(workdays) > 0:
        row = workdays.iloc[0]
        st.write(f'On test workdays the model predicted a **{format_percent(row["mean_pred"])}** '
                 f'chance on average, and a scooter was actually there '
                 f'**{format_percent(row["actual"])}** of the time.')

    # how often the model beat the baseline, day by day
    per_day = report.get('per_day', [])
    if len(per_day) > 0:
        better_days = 0
        for day in per_day:
            if day['model_better']:
                better_days += 1
        st.write(f'Day by day, our model was better than the evening baseline on '
                 f'**{better_days} of {len(per_day)}** test days.')

    # --- explanations in plain English ---
    st.header('What the numbers mean', divider='gray')

    st.subheader('How does the model work?')
    st.write('- **Question:** Will at least one e-scooter stand in this 200 m cell at this time? '
             'This is a yes/no question, so the model is a classifier. It returns a probability '
             'between 0 and 1.\n'
             f'- **Input:** {len(report["features"])} features per cell and time: the time (hour, '
             'weekday, workday or weekend, lecture period), the position of the cell, how often '
             'the cell and its neighbours had a scooter at this hour in the past (all earlier days '
             'and the last 3 days, and on how many days this is based), and how many scooters '
             'stood in the cell, around it and in the whole city the evening before.\n'
             '- **Model:** Gradient boosting builds many small decision trees one after the other; '
             'each new tree corrects the mistakes of the trees before. We compared it with '
             'logistic regression and the evening baseline (see above).\n'
             '- **One model for all times:** the time of day is an input, so the same model '
             'answers for 07:30 and for 18:00.\n'
             '- **Colours:** the map only turns the probability into colours: blue under '
             f'{format_percent(THRESHOLD_MEDIUM)}, orange {format_percent(THRESHOLD_MEDIUM)} to '
             f'{format_percent(THRESHOLD_HIGH)}, red from {format_percent(THRESHOLD_HIGH)}. '
             'The three colours are not three classes of the model.')

    st.subheader('What is a baseline?')
    st.write('A baseline is a very simple way of forecasting that needs no machine learning. '
             'A model is only useful if it does better than the baseline. '
             'Otherwise the simple rule would be enough.')

    st.subheader('Why is "scooter there at 22:00 the evening before" the bar to beat?')
    st.write('Our model makes its forecast at 22:00 the evening before. The simplest guess at that '
             'moment is: if a scooter stands in the cell now, one will still be there tomorrow. '
             'Scooters often stay parked overnight, so this guess is already quite good. '
             'Our model has to beat it to be worth using.')

    st.subheader('What does the Brier score measure?')
    st.write('For every prediction we take the difference between the predicted chance and what '
             'really happened (1 = a scooter was there, 0 = none), square it and take the average. '
             'A perfect forecast scores 0. Saying 90% when no scooter came is punished much more '
             'than saying 60%.')

    st.subheader('Why do we split by days instead of randomly?')
    st.write(f'We train on the days before {report["eval_split_date"]} and test on the days after. '
             'A random split would put almost identical rows, for example 07:30 and 07:40 of the '
             'same morning, into both training and test data. The model would then look much '
             'better than it really is on a new day.')

    # --- honest limits ---
    st.header('Limitations', divider='gray')
    st.write(f'- Only **{n_days} days** with data.\n'
             '- Only a few weekend days, so weekend forecasts are less reliable.\n'
             '- The scooter fleet in St. Gallen has been shrinking since 23 November 2026.\n'
             '- The e-bikes were removed at the end of November, so we only forecast scooters.\n'
             '- The model was trained with the scooters counted at 22:00 the evening before. '
             'The app uses the live count at the moment you open it instead, so forecasts made '
             'during the day are less tested than the numbers above.\n'
             '- From 27 November to 6 December the public feed often repeated the same Dott '
             'positions for hours. We detected this ourselves (identical snapshots) and left '
             'this period out of training and the replay.\n'
             '- Our data covers only November and early December. Seasonal effects (summer, '
             'snow, holidays) are not in the data, so weather or the time of year might matter '
             'in other months.\n'
             '- For "Today" the model assumes the live count is from the previous evening, for '
             '"Tomorrow" that it is fresh. Forecasts around midnight can therefore jump, e.g. 45% '
             'at 23:30 today and 72% at 00:00 tomorrow for the same street. Forecasts for tomorrow '
             'match the training setup best.')