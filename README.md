# ScootCast

Predicts whether an e-scooter will be near you tomorrow morning at a given time. ScootCast covers e-scooters only: the bike-sharing fleet in St. Gallen was almost completely withdrawn at the end of November 2026. Group project in the course "Fundamentals and Methods of Computer Science" at the University of St. Gallen (HSG).

## Data collection

The sharedmobility.ch API only shows the current state. That is why GitHub Actions ([collect.yml](.github/workflows/collect.yml)) saves a snapshot to the repository every 10 minutes.

| City | Location | Interval | Detail |
|---|---|---|---|
| St. Gallen | `data/st_gallen/<date>.csv` | 10 min | per cell, provider and vehicle type |
| Zurich (backup) | `data/zurich/<date>.csv` | 30 min | per cell only (`all` in both columns) |

If the large feed fails or lists no vehicles, the scraper fetches St. Gallen through the map interface of sharedmobility.ch instead (`api.sharedmobility.ch/v1/sharedmobility/identify`). Zurich is then missing for that point in time. Dott's vehicle types are translated into the names used by the large feed. Other providers keep the name from the map, for example `carvelo2go:E-CargoBike`.

### Data format

```text
timestamp,cell_id,provider_id,vehicle_type_id,count
2026-11-02T20:50:00Z,26377_3500,dott_st-gallen,dott_st-gallen:dott_scooter,1
```

- `timestamp`: point in time in **UTC**, rounded down to the interval. Convert to `Europe/Zurich` first to get the local time and weekday. Files are also named by UTC day.
- `cell_id`: cell in the 200 m grid, row and column. `collect.cell_center()` returns its center for the map.
- `count`: number of rentable vehicles. Disabled and reserved vehicles are not counted.
- Cells without a vehicle have **no row**. A missing cell therefore means "0 vehicles", as long as the point in time itself is in the data.

### Commands

The collector needs no extra packages, only Python 3.11 or newer.

```bash
python3 collector/collect.py
```

```bash
python3 collector/check_gaps.py
```

```bash
python3 -m unittest discover tests
```

## Analysis

`analysis/load_data.py` reads the data, converts the time to Swiss local time and leaves out known outages listed in `analysis/outages.csv`. One example is the daily profile per place, split into workdays and weekends:

```bash
python3 analysis/daily_profile.py st_gallen --vehicle scooter
```

## Running the app

The app needs the packages in `requirements.txt` (Python 3.11 or newer):

```bash
python3 -m pip install -r requirements.txt
```

```bash
python3 -m streamlit run Home.py
```

The app opens at http://localhost:8501. It needs an internet connection for the live scooters and the address search. Stop it with `Ctrl + C` in the terminal.

## App pages

Streamlit shows every file in `pages/` as its own page in the sidebar.

| Page | File | What it shows |
|---|---|---|
| Home | `Home.py` | Map of St. Gallen with the chance of a scooter in every 200 m cell at a chosen time today or tomorrow, the scooters standing there right now and a replay of a real day. |
| My Address | `pages/1_My_Address.py` | The chance for one address: the user types an address and picks a time, the page finds its cell, shows the chance in numbers and words, suggests a better cell within 300 m and shows a small map. |
| Model | `pages/2_Model.py` | How good the forecast is: the model against the evening baseline (Brier score, false alarms), explained in plain English, with its limits. All numbers come from `model_report()`. |
| Operator | `pages/3_Operator.py` | For the operator: which cells will probably be empty tomorrow morning and where moving scooters overnight pays off most (made-up, adjustable costs). |


## Model

ScootCast predicts the probability (0 to 1) that at least one rentable e-scooter stands in a 200 m cell in St. Gallen at a chosen time. The model is a HistGradientBoosting classifier (scikit-learn) with 15 features. Weather was tested and improved the forecast only slightly (about 1 %) in our November data, so the simpler model without weather is used.

The app gets the model through `model/predict.py` (`predict_cell()`, `predict_grid()`, `model_report()`) and computes the features the same way as the training:

- **Time**: hour, minute of the day, weekday, workday or weekend, lecture period.
- **Cell position**: latitude and longitude of the cell center.
- **History per cell**: how often the cell and its 3x3 area had a scooter at this hour on past workdays or weekends, read from `model/artifacts/cell_state.csv`.
- **Fleet state**: in training, the scooters in the cell, in its 3x3 area and in all of St. Gallen at 22:00 the evening before. The app uses the current live state from sharedmobility.ch instead. If the live feed fails, these three features are left empty and the model still answers.

To retrain, run these three commands in this order (the first one needs the collected data in `data/` and takes a few minutes):

```bash
python3 model/build_dataset.py --vehicle scooter
python3 model/train.py --save
python3 model/build_cell_state.py
```

The scores of the model and the baselines are shown on the Model page of the app and stored in `model/artifacts/model_scooter.json`; they are not repeated here, so they only live in one place. The reasoning behind each decision is in `model/model_decisions.md`.

Limits: the model only covers e-scooters, and only the cells in which scooters stood in at least 10 % of the snapshots (`n_cells` in `model_scooter.json`); every other cell gets 0. Because the app uses the live state instead of the state at 22:00, a forecast for tomorrow asked during the day can be less accurate than the scores suggest.

## Working with Claude Code

Open the folder in Claude Code. `CLAUDE.md` contains the project rules, `.claude/settings.json` the shared permissions and a hook that reminds about the AI citation. Three commands are available:

- `/sammlung`: checks whether data collection is running
- `/trends`: analyses the data and explains the patterns
- `/abgabe-check`: checks the current state against the 8 grading criteria

Personal settings belong in `.claude/settings.local.json`, which is not committed.

## Collaboration

The bot commits new data continuously. Always run `git pull --rebase` before pushing.

## Sources

- Vehicle data: Swiss Federal Office of Energy (SFOE), [sharedmobility.ch](https://sharedmobility.ch/gbfs.json), via opendata.swiss
- Address search: [Nominatim](https://nominatim.openstreetmap.org), © OpenStreetMap contributors, data under the [Open Database License (ODbL)](https://www.openstreetmap.org/copyright)
- Weather data for the ablation in `model/train.py`: [Open-Meteo](https://open-meteo.com), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Use of AI

The course rules require generated code to be cited in the source. Every generated file therefore carries an `AI citation` note at the top.
