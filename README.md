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

## Use of AI

The course rules require generated code to be cited in the source. Every generated file therefore carries an `AI citation` note at the top.
