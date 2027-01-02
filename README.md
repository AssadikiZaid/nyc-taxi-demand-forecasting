# NYC taxi demand forecasting

Hourly forecasts of yellow-taxi pickups for each New York City taxi zone, 24 hours ahead,
with P10 / P50 / P90 quantiles.

> Every figure below comes from a run logged to MLflow and reproducible with one command.

**Live demo: [nyc-taxi-forecast-494g.onrender.com](https://nyc-taxi-forecast-494g.onrender.com/)**
(API documentation at [`/docs`](https://nyc-taxi-forecast-494g.onrender.com/docs)). It runs on
a free instance that sleeps when idle: the first visit takes about a minute to load.

## What the project does

Every day at midnight (New York time), the system forecasts the number of taxi pickups in
each zone for each of the next 24 hours. It is built on the public
[NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page),
enriched with hourly weather and a holiday calendar.

Four approaches will be compared on the same rolling-origin backtest: a seasonal naive
baseline, Prophet (one model per zone), a global LightGBM model on lag features, and a
Temporal Fusion Transformer (Darts). The best one is served by a containerized FastAPI
service on Render, retrained monthly by Airflow and monitored for drift with
Evidently.

## Results

Rolling-origin backtest on the 50 busiest zones (92 % of pickups): a forecast of the next
24 hours every day at midnight, over a whole test year (September 2025 to August 2026),
with models refitted every three months. Full table and definitions in
[docs/results.md](docs/results.md).

| Model | WAPE | MAE (pickups / hour) | P10-P90 coverage (target 80 %) |
| --- | ---: | ---: | ---: |
| Seasonal naive (same hour last week) | 22.8 % | 21.6 | 79.8 % |
| Prophet (one model per zone) | 31.3 % | 29.7 | 73.0 % |
| TFT (Darts) | 21.2 % | 20.1 | 63.3 % |
| LightGBM with observed weather | 15.0 % | 14.2 | 79.9 % |
| **LightGBM without weather (served)** | **14.8 %** | **14.0** | **79.8 %** |

The global LightGBM on lag features cuts the error of the seasonal baseline by a third and,
after conformal calibration, gives well calibrated intervals. Weather adds nothing at this
scale, so the served model needs no weather forecast. Prophet, with no lag features, cannot
follow the level shifts of 2025-2026; the TFT, trained on a CPU budget (20 epochs on GitHub's
runners), only just beats the baseline and its intervals are too narrow. The analysis behind these choices is in
[notebooks/01_exploratory_analysis.ipynb](notebooks/01_exploratory_analysis.ipynb) and
[docs/data_notes.md](docs/data_notes.md).

## Architecture

```mermaid
flowchart LR
  subgraph sources[Public data]
    TLC[NYC TLC monthly<br/>trip files]
    OM[Open-Meteo<br/>hourly weather]
  end
  subgraph pipeline[Data pipeline]
    SP[PySpark: cleaning rules,<br/>complete zone x hour panel]
    BASE[Base table: demand,<br/>weather, calendar]
  end
  subgraph modelling[Modelling]
    BT[Rolling-origin backtest:<br/>naive, Prophet, LightGBM, TFT]
    MLF[(MLflow: runs and<br/>registry, alias champion)]
  end
  subgraph ops[GitHub Actions]
    CI[CI: ruff, pytest]
    DAG[Monthly Airflow DAG:<br/>ingest, Evidently drift,<br/>champion vs challenger]
    CD[Deploy: bundle, image,<br/>test, ghcr.io]
  end
  API[FastAPI + web page<br/>on Render]
  TLC --> SP --> BASE --> BT --> MLF
  OM --> BASE
  BT -->|best model| CD --> API
  DAG --> SP
  DAG -->|promotion| MLF
```

Every step is one command (`make pipeline`, `make backtest`, `make bundle`, `make serve`)
and runs the same on a laptop or on GitHub's runners. Design decisions and their reasons
are logged in [docs/decisions.md](docs/decisions.md) (D-001 to D-026).

![The web interface: 24-hour forecast with its P10-P90 band against the actual pickups, map of the forecast zones, table of zones](docs/figures/app_interface.png)

## Roadmap

| Phase | Content | Status |
| --- | --- | --- |
| 0 | Project setup: tooling, tests, CI | Done |
| 1 | Ingestion and PySpark pipeline: complete zone x hour panel | Done |
| 2 | Weather and calendar enrichment, exploratory analysis | Done |
| 3 | Rolling-origin backtest, metrics, MLflow tracking, seasonal baseline | Done |
| 4 | Global LightGBM with lag features and quantile objectives | Done |
| 5 | Prophet and TFT on the same folds | Done |
| 6 | FastAPI service, web interface and Docker image | Done |
| 7 | CI/CD and deployment (GitHub Actions, GitHub Container Registry, Render) | Done |
| 8 | Airflow monthly retraining and Evidently drift reports | Done |
| 9 | Documentation, architecture diagram, interview notes | Done |

## Getting started

Requirements: Linux, macOS or WSL2 on Windows, with `git`, `make`, `curl` and
[uv](https://docs.astral.sh/uv/). Java 17 or later is needed from phase 1 (PySpark).
[docs/development_setup.md](docs/development_setup.md) walks through a fresh WSL2 install.

```bash
git clone https://github.com/AssadikiZaid/nyc-taxi-demand-forecasting.git
cd nyc-taxi-demand-forecasting
make doctor   # check the required tools
make setup    # create the environment (Python 3.12, PySpark, dev tools) and git hooks
make test     # run the test suite
```

Run `make` with no argument to list every command.

## Data pipeline

```bash
make pipeline                              # January to March 2025, the development sample
make pipeline START=2023-01 END=2026-08    # the full period
```

`make pipeline` runs five steps, which can also be called one by one:

1. `make data` downloads the monthly TLC files and the taxi zone table. Files already on
   disk are skipped, so the command can be re-run safely.
2. `make weather` downloads the hourly weather at Central Park from the Open-Meteo archive,
   one file per month; complete months are skipped.
3. `make panel` builds, with PySpark, the hourly number of pickups for every taxi zone and
   every UTC hour, with explicit zeros, in `data/processed/demand_hourly/`. Each month also
   gets a JSON quality report in `data/quality/`. Months already built with the current
   rules are skipped; `make panel FORCE=1` rebuilds them.
4. `make calendar` builds the hourly calendar (holidays, weekdays, clock changes) for the
   period set in `configs/project.yaml`, plus one month to cover the hours being forecast.
5. `make base-table` joins demand, weather and calendar into
   `data/processed/base_hourly/`, one row per zone and hour.

`make quality-report` then summarizes the monthly reports in
[docs/data_quality.md](docs/data_quality.md), and `make summary` prints an overview of the
panel in a few seconds, offline.

The cleaning rules, the time-zone handling and the checks run on every month are explained
in [docs/decisions.md](docs/decisions.md) (D-009 to D-019): the rules were revised after
checking the real data, which showed one vendor never recording dropoff times, some
trips appearing twice through reversal records and real trips crossing the fall-back
hour. Facts about the data worth knowing before modeling are in
[docs/data_notes.md](docs/data_notes.md). Data files stay out of git; set
`TAXI_FORECAST_DATA_DIR` to keep them on another drive.

## Models and API

```bash
make backtest MODEL=lightgbm   # score a model on the test year, logged to MLflow
make mlflow-ui                 # browse the runs
make bundle                    # fit the served model's fold models for the API
make serve                     # API and web interface on http://127.0.0.1:8000
```

The four models share one interface (`fit`, then `predict` on a grid of zones, origins and
hours) and one leakage test, which corrupts every pickup after the origin and checks that
the forecasts do not move. Prophet and the TFT are too slow for a laptop: the **Backtest**
workflow runs them on GitHub Actions and pushes their results to the `backtest-results`
branch.

The API (`POST /forecast`, `GET /zones`, `GET /results`, docs at `/docs`) replays the test
year: TLC data are published about two months late, so it shows, for any day, the forecast
issued at midnight next to what happened. Its web page draws the zone map, the 24-hour
forecast with its interval and the model comparison.

Each backtest is a parent run in MLflow with one child run per fold; the served model is
registered as `nyc-taxi-demand` and the `champion` alias follows each promotion
(`python -m taxi_forecast.evaluation.registry`).

| Backtest runs compared in MLflow | Model registry |
| --- | --- |
| ![MLflow charts of the five backtests](docs/figures/mlflow_runs.png) | ![MLflow registry with the champion alias on version 2](docs/figures/mlflow_registry.png) |

## Monitoring and retraining

The Airflow DAG [`dags/monthly_retrain.py`](dags/monthly_retrain.py) runs every month on
GitHub Actions (**Monthly retraining** workflow): it ingests the month TLC has just
published, builds its panel with Spark, produces an Evidently drift report, and retrains on
the backtest's quarterly schedule or whenever drift is detected. A retrained challenger
replaces the champion only if it forecasts the new month better (D-026). Reports are on the
[`monitoring`](../../tree/monitoring) branch.

First runs, on the two months published after the test year:

| Month | Drifted columns | Retraining | WAPE challenger / champion / baseline | Decision |
| --- | ---: | --- | --- | --- |
| September 2026 | 17 % | scheduled (new quarter) | 15.0 % / 14.95 % / 22.3 % | champion kept |
| October 2026 | 67 % (dataset drift) | triggered by drift | 11.75 % / 11.78 % / 15.4 % | challenger promoted |

## Repository layout

```
├── configs/              # project configuration (period, zones, horizon, quantiles)
├── src/taxi_forecast/
│   ├── ingestion/        # TLC files, taxi zones, weather, holidays
│   ├── pipeline/         # PySpark jobs: cleaning, hourly aggregation, complete panel
│   ├── features/         # calendar, weather, lags and rolling statistics, leakage-free
│   ├── models/           # baseline, LightGBM, Prophet, TFT behind one interface
│   ├── evaluation/       # rolling-origin backtest and metrics
│   ├── monitoring/       # Evidently drift reports
│   └── serving/          # FastAPI application
├── tests/
├── dags/                 # Airflow DAGs
├── notebooks/            # exploratory analysis only
├── docker/               # service image and local compose file
├── scripts/              # helper scripts
└── docs/                 # setup guide and design decisions
```

Optional dependency groups keep each environment small: `spark`, `models`, `dl` (Darts and
PyTorch) and `serve`. For example, `uv sync --extra spark` adds PySpark.

## Design decisions

Choices and their reasons are logged in [docs/decisions.md](docs/decisions.md).

## License

[MIT](LICENSE)
