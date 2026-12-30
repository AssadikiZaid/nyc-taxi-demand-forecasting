# Sprint 1 backlog

**Sprint goal:** a reproducible baseline. The cleaned demand panel is enriched with weather
and calendar data, and the seasonal baseline is scored by the rolling-origin backtest and
tracked in MLflow.

**Dates:** 30 December 2026 to 4 January 2027, replanned after a pause (first planned for
21 October to 4 November 2026). The project is delivered by mid-January 2027, so the
next sprints cover models, API and interface (Sprint 2), then deployment, retraining and
monitoring (Sprint 3).
**Already done before this sprint:** project setup and CI (phase 0); ingestion and PySpark
panel for January 2023 to August 2026, with data quality rules (phase 1).

Priority: Must / Should / Could. Estimates in hours of work (machine time not counted).
Each task becomes one card on the GitHub Projects board, which keeps GitHub's default
Status columns: Todo, In Progress and Done. New cards start in Todo.

## Close phase 1

### S1-01 · Rebuild the panel with rules v3 and publish the quality report
- Must · 1 h · data
- Done when: the 44 monthly reports carry rules version 3, `docs/data_quality.md` is
  regenerated and pushed, and CI is green.

### S1-02 · Push from the laptop and set up the GitHub Projects board
- Must · 1 h · devops
- Done when: `git push` works from WSL; the board exists with the columns above and holds
  every task of this backlog.

## Phase 2 · Enrichment and exploration

### S1-03 · Download hourly weather for Central Park
- Must · 3 h · data
- Open-Meteo historical API, January 2023 to August 2026: temperature, precipitation, rain,
  snowfall, wind, weather code.
- Done when: `make weather` is idempotent like `make data`, the hourly table has no gap,
  and tests cover the download and the time zone handling.

### S1-04 · Build the calendar table
- Must · 2 h · data
- US and New York holidays, the day before and after, weekends, clock-change days, all in
  New York time.
- Done when: one row per UTC hour with these flags, with tests on known dates
  (Thanksgiving, 4 July, clock changes).

### S1-05 · Join panel, weather and calendar into one base table
- Must · 3 h · data
- Done when: one row per zone and UTC hour with demand, weather and calendar columns; row
  count equals the panel's; tests check the join on clock-change days.

### S1-06 · Exploratory analysis notebook
- Should · 4 h · analysis
- Daily, weekly and yearly patterns; the trend from 2023 to 2026; congestion pricing
  (January 2025); the June 2026 change outside Manhattan; the effect of rain.
- Done when: the notebook runs from top to bottom and its main findings are summarized in
  `docs/data_notes.md`.

### S1-07 · Choose the zones to forecast (top N)
- Must · 1 h · analysis
- Done when: the share of pickups covered by the top N zones is plotted, N is chosen and
  stays stable across years, and the choice is logged in `docs/decisions.md`.

## Phase 3 · Evaluation and baseline

### S1-08 · Define the forecasting task and the folds in code
- Must · 2 h · evaluation
- Origin every day at 00:00 New York time, horizon 24 hours, last usable hour = origin
  minus one hour; test year September 2025 to August 2026, split into 4 folds of 3 months;
  models refitted at the start of each fold on every hour before it (D-020).
- Done when: the folds are generated from `configs/project.yaml` and tested.

### S1-09 · Leakage test
- Must · 2 h · evaluation
- Done when: a test replaces every value after the origin with noise and checks that the
  inputs of the 24 forecasts do not change.

### S1-10 · Metrics module
- Must · 3 h · evaluation
- MAE, RMSE, WAPE, MASE against the t-168 h baseline, pinball loss per quantile, P10-P90
  coverage and mean interval width.
- Done when: every metric is tested on small hand-computed examples.

### S1-11 · Seasonal baseline model
- Must · 2 h · model
- Same hour last week (t-168 h); P10 and P90 from the empirical quantiles of its past
  errors. Uses the common interface `fit(train)` / `predict(origin, horizon)`.
- Done when: it predicts P10, P50 and P90 for every zone and hour, with tests.

### S1-12 · Rolling-origin backtest runner
- Must · 3 h · evaluation
- Done when: one command scores any model on the test folds and returns metrics by fold,
  zone and hour of the day.

### S1-13 · Track backtests in MLflow
- Must · 2 h · mlops
- Local MLflow server (SQLite backend); each backtest logs its parameters, metrics and
  result files.
- Done when: the baseline run appears in the MLflow interface with its 4 folds.

### S1-14 · Baseline results report
- Should · 1 h · docs
- Done when: `docs/results.md` shows the baseline's metrics (mean and spread over folds)
  and its error by hour of the day, all taken from the MLflow run.

### S1-15 · Archived next-day weather forecasts
- Could · 2 h · data
- Open-Meteo "previous runs" API: the forecast made the day before, for the test period,
  to replace the observed weather when scoring models.
- Done when: the table exists for September 2025 to August 2026 and its coverage is
  checked.

### S1-16 · Update the README and the roadmap
- Should · 0.5 h · docs
- Done when: the README states the status of phases 1 to 3 and links to the new documents.

**Total:** 16 tasks, about 32.5 hours, of which 25 hours are Must.
