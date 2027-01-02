# Design decisions

Each entry records a choice, the alternatives considered and why this one was kept.
New entries are added at the bottom as the project moves through its phases.

## D-001 · `src` layout with a single package

**Decision.** All code lives in `src/taxi_forecast/`, split into subpackages by stage
(ingestion, pipeline, features, models, evaluation, monitoring, serving).

**Why.** With a `src` layout, tests import the installed package rather than whatever
happens to be in the current folder, so a missing file or dependency fails in CI instead
of in production. Notebooks, DAGs and the API all import the same functions.

## D-002 · uv for Python versions, environments and the lockfile

**Alternatives.** pip + venv, Poetry, conda.

**Why.** One tool installs the right Python, creates the environment and writes a
cross-platform lockfile (`uv.lock`). The CI installs exactly the locked versions
(`uv sync --locked`), so a run on GitHub uses the same packages as a run on a laptop.

## D-003 · Python 3.12

**Why.** Every library of the stack supports it. Darts requires at least 3.11, and the
current NumPy (2.5) requires 3.12, so 3.11 would already pin older releases.

## D-004 · Optional dependency groups

**Decision.** Core dependencies (pandas, NumPy, PyArrow, PyYAML, holidays) are shared.
Heavier ones sit in optional groups: `spark`, `models`, `dl` and `serve`. Development tools
are in a separate `dev` group.

**Why.** The serving image installs only `serve`, without Spark, Darts or PyTorch, which
keeps it small and quick to start on Cloud Run. PyTorch alone weighs several gigabytes and
is only needed for the TFT.

## D-005 · Ruff for linting and formatting, enforced twice

**Why.** One fast tool replaces flake8, isort and black. It runs on every commit through
pre-commit and again in CI, so style issues never reach `main`. Docstrings follow the
Google convention.

## D-006 · Minimal CI from phase 0

**Decision.** A GitHub Actions workflow runs lint and tests on every pull request and on
pushes to `main`. Docker builds and deployment are added in phase 7.

**Why.** It costs nothing on a public repository and protects the project from the first
commit.

## D-007 · One YAML configuration file

**Decision.** Period, zones, weather point, horizon and quantiles live in
`configs/project.yaml`, loaded and validated by `taxi_forecast.config`.

**Why.** No magic numbers scattered in the code, and an invalid value (for example
quantiles without the median) fails immediately with a clear message.

## D-008 · pandas 2.3 rather than pandas 3

**Decision.** pandas is pinned below 3 (`pandas>=2.3,<3`).

**Why.** PySpark 4.2 warns that it does not fully support pandas 3 yet. Every other library
of the stack works with pandas 2.3, so the pin costs nothing and removes a source of subtle
conversion bugs between Spark and pandas. To be revisited when PySpark supports pandas 3.

## D-009 · Timestamps: New York wall clock in, UTC hours out

**Context.** The TLC data dictionary describes `tpep_pickup_datetime` as the moment the
meter was engaged but states no time zone. The values are New York wall-clock times; the
quality report checks it by showing the busiest and quietest hours of the day.

**Decision.** The panel is indexed by UTC hour. Each pickup is counted in its wall-clock
hour, then that hour is mapped to UTC (`taxi_forecast.pipeline.hours`):

- the hour skipped in March (02:00) does not exist; trips stamped in it are clock errors
  and are moved to 03:00, as Java and Spark do;
- the hour repeated in November (01:00) cannot be told apart in the data; its trips are
  split evenly between the two UTC hours.

A "month" is always a calendar month in New York time, like the TLC files.

**Why.** In UTC every hour exists exactly once, so a lag of 24 or 168 rows is always 24 or
168 hours. Indexing by wall clock would create a missing hour in March and a doubled hour
in November, which would corrupt the lags around those dates. Splitting the repeated hour
avoids both a spike and an artificial zero. Calendar features (hour of day, day of week)
are still computed in New York time.

**Alternative.** Keep all trips of the repeated hour in the first UTC hour: simpler, but it
creates a doubled hour followed by an empty one once a year.

## D-010 · One month at a time in Spark

**Decision.** The Spark job reads, cleans and aggregates one monthly file at a time, and
writes it as its own partition (`year=YYYY/month=M`), replacing that partition only.

**Why.** Memory stays bounded whatever the length of the period: a synthetic month of
3.5 million trips takes about 50 seconds and 2.5 GB of RAM on two cores. A month can be
re-run on its own (idempotent), which is what the monthly Airflow DAG will do. Reading
months separately also sidesteps the small schema differences between TLC years.

## D-011 · Quality rules, counted one by one

**Decision.** The panel counts every pickup that happened, exactly once. Exact duplicate
rows are removed first. Each remaining trip is then flagged with the first rule it breaks,
in this order: pickup outside the file's month, invalid zone (missing, unknown, or
264-265), reversal record, negative duration, duration over 6 hours, no ride (the taxi did
not move and the meter ran for less than 60 seconds), distance over 100 miles. The counts
per rule are written to a JSON report per month and summarized in `docs/data_quality.md`.

**Why.** Counting each trip under one rule only makes the counts add up to the number of
trips removed, so the report can be checked by simple addition. Thresholds live in
`configs/project.yaml`. The first version of the rules was replaced after looking at the
real data (D-013); every report records the `rules_version` that produced it, and reports
from different versions are never summarized together.

## D-012 · A complete panel with explicit zeros, checked twice

**Decision.** The panel is the full grid of 263 zones x every UTC hour of the month,
left-joined to the pickup counts, with 0 where no trip started. Before a month is accepted,
the job checks that the grid has exactly one row per zone and hour, and that the panel
holds exactly as many pickups as trips kept.

**Why.** Without explicit zeros, the row "24 rows earlier" is not "24 hours earlier" for
quiet zones, and every lag feature is silently wrong. The two checks turn that kind of bug
into an immediate error.

## D-013 · Rules revised after checking January-March 2025 (rules version 2)

**Context.** The first rules (version 1) dropped every trip with a zero distance or a
duration of zero or less. On the real data of January to March 2025 (11.2 million trips),
three checks showed that they removed real pickups and kept duplicates:

| Finding | Evidence | Effect of version 1 |
| --- | --- | --- |
| Vendor 7 never records the dropoff time | 100 % of its trips have dropoff = pickup, with normal distances and fares; its share grows from 0.03 % (January) to 0.52 % (March) | All its trips dropped: a demand drop that would grow over time and look like a trend |
| 2.6 % of trips have a zero distance | 60 % of them last over a minute, cost more than zero and are not voided: mostly "flex fare" trips (payment type 0) whose distance is not recorded | Real pickups dropped, unevenly: 2.4 % of trips in a typical top-50 zone, up to 6 % in Harlem |
| 1.4 % of trips are reversal records | A negative fare whose trip (same vendor, pickup, dropoff and zones) also appears with the opposite fare; payment types are dispute (63 %), cash (24 %) and no charge (13 %) | The same pickup counted twice; JFK and LaGuardia are the most affected zones |

Negative fares alone are not a reliable signal: in March, 3.6 % of trips have a negative
`fare_amount` and no twin, and 95 % of those are flex-fare trips with a positive total
(92 % with a real distance).

**Decision (version 2).** Keep a trip whose dropoff equals its pickup when the taxi moved;
keep a trip with no distance when the meter ran for at least 60 seconds; drop the
negative-fare twin of a reversed trip; drop only negative durations (dropoff before pickup,
298 trips in three months).

**Result.** 97.7 % of trips are kept instead of 96.9 %. Over the 50 busiest zones (92 % of
pickups), the counts change by -4.7 % (JFK, where version 1 counted reversals twice) to
+4.5 % (Central Harlem and Morningside Heights, where it dropped flex-fare trips).

## D-014 · Incremental runs, robust reads

**Decision.** `make panel` skips a month when its quality report was written by the current
rules version from a raw file of the same size, so a run over the full period only builds
new or changed months (`make panel FORCE=1` rebuilds everything). A raw file whose
timestamps are stored in nanoseconds, which Spark cannot read, is converted to
microseconds in a temporary copy first.

**Why.** The monthly Airflow DAG (phase 8) only needs to process the newly published month,
and an interrupted run over 44 months can resume where it stopped. A rules change bumps the
version, which forces a rebuild of every month, so the panel never mixes two versions.

## D-015 · A Spark job sized for a laptop

**Context.** On an 8 GB Windows laptop, WSL2 sees about half of the RAM. The first full
run took 20 minutes for one month, against about one minute on a machine with more memory:
the JVM's 3 GB heap pushed the VM into swap.

**Decision.** Exact duplicates are found on a 64-bit hash of all the raw columns plus the
seven columns the rules use, instead of shuffling all twenty columns, and the narrow rows
are cached once. The driver memory defaults to 40 % of the visible RAM, between 1 and 3 GB
(`SPARK_DRIVER_MEMORY` overrides it), and the job logs the memory it uses.

**Result.** On January 2023, peak memory falls from 3.2 GB to 1.6 GB with a 1 GB driver,
the run takes 44 seconds instead of 63 on the same machine, and the counts are identical.

## D-016 · Trips that cross the fall-back hour (rules version 3)

**Context.** Over the 44 months, the "negative duration" rule removed fewer than 50 trips a
month, except in November: 783, 1,066 and 1,423 in 2023, 2024 and 2025. In November 2025,
1,430 of them were picked up and dropped off between 01:00 and 01:59 on 2 November, the
night clocks fall back, with a median distance of 3.75 miles and a positive fare for 93 %.
They are real trips picked up during the first 01:00-01:59 (EDT) and dropped off during the
second one (EST), so their wall-clock dropoff looks earlier than their pickup. Version 2
removed 12 % of the trips picked up in that hour.

**Decision.** When both timestamps fall in the repeated hour and the dropoff looks earlier,
the duration is corrected by one hour instead of the trip being treated as a clock error.
The same wall-clock times on any other night are still clock errors.

**Result.** In November 2025, negative durations fall from 1,423 to 4 and the two UTC hours
of the repeated 01:00 hold 5,730 and 5,626 pickups, between their neighbours (9,657 and
3,777).

## D-017 · Weather: one point, from a reanalysis archive

**Decision.** Hourly weather comes from the Open-Meteo historical archive for one point,
Central Park: temperature, precipitation, rain, snowfall, wind speed and weather code. It
is stored per New York calendar month with every UTC hour, like the panel, and the same
values are used for every taxi zone.

**Why.** The busiest zones lie within a few kilometres of Central Park, and rain or snow
affect the whole city at once; per-zone weather would add little for much more data. The
archive is a reanalysis (a model fitted to observations), not a station record: it has no
gaps, which a station often has. It lags real time by a few days, so a month is only
written once every hour is available.

**Limit.** Using observed weather when scoring a forecast assumes the weather was known in
advance. The backlog item S1-15 replaces it with the forecast issued the day before, for
the test period, to measure the cost of that assumption.

## D-018 · Calendar facts, not encodings

**Decision.** The calendar table stores facts per UTC hour: New York date and hour,
weekday, US federal holidays with their observed days, the day before and after each one,
New York State holidays apart, UTC offset and clock-change days. Encodings (cyclical hours,
one-hot weekdays) are left to each model.

**Why.** Federal holidays close offices and change commuting; New York State holidays
such as Lincoln's Birthday mostly do not, so mixing them would blur the signal. Every
column is known in advance, so the table is built one month past the last month of trips
and covers the hours being forecast.

## D-019 · Base table built with pandas, without lag features

**Decision.** The base table joins panel, weather and calendar month by month with
pandas, one partition per month. It holds no lag or rolling features.

**Why.** A month is about 195,000 rows: pandas joins it in a fraction of a second, less
than Spark takes to start. Lag features depend on the forecast origin (only data before
it may be used), so they are computed inside the backtest, where the leakage test can
check them, instead of being stored once for all origins.

## D-020 · Rolling-origin backtest with daily origins and quarterly refits

**Decision.** A forecast is issued every day of the test year (September 2025 to August
2026) at midnight New York time, for the next 24 UTC hours, using only the hours before the
origin. The year is split into four folds of three months; each model is fitted once at the
start of a fold, on every hour before it (expanding window), and used for every origin of
the fold. The last two months of a fold's training data may serve for early stopping, never
the test hours. Every model is scored on the same top-N zones, ranked by pickups over the
twelve months before the test year.

**Why.** Daily origins reproduce how the service would be used: 365 forecasts per zone
instead of one train/test split, covering every season. Refitting every three months
instead of every month divides the training cost by three, which keeps Prophet (one model
per zone) and the TFT affordable, while the forecasts still use the latest observed hours
through their lag features. Ranking zones before the test year keeps test data out of the
choice.

**Leakage test.** For a given origin, the forecasts are computed twice, once after
replacing every pickup count at or after the origin with random numbers; they must be
identical (`taxi_forecast.evaluation.leakage`). Weather is left untouched on purpose: the
backtest uses the observed weather as a perfect forecast (D-017).

## D-021 · Seasonal naive baseline with empirical quantiles

**Decision.** The median forecast of an hour is the count of the same hour one week
earlier. P10 and P90 add to it the 10th and 90th percentiles of the errors this rule made
over the last 26 weeks of training data, per zone and New York hour of the day; forecasts
are floored at zero and quantiles never cross the median.

**Why.** The weekly naive forecast is the reference every model must beat (the MASE is
measured against it). Taking its intervals from its own past errors makes it a fair
probabilistic baseline too, so the pinball loss and the interval coverage of the other
models can be compared with something. Errors are larger in busy hours, hence one set of
quantiles per zone and hour of the day.

## D-022 · Forecast the 50 busiest zones

**Decision.** Every model is scored on the 50 zones with the most pickups over September
2024 to August 2025, the twelve months before the test year.

**Why.** They hold 91.8 % of pickups that year and 90.2 % in the test year, and the list is
stable: 48 to 50 of them are in each calendar year's own top 50. Fewer than 2 % of their
zone-hours are empty, so relative errors stay meaningful, whereas half of all zone-hours
citywide have no pickup. Fifty series keep Prophet (one model per zone) and the TFT
affordable. The remaining 213 zones share less than 10 % of the demand.

## D-023 · Conformal calibration of the LightGBM intervals

**Context.** The first LightGBM backtest put 76 % of actual values inside its P10-P90
interval instead of 80 %: quantile boosters fitted on past data are a little overconfident
on new months.

**Decision.** The interval is widened by conformalized quantile regression (Romano et al.,
2019), in its scaled form. On the two validation months held out of each fold's training,
every hour gets the score max(P10 - y, y - P90) / (P90 - P10); each forecast interval is
then widened on both sides by the 80th percentile of these scores times its own width. The
median is unchanged.

**Why.** The method is simple, model-agnostic and guarantees the nominal coverage on data
that look like the calibration months. Scaling by the width keeps the intervals of quiet
zones narrow and those of busy zones wide, where a fixed number of pickups would not.

## D-024 · Serve LightGBM without weather

**Context.** On the test year, LightGBM with the observed weather reaches a WAPE of 15.0 %,
and the same model without any weather input 14.8 % (docs/results.md). The pickups of the
previous days already carry most of what the weather explains at this scale, and the
rare storms that matter (D-017, data notes) are too few to learn from.

**Decision.** The served model is LightGBM without weather.

**Why.** It is as accurate, and it removes the "oracle" assumption altogether: in
production it would need no weather forecast, so its backtest score is what it would
really achieve. The weather features stay available, and the comparison stays in the
results table.

## D-025 · Render instead of Cloud Run

**Context.** Cloud Run needs a Google Cloud billing account backed by a payment card, even
within its free tier or the free trial (which also places a temporary hold on the card).

**Decision.** The API is deployed on Render's free instance type, from an image built and
tested by GitHub Actions and published on GitHub Container Registry.

**Why.** It costs nothing and needs no card, and it keeps the same delivery chain: a
container image built in CI, tested, published and rolled out automatically. The free
instance sleeps after 15 minutes idle and has 512 MB of memory, so the API was slimmed to
fit (features precomputed in the bundle, lean history, row filtering per request). The
image does not depend on Render and would run on Cloud Run unchanged.

## D-026 · Monthly DAG: drift report, scheduled or triggered retraining, champion and challenger

**Decision.** An Airflow DAG runs on the 5th of each month on the month TLC has just
published (about 75 days earlier): it ingests the trips and the weather, builds the panel
with Spark, extends the base table, runs an Evidently drift report of the served model's
inputs and target against the twelve months before, and then decides. It retrains on the
quarterly schedule of the backtest (new folds start in March, June, September and
December), or out of schedule when at least half of the monitored columns drift. A
retraining fits a challenger on every hour before the month and scores it against the
champion on every day of the month, with the seasonal naive baseline for reference; the
challenger is promoted only if its WAPE is lower or equal.

**Why.** Scoring both models on a month neither has seen is the same protocol as the
backtest, so a promotion is always justified by data. Retraining on the backtest's schedule
keeps production consistent with the reported results, and the drift gate catches a sudden
change (like the June 2026 shift outside Manhattan) without waiting for the next quarter.

**Where it runs.** GitHub Actions runs the DAG each month with `airflow dags test`, which
executes every task in order without a scheduler or a server to host. Airflow lives in its
own environment because its pinned dependencies (pandas 3) conflict with the project's
(D-008); each task calls a project module through `uv run`. Reports go to the `monitoring`
branch, the extended base table to `data` and a promoted champion to `models`.
