# Data branch

This branch only holds the prepared base table used by the backtest workflow
(`.github/workflows/backtest.yml` on `main`), so that the models can be scored on GitHub
Actions without rebuilding the data.

- `base_hourly.tar.gz`: the base table (demand panel under cleaning rules version 3,
  Central Park weather and the New York calendar) for the 263 taxi zones, January 2023 to
  August 2026, with `calendar_hourly.parquet`. Built with
  `make pipeline START=2023-01 END=2026-08`; extract with `tar -xzf base_hourly.tar.gz -C data`.

Source data: NYC Taxi and Limousine Commission trip records and the Open-Meteo archive
(CC BY 4.0).
