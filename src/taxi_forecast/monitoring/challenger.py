"""Champion and challenger: retrain on a new month and promote only if it does better.

After a new month of data, a challenger (the served LightGBM, without weather) is fitted on
every hour before that month. The champion is the model in service. Both forecast every
day of the new month from midnight, as in the backtest, together with the seasonal naive
baseline, and are scored on what happened. The challenger replaces the champion only if
its WAPE is lower or equal. Neither model has seen the month it is scored on.

Outputs, in ``data/monitoring/``: ``retrain_<month>.json`` (metrics and decision) and, when
the challenger wins, ``champion/`` (the new champion, ``LightGBMQuantile.save`` format).

Usage::

    python -m taxi_forecast.monitoring.challenger --month 2026-09 --champion data/models/champion
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import timedelta
from pathlib import Path

import pandas as pd

from taxi_forecast.config import ProjectConfig, load_config, parse_month
from taxi_forecast.evaluation.folds import daily_origins, target_grid
from taxi_forecast.evaluation.metrics import score, seasonal_naive_scale
from taxi_forecast.evaluation.zones import top_zones
from taxi_forecast.features import base_table
from taxi_forecast.models.lightgbm_quantile import LightGBMQuantile
from taxi_forecast.models.seasonal_naive import SeasonalNaive
from taxi_forecast.monitoring.drift import monitoring_dir, month_bounds
from taxi_forecast.paths import default_data_dir

logger = logging.getLogger(__name__)


def score_month(model, base: pd.DataFrame, month: str, config: ProjectConfig) -> dict:
    """Return the metrics of ``model`` forecasting every day of ``month`` from midnight."""
    start, end = month_bounds(month, config.data.timezone)
    first = start.tz_convert(config.data.timezone).date()
    last = (end.tz_convert(config.data.timezone) - timedelta(days=1)).date()
    origins = daily_origins(first, last, config.forecast.origin_hour_local, config.data.timezone)
    zones = sorted(base["zone_id"].unique())
    grid = target_grid(origins, config.forecast.horizon_hours, zones)
    history = base[base["hour_utc"] <= grid["hour_utc"].max()]
    forecast = model.predict(history, grid).merge(
        base[["zone_id", "hour_utc", "pickups"]], on=["zone_id", "hour_utc"], how="left"
    )
    forecast = forecast.dropna(subset=["pickups"])  # the last hours may fall after the data
    scale = seasonal_naive_scale(base[base["hour_utc"] < start])
    return score(forecast, config.forecast.quantiles, scale)


def run(
    config: ProjectConfig, data_dir: Path, month: str, champion_dir: Path, output: Path
) -> dict:
    """Fit the challenger, score it against the champion on ``month``, write the decision."""
    year, number = parse_month(config.evaluation.test_start)
    test_start = pd.Timestamp(year=year, month=number, day=1, tz=config.data.timezone)
    panel = base_table.load(data_dir, columns=["zone_id", "hour_utc", "pickups"])
    zones = top_zones(panel, config.forecast.top_n_zones, before=test_start.tz_convert("UTC"))
    base = base_table.load(data_dir, zones=zones)
    start, _ = month_bounds(month, config.data.timezone)

    challenger = LightGBMQuantile(
        quantiles=config.forecast.quantiles,
        validation_months=config.evaluation.validation_months,
        timezone=config.data.timezone,
        name="lightgbm_no_weather",
    ).fit(base[base["hour_utc"] < start])
    champion = LightGBMQuantile.load(champion_dir)
    baseline = SeasonalNaive(config.forecast.quantiles, timezone=config.data.timezone).fit(
        base[base["hour_utc"] < start]
    )
    metrics = {
        name: score_month(model, base, month, config)
        for name, model in [
            ("challenger", challenger),
            ("champion", champion),
            ("seasonal_naive", baseline),
        ]
    }
    promoted = metrics["challenger"]["wape"] <= metrics["champion"]["wape"]
    output.mkdir(parents=True, exist_ok=True)
    if promoted:
        target = output / "champion"
        shutil.rmtree(target, ignore_errors=True)
        challenger.save(target)
        (target / "trained_before.txt").write_text(month + "\n", encoding="utf-8")
    decision = {"month": month, "promoted": promoted, "metrics": metrics}
    (output / f"retrain_{month}.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--month", required=True, help="new month, YYYY-MM")
    parser.add_argument("--champion", type=Path, required=True, help="directory of the champion")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    decision = run(
        load_config(), args.data_dir, args.month, args.champion, monitoring_dir(args.data_dir)
    )
    wape = {name: round(m["wape"], 4) for name, m in decision["metrics"].items()}
    logger.info("%s: WAPE %s; challenger promoted: %s", args.month, wape, decision["promoted"])


if __name__ == "__main__":
    main()
