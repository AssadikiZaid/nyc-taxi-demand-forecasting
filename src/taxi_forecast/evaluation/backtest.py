"""Rolling-origin backtest: score a model on every daily origin of the test year.

For each fold, the model is fitted on every hour before the fold, then forecasts the next
24 hours from each midnight of the fold. Forecasts are compared with what happened, and the
metrics are reported overall, by fold, by zone and by New York hour of the day. Every run
is logged to MLflow (parameters, metrics, tables and forecasts), and the same files are
written to ``data/backtests/<model>/``.

Usage::

    python -m taxi_forecast.evaluation.backtest --model seasonal_naive
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from taxi_forecast.config import ProjectConfig, load_config, parse_month
from taxi_forecast.evaluation.folds import Fold, make_folds, target_grid
from taxi_forecast.evaluation.metrics import (
    quantile_column,
    score,
    score_by,
    seasonal_naive_scale,
)
from taxi_forecast.evaluation.zones import top_zones
from taxi_forecast.features import base_table
from taxi_forecast.models.base import PREDICTION_KEYS, Forecaster
from taxi_forecast.models.lightgbm_quantile import LightGBMQuantile
from taxi_forecast.models.prophet_zones import ProphetZones
from taxi_forecast.models.seasonal_naive import SeasonalNaive
from taxi_forecast.models.tft import TFT
from taxi_forecast.paths import backtests_dir, default_data_dir

logger = logging.getLogger(__name__)

ModelFactory = Callable[[ProjectConfig], Forecaster]

MODELS: dict[str, ModelFactory] = {
    "seasonal_naive": lambda config: SeasonalNaive(
        quantiles=config.forecast.quantiles, timezone=config.data.timezone
    ),
    "lightgbm": lambda config: LightGBMQuantile(
        quantiles=config.forecast.quantiles,
        weather_features=config.weather.hourly_variables,
        validation_months=config.evaluation.validation_months,
        timezone=config.data.timezone,
    ),
    "prophet": lambda config: ProphetZones(
        quantiles=config.forecast.quantiles, timezone=config.data.timezone
    ),
    "tft": lambda config: TFT(quantiles=config.forecast.quantiles, timezone=config.data.timezone),
    # Same model without weather: measures what the observed-weather assumption is worth.
    "lightgbm_no_weather": lambda config: LightGBMQuantile(
        quantiles=config.forecast.quantiles,
        validation_months=config.evaluation.validation_months,
        timezone=config.data.timezone,
        name="lightgbm_no_weather",
    ),
}


@dataclass
class BacktestResult:
    """Forecasts of every fold, joined with the actual pickups."""

    model: str
    quantiles: tuple[float, ...]
    timezone: str
    predictions: pd.DataFrame
    scales: dict[int, float]
    seconds: dict[int, float] = field(default_factory=dict)

    @property
    def scale(self) -> float:
        """Seasonal naive MAE averaged over the folds, used for MASE outside a fold."""
        return float(np.mean(list(self.scales.values())))

    def overall(self) -> dict[str, float]:
        """Return the metrics over every forecast of the test year."""
        return score(self.predictions, self.quantiles, self.scale)

    def by_fold(self) -> pd.DataFrame:
        """Return the metrics of each fold, each with the MASE scale of its training data."""
        rows = {
            number: score(group, self.quantiles, self.scales[number])
            for number, group in self.predictions.groupby("fold")
        }
        table = pd.DataFrame.from_dict(rows, orient="index")
        table.index.name = "fold"
        return table

    def by_zone(self) -> pd.DataFrame:
        """Return the metrics of each zone."""
        return score_by(self.predictions, "zone_id", self.quantiles, self.scale)

    def by_hour(self) -> pd.DataFrame:
        """Return the metrics of each New York hour of the day."""
        local_hour = self.predictions["hour_utc"].dt.tz_convert(self.timezone).dt.hour
        frame = self.predictions.assign(local_hour=local_hour)
        return score_by(frame, "local_hour", self.quantiles, self.scale)


def check_predictions(predictions: pd.DataFrame, grid: pd.DataFrame, quantiles) -> None:
    """Raise ``ValueError`` unless the forecasts cover the grid with ordered quantiles."""
    columns = [quantile_column(level) for level in quantiles]
    if len(predictions) != len(grid):
        raise ValueError(f"{len(predictions)} forecasts for {len(grid)} rows of the grid")
    if predictions[columns].isna().any().any():
        raise ValueError("some forecasts are missing")
    values = predictions[columns].to_numpy()
    if (np.diff(values, axis=1) < -1e-9).any():
        raise ValueError("some quantile forecasts cross")


def run_backtest(
    model_factory: Callable[[], Forecaster],
    base: pd.DataFrame,
    folds: list[Fold],
    horizon: int,
    quantiles: tuple[float, ...],
    timezone: str,
) -> BacktestResult:
    """Fit and score a model on every fold; ``base`` holds the zones to forecast."""
    zones = sorted(base["zone_id"].unique())
    actuals = base[["zone_id", "hour_utc", "pickups"]]
    predictions, scales, seconds, name = [], {}, {}, ""
    for fold in folds:
        started = time.perf_counter()
        train = base[base["hour_utc"] < fold.start]
        model = model_factory()
        name = model.name
        model.fit(train)
        grid = target_grid(fold.origins, horizon, zones)
        last_hour = grid["hour_utc"].max()
        forecast = model.predict(base[base["hour_utc"] <= last_hour], grid)
        check_predictions(forecast, grid, quantiles)

        forecast = forecast.merge(actuals, on=["zone_id", "hour_utc"], how="left")
        if forecast["pickups"].isna().any():
            raise ValueError(f"{fold.label}: the panel lacks actual values for some hours")
        predictions.append(forecast.assign(fold=fold.number))
        scales[fold.number] = seasonal_naive_scale(train)
        seconds[fold.number] = time.perf_counter() - started
        logger.info("%s: %d forecasts in %.1f s", fold.label, len(forecast), seconds[fold.number])

    columns = [*PREDICTION_KEYS, "fold", "pickups"]
    columns += [quantile_column(level) for level in quantiles]
    table = pd.concat(predictions, ignore_index=True)[columns]
    return BacktestResult(name, quantiles, timezone, table, scales, seconds)


def write_outputs(result: BacktestResult, output_dir: Path, params: dict) -> dict[str, Path]:
    """Write the forecasts, the metric tables and a JSON summary; return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    by_fold = result.by_fold()
    summary = {
        "model": result.model,
        "params": params,
        "overall": result.overall(),
        "fold_mean": by_fold.mean().to_dict(),
        "fold_std": by_fold.std(ddof=1).to_dict() if len(by_fold) > 1 else {},
        "seconds_per_fold": result.seconds,
        "naive_scale_per_fold": result.scales,
        "quantiles": list(result.quantiles),
        "timezone": result.timezone,
    }
    paths = {
        "summary": output_dir / "summary.json",
        "by_fold": output_dir / "metrics_by_fold.csv",
        "by_zone": output_dir / "metrics_by_zone.csv",
        "by_hour": output_dir / "metrics_by_hour.csv",
        "predictions": output_dir / "predictions.parquet",
    }
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    by_fold.to_csv(paths["by_fold"])
    result.by_zone().to_csv(paths["by_zone"])
    result.by_hour().to_csv(paths["by_hour"])
    result.predictions.to_parquet(paths["predictions"], index=False)
    return paths


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--zones", type=int, default=config.forecast.top_n_zones)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--no-mlflow", action="store_true", help="do not log the run to MLflow")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    folds = make_folds(config.evaluation, config.forecast, config.data.timezone)
    year, month = parse_month(config.evaluation.test_start)
    test_start = pd.Timestamp(year=year, month=month, day=1, tz=config.data.timezone)
    panel = base_table.load(args.data_dir, columns=["zone_id", "hour_utc", "pickups"])
    zones = top_zones(panel, args.zones, before=test_start.tz_convert("UTC"))
    base = base_table.load(args.data_dir, zones=zones)
    logger.info("Backtest of %s on %d zones and %d folds", args.model, len(zones), len(folds))

    model_factory = MODELS[args.model]
    result = run_backtest(
        lambda: model_factory(config),
        base,
        folds,
        config.forecast.horizon_hours,
        config.forecast.quantiles,
        config.data.timezone,
    )
    params = {
        "model": args.model,
        "zones": len(zones),
        "folds": len(folds),
        "test_start": config.evaluation.test_start,
        "test_end": config.evaluation.test_end,
        "fold_months": config.evaluation.fold_months,
        "horizon_hours": config.forecast.horizon_hours,
        **getattr(model_factory(config), "params", dict)(),
    }
    paths = write_outputs(result, backtests_dir(args.data_dir) / args.model, params)
    overall = result.overall()
    logger.info("Overall: %s", {k: round(v, 4) for k, v in overall.items()})
    if not args.no_mlflow:
        from taxi_forecast.evaluation.tracking import log_backtest

        run_id = log_backtest(args.data_dir, result, params, paths)
        logger.info("Logged to MLflow, run %s", run_id)


if __name__ == "__main__":
    main()
