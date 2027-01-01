"""Prophet, one model per zone.

Each zone gets its own Prophet model: a piecewise linear trend, a weekly seasonality, a
daily seasonality that differs between weekdays and weekends (weekend nights are busy,
weekday mornings have a rush hour), US holidays and the weather as extra regressors.
Times are New York wall-clock times, so the daily pattern follows the clock across
daylight saving changes. The model is fitted on log(1 + pickups): the daily cycle of a zone
grows with its level, which is multiplicative on the original scale, and quantiles carry
over exactly through the inverse transform. The P10-P90 interval comes from Prophet's own
uncertainty (``interval_width=0.8``).

Each model is fitted on the last ``history_days`` days before the fold: Prophet has no lag
features, so a long history mostly teaches it old levels, and a year is enough for the
daily and weekly cycles. For the same reason it cannot react to a level shift within a
fold, unlike the lag-based models. It never reads the pickups after the fold starts, so it
cannot leak them.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from taxi_forecast.evaluation.metrics import quantile_column
from taxi_forecast.models.base import PREDICTION_KEYS, uncross

logger = logging.getLogger(__name__)


def _quiet() -> None:
    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _frame(rows: pd.DataFrame, timezone: str, regressors: tuple[str, ...]) -> pd.DataFrame:
    """Return Prophet's input: naive local times in ``ds``, weekend flag, regressors."""
    local = rows["hour_utc"].dt.tz_convert(timezone)
    frame = pd.DataFrame({"ds": local.dt.tz_localize(None).to_numpy()})
    frame["weekend"] = (local.dt.dayofweek >= 5).to_numpy()
    frame["weekday"] = ~frame["weekend"]
    for name in regressors:
        frame[name] = rows[name].to_numpy(dtype=float)
    if "pickups" in rows:
        frame["y"] = np.log1p(rows["pickups"].to_numpy(dtype=float))
    return frame


def _fit_one(args: tuple) -> tuple[int, object]:
    """Fit the Prophet model of one zone (run in a worker process)."""
    zone, frame, regressors, interval_width, uncertainty_samples = args
    _quiet()
    from prophet import Prophet

    model = Prophet(
        growth="linear",
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=False,
        interval_width=interval_width,
        uncertainty_samples=uncertainty_samples,
    )
    model.add_seasonality("daily_weekday", period=1, fourier_order=10, condition_name="weekday")
    model.add_seasonality("daily_weekend", period=1, fourier_order=10, condition_name="weekend")
    model.add_country_holidays(country_name="US")
    for name in regressors:
        model.add_regressor(name)
    model.fit(frame)
    return zone, model


class ProphetZones:
    """One Prophet model per zone, fitted in parallel."""

    name = "prophet"

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        regressors: tuple[str, ...] = ("temperature_2m", "precipitation", "snowfall"),
        history_days: int = 365,
        uncertainty_samples: int = 300,
        workers: int | None = None,
        timezone: str = "America/New_York",
    ) -> None:
        """Set the quantiles (P10, P50, P90 only), regressors, history and parallelism."""
        if tuple(sorted(quantiles)) != (0.1, 0.5, 0.9):
            raise ValueError("Prophet gives an 80 % interval: quantiles must be 0.1, 0.5, 0.9")
        self.quantiles = (0.1, 0.5, 0.9)
        self.regressors = tuple(regressors)
        self.history_days = history_days
        self.uncertainty_samples = uncertainty_samples
        self.workers = workers or os.cpu_count() or 1
        self.timezone = timezone
        self.models_: dict[int, object] = {}

    def params(self) -> dict[str, object]:
        """Return the settings worth logging with a run."""
        return {
            "regressors": ",".join(self.regressors) or "none",
            "history_days": self.history_days,
            "uncertainty_samples": self.uncertainty_samples,
        }

    def fit(self, history: pd.DataFrame) -> ProphetZones:
        """Fit one model per zone on its last ``history_days`` days."""
        start = history["hour_utc"].max() - pd.Timedelta(self.history_days, unit="D")
        recent = history[history["hour_utc"] > start]
        jobs = [
            (
                int(zone),
                _frame(rows, self.timezone, self.regressors),
                self.regressors,
                0.8,
                self.uncertainty_samples,
            )
            for zone, rows in recent.groupby("zone_id")
        ]
        if self.workers == 1:
            fitted = [_fit_one(job) for job in jobs]
        else:
            with ProcessPoolExecutor(self.workers, initializer=_quiet) as pool:
                fitted = list(pool.map(_fit_one, jobs))
        self.models_ = dict(fitted)
        return self

    def predict(self, history: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
        """Return the quantile forecasts of every row of ``grid``."""
        if not self.models_:
            raise RuntimeError("call fit() before predict()")
        unknown = set(grid["zone_id"].unique()) - set(self.models_)
        if unknown:
            raise ValueError(f"zones {sorted(unknown)} were not in the training data")
        _quiet()
        weather = history[["hour_utc", *self.regressors]].drop_duplicates("hour_utc")
        rows = grid[PREDICTION_KEYS].merge(weather, on="hour_utc", how="left")
        if rows[list(self.regressors)].isna().any().any():
            raise ValueError("the weather is missing for some forecast hours")

        parts = []
        for zone, zone_rows in rows.groupby("zone_id", sort=False):
            hours = zone_rows.drop_duplicates("hour_utc")
            # The interval is simulated: a fixed seed makes forecasts reproducible.
            np.random.seed(int(zone))
            forecast = self.models_[int(zone)].predict(
                _frame(hours, self.timezone, self.regressors)
            )
            values = np.expm1(forecast[["yhat_lower", "yhat", "yhat_upper"]].to_numpy())
            by_hour = pd.DataFrame(values, columns=["p10", "p50", "p90"])
            by_hour["hour_utc"] = hours["hour_utc"].to_numpy()
            parts.append(zone_rows[PREDICTION_KEYS].merge(by_hour, on="hour_utc", how="left"))
        result = pd.concat(parts)
        result = grid[PREDICTION_KEYS].merge(result, on=PREDICTION_KEYS, how="left")
        columns = [quantile_column(level) for level in self.quantiles]
        values = uncross(np.clip(result[columns].to_numpy(), 0, None), 1)
        result[columns] = values
        return result.reset_index(drop=True)
