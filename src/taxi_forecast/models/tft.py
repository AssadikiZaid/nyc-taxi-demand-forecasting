"""Temporal Fusion Transformer (Darts), one global model for every zone.

The TFT reads the last week of each zone (168 hours) and forecasts the next 24 hours, with
attention over time and gated variable selection. Inputs known in advance for the forecast
hours (future covariates): the New York hour of the day and day of the week as sine and
cosine, weekend and holiday flags, and the weather (observed, see D-017). Each zone's
pickups are divided by its mean over the training data, so busy and quiet zones share one
scale. The model is trained with the quantile loss and outputs P10, P50 and P90 directly.

Training samples random windows (``max_samples_per_ts`` per zone and epoch) to keep the cost
affordable on a CPU. Forecasts from an origin only read the hours before it.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from taxi_forecast.evaluation.metrics import quantile_column
from taxi_forecast.models.base import PREDICTION_KEYS, uncross

logger = logging.getLogger(__name__)

INPUT_HOURS = 168
OUTPUT_HOURS = 24


def _naive_utc(hours: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(hours).tz_convert("UTC").tz_localize(None)


class TFT:
    """A Temporal Fusion Transformer shared by every zone."""

    name = "tft"

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        weather_features: tuple[str, ...] = ("temperature_2m", "precipitation", "snowfall"),
        history_days: int = 730,
        epochs: int = 20,
        max_samples_per_ts: int = 1000,
        hidden_size: int = 32,
        batch_size: int = 256,
        learning_rate: float = 3e-3,
        timezone: str = "America/New_York",
        seed: int = 42,
    ) -> None:
        """Set the quantiles, covariates, training budget and network size."""
        if 0.5 not in quantiles:
            raise ValueError("quantiles must include the median (0.5)")
        self.quantiles = tuple(sorted(quantiles))
        self.weather_features = tuple(weather_features)
        self.history_days = history_days
        self.epochs = epochs
        self.max_samples_per_ts = max_samples_per_ts
        self.hidden_size = hidden_size
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.timezone = timezone
        self.seed = seed
        self.model_ = None
        self.scales_: dict[int, float] = {}
        self.weather_stats_: tuple[pd.Series, pd.Series] | None = None

    def params(self) -> dict[str, object]:
        """Return the settings worth logging with a run."""
        return {
            "weather": ",".join(self.weather_features) or "none",
            "history_days": self.history_days,
            "epochs": self.epochs,
            "max_samples_per_ts": self.max_samples_per_ts,
            "hidden_size": self.hidden_size,
            "input_hours": INPUT_HOURS,
        }

    def _covariates(self, history: pd.DataFrame):
        """Return the future covariates (one TimeSeries for every hour of ``history``)."""
        from darts import TimeSeries

        hours = history[["hour_utc", *self.weather_features, "is_holiday"]].drop_duplicates(
            "hour_utc"
        )
        hours = hours.sort_values("hour_utc")
        local = hours["hour_utc"].dt.tz_convert(self.timezone)
        mean, std = self.weather_stats_
        frame = pd.DataFrame(
            {
                "hour_sin": np.sin(2 * np.pi * local.dt.hour / 24),
                "hour_cos": np.cos(2 * np.pi * local.dt.hour / 24),
                "dow_sin": np.sin(2 * np.pi * local.dt.dayofweek / 7),
                "dow_cos": np.cos(2 * np.pi * local.dt.dayofweek / 7),
                "weekend": (local.dt.dayofweek >= 5).astype(float),
                "holiday": hours["is_holiday"].astype(float),
                **{name: (hours[name] - mean[name]) / std[name] for name in self.weather_features},
            }
        )
        frame.index = _naive_utc(hours["hour_utc"])
        return TimeSeries.from_dataframe(frame.astype("float32"), freq="h")

    def _series(self, rows: pd.DataFrame, zone: int):
        """Return the scaled pickups of one zone as a TimeSeries."""
        from darts import TimeSeries

        values = (rows["pickups"].to_numpy(dtype="float32") / self.scales_[zone]).reshape(-1, 1)
        return TimeSeries.from_times_and_values(
            _naive_utc(rows["hour_utc"]), values, freq="h", columns=["pickups"]
        )

    def fit(self, history: pd.DataFrame) -> TFT:
        """Train the network on the last ``history_days`` days of every zone."""
        from darts.models import TFTModel
        from darts.utils.likelihood_models import QuantileRegression

        start = history["hour_utc"].max() - pd.Timedelta(self.history_days, unit="D")
        recent = history[history["hour_utc"] > start].sort_values(["zone_id", "hour_utc"])
        self.scales_ = {
            int(zone): max(float(rows["pickups"].mean()), 1.0)
            for zone, rows in recent.groupby("zone_id")
        }
        weather = recent[list(self.weather_features)]
        self.weather_stats_ = (weather.mean(), weather.std().replace(0, 1.0))

        covariates = self._covariates(history)
        series = [self._series(rows, int(zone)) for zone, rows in recent.groupby("zone_id")]
        self.model_ = TFTModel(
            input_chunk_length=INPUT_HOURS,
            output_chunk_length=OUTPUT_HOURS,
            hidden_size=self.hidden_size,
            lstm_layers=1,
            num_attention_heads=4,
            dropout=0.1,
            batch_size=self.batch_size,
            n_epochs=self.epochs,
            likelihood=QuantileRegression(quantiles=list(self.quantiles)),
            optimizer_kwargs={"lr": self.learning_rate},
            random_state=self.seed,
            pl_trainer_kwargs={
                "accelerator": "cpu",
                "enable_progress_bar": False,
                "enable_model_summary": False,
                "logger": False,
            },
        )
        self.model_.fit(
            series,
            future_covariates=[covariates] * len(series),
            max_samples_per_ts=self.max_samples_per_ts,
            verbose=False,
        )
        return self

    def predict(self, history: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
        """Return the quantile forecasts of every row of ``grid``, origin by origin."""
        if self.model_ is None:
            raise RuntimeError("call fit() before predict()")
        if grid["step"].max() > OUTPUT_HOURS:
            raise ValueError(f"the TFT forecasts at most {OUTPUT_HOURS} hours")
        unknown = set(grid["zone_id"].unique()) - set(self.scales_)
        if unknown:
            raise ValueError(f"zones {sorted(unknown)} were not in the training data")

        covariates = self._covariates(history)
        zones = sorted(int(zone) for zone in grid["zone_id"].unique())
        by_zone = {
            zone: rows.sort_values("hour_utc")
            for zone, rows in history[history["zone_id"].isin(zones)].groupby("zone_id")
        }
        columns = [quantile_column(level) for level in self.quantiles]
        parts = []
        for origin in sorted(grid["origin"].unique()):
            window_start = origin - pd.Timedelta(INPUT_HOURS, unit="h")
            inputs = []
            for zone in zones:
                rows = by_zone[zone]
                rows = rows[(rows["hour_utc"] >= window_start) & (rows["hour_utc"] < origin)]
                if len(rows) < INPUT_HOURS:
                    raise ValueError("history is shorter than one week before an origin")
                inputs.append(self._series(rows, zone))
            forecasts = self.model_.predict(
                n=OUTPUT_HOURS,
                series=inputs,
                future_covariates=[covariates] * len(inputs),
                predict_likelihood_parameters=True,
                verbose=False,
                show_warnings=False,
            )
            for zone, forecast in zip(zones, forecasts, strict=True):
                values = forecast.values(copy=False) * self.scales_[zone]
                part = pd.DataFrame(values, columns=columns)
                part["zone_id"] = zone
                part["origin"] = origin
                part["step"] = np.arange(1, OUTPUT_HOURS + 1)
                parts.append(part)

        predictions = pd.concat(parts, ignore_index=True)
        result = grid[PREDICTION_KEYS].merge(
            predictions, on=["zone_id", "origin", "step"], how="left"
        )
        values = uncross(np.clip(result[columns].to_numpy(), 0, None), self.quantiles.index(0.5))
        result[columns] = values
        return result
