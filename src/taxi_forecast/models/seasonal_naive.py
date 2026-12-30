"""Seasonal naive baseline: the same hour one week earlier.

The median forecast of hour t is the number of pickups at t - 168 h in the same zone. The
other quantiles add to it the empirical quantiles of the errors this rule made over the
last weeks of the training data, per zone and New York hour of the day, since errors are
larger in busy hours. The median is left as the plain naive value, so the baseline every
model is compared with stays the textbook one.

With a horizon of 24 hours, t - 168 h is always before the origin, so the rule never looks
at the hours it forecasts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from taxi_forecast.evaluation.metrics import quantile_column
from taxi_forecast.models.base import PREDICTION_KEYS, uncross


class SeasonalNaive:
    """Forecast each hour with the same hour of the previous week."""

    name = "seasonal_naive"

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        season_hours: int = 168,
        residual_weeks: int = 26,
        timezone: str = "America/New_York",
    ) -> None:
        """Set the quantiles, the season and the window used to measure past errors."""
        if 0.5 not in quantiles:
            raise ValueError("quantiles must include the median (0.5)")
        self.quantiles = tuple(sorted(quantiles))
        self.season_hours = season_hours
        self.residual_weeks = residual_weeks
        self.timezone = timezone
        self.offsets_: pd.DataFrame | None = None

    def params(self) -> dict[str, object]:
        """Return the settings worth logging with a run."""
        return {"season_hours": self.season_hours, "residual_weeks": self.residual_weeks}

    def fit(self, history: pd.DataFrame) -> SeasonalNaive:
        """Measure the quantiles of the naive errors per zone and local hour of the day."""
        frame = history[["zone_id", "hour_utc", "pickups"]].sort_values(["zone_id", "hour_utc"])
        naive = frame.groupby("zone_id")["pickups"].shift(self.season_hours)
        recent = frame["hour_utc"] > frame["hour_utc"].max() - pd.Timedelta(
            7 * self.residual_weeks, unit="D"
        )
        errors = frame.assign(
            error=frame["pickups"] - naive,
            local_hour=frame["hour_utc"].dt.tz_convert(self.timezone).dt.hour,
        )[recent].dropna(subset=["error"])
        if errors.empty:
            raise ValueError("history is too short to measure the naive errors")

        offsets = (
            errors.groupby(["zone_id", "local_hour"])["error"]
            .quantile(list(self.quantiles))
            .unstack()
        )
        offsets.columns = [quantile_column(level) for level in offsets.columns]
        offsets[quantile_column(0.5)] = 0.0  # the median is the naive value itself
        self.offsets_ = offsets
        return self

    def predict(self, history: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
        """Return the quantile forecasts of every row of ``grid``."""
        if self.offsets_ is None:
            raise RuntimeError("call fit() before predict()")
        if grid["step"].max() > self.season_hours:
            raise ValueError("the horizon must not exceed the season")

        local_hour = grid["hour_utc"].dt.tz_convert(self.timezone).dt.hour
        columns = [quantile_column(level) for level in self.quantiles]
        offsets = self.offsets_[columns].reindex(
            pd.MultiIndex.from_arrays([grid["zone_id"], local_hour])
        )
        if offsets.isna().any().any():
            raise ValueError("some zones of the grid were not in the training data")

        pickups = history.set_index(["zone_id", "hour_utc"])["pickups"]
        source = pd.MultiIndex.from_arrays(
            [grid["zone_id"], grid["hour_utc"] - pd.Timedelta(self.season_hours, unit="h")]
        )
        naive = pickups.reindex(source).to_numpy(dtype=float)
        if np.isnan(naive).any():
            raise ValueError("history lacks the hour one season before some forecast hours")

        values = np.clip(naive[:, None] + offsets.to_numpy(), 0, None)
        values = uncross(values, self.quantiles.index(0.5))
        result = grid[PREDICTION_KEYS].reset_index(drop=True)
        result[columns] = values
        return result
