"""Forecast origins and folds of the rolling-origin backtest.

A forecast is issued every day of the test period at ``origin_hour_local`` (midnight) New
York time and covers the next ``horizon`` UTC hours. Only hours strictly before the origin
may be used to build it. The test period is split into folds of a few months: a model is
fitted once at the start of each fold, on every hour before it, then used for every origin
of the fold.

Every timestamp here is a time-zone-aware UTC ``pandas.Timestamp``, like the panel's
``hour_utc`` column.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from taxi_forecast.config import EvaluationConfig, ForecastConfig, month_range
from taxi_forecast.features.calendar import next_month


@dataclass(frozen=True)
class Fold:
    """A block of consecutive forecast origins sharing one fitted model."""

    number: int
    origins: pd.DatetimeIndex
    timezone: str

    @property
    def start(self) -> pd.Timestamp:
        """First origin; the model of the fold is trained on hours strictly before it."""
        return self.origins[0]

    @property
    def label(self) -> str:
        """Readable name, e.g. ``fold 1 (2025-09-01 to 2025-11-30)``."""
        return f"fold {self.number} ({self._local_day(0)} to {self._local_day(-1)})"

    def _local_day(self, position: int) -> str:
        return str(self.origins.tz_convert(self.timezone)[position].date())


def daily_origins(
    first_day: date, last_day: date, hour_local: int, timezone: str
) -> pd.DatetimeIndex:
    """Return one origin per local day from ``first_day`` to ``last_day``, in UTC."""
    days = pd.date_range(first_day, last_day, freq="D")
    local = (days + pd.Timedelta(hour_local, unit="h")).tz_localize(
        timezone, ambiguous=True, nonexistent="shift_forward"
    )
    return local.tz_convert("UTC")


def make_folds(evaluation: EvaluationConfig, forecast: ForecastConfig, timezone: str) -> list[Fold]:
    """Split the test period into folds of ``fold_months`` calendar months each."""
    months = month_range(evaluation.test_start, evaluation.test_end)
    folds = []
    for number, first in enumerate(range(0, len(months), evaluation.fold_months), start=1):
        block = months[first : first + evaluation.fold_months]
        first_day = date(block[0][0], block[0][1], 1)
        after = next_month(f"{block[-1][0]}-{block[-1][1]:02d}")
        last_day = date.fromisoformat(f"{after}-01") - timedelta(days=1)
        origins = daily_origins(first_day, last_day, forecast.origin_hour_local, timezone)
        folds.append(Fold(number=number, origins=origins, timezone=timezone))
    return folds


def target_grid(
    origins: pd.DatetimeIndex, horizon: int, zones: list[int] | tuple[int, ...]
) -> pd.DataFrame:
    """Return every (zone, origin, step) to forecast, with the target hour of each step.

    Step 1 is the hour that starts at the origin, step ``horizon`` the last one.
    """
    steps = pd.RangeIndex(1, horizon + 1, name="step")
    grid = pd.MultiIndex.from_product(
        [pd.Index(zones, name="zone_id"), origins.rename("origin"), steps]
    ).to_frame(index=False)
    grid["hour_utc"] = grid["origin"] + pd.to_timedelta(grid["step"] - 1, unit="h")
    return grid
