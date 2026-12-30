"""The interface shared by every forecasting model.

A model is fitted once per fold on the hours before the fold, then asked for the forecasts
of many origins. ``history`` is always a base table (one row per zone and UTC hour, with
``pickups`` and the weather and calendar columns); it may hold hours after an origin, and a
model must never use the pickups of an hour at or after the origin it forecasts from. The
leakage test (``taxi_forecast.evaluation.leakage``) checks this for every model.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

PREDICTION_KEYS = ["zone_id", "origin", "step", "hour_utc"]


class Forecaster(Protocol):
    """A model that forecasts quantiles of hourly pickups per zone."""

    name: str

    def fit(self, history: pd.DataFrame) -> Forecaster:
        """Fit the model on ``history`` and return it."""
        ...

    def predict(self, history: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
        """Return the forecasts of ``grid`` (from ``evaluation.folds.target_grid``).

        The result has the grid's columns (``zone_id``, ``origin``, ``step``, ``hour_utc``)
        plus one column per quantile (``p10``, ``p50``, ``p90``), with no missing value and
        quantiles that do not cross.
        """
        ...


def uncross(values: np.ndarray, median_index: int) -> np.ndarray:
    """Make quantile forecasts non-decreasing without moving the median.

    ``values`` has one column per quantile level, in increasing order. Lower quantiles are
    capped by the next one up, upper quantiles floored by the next one down, starting from
    the median, so a crossing never changes the point forecast.
    """
    fixed = np.array(values, dtype=float, copy=True)
    for j in range(median_index - 1, -1, -1):
        fixed[:, j] = np.minimum(fixed[:, j], fixed[:, j + 1])
    for j in range(median_index + 1, fixed.shape[1]):
        fixed[:, j] = np.maximum(fixed[:, j], fixed[:, j - 1])
    return fixed
