"""Check that a model never uses the pickups it is asked to forecast.

The check forecasts the 24 hours after an origin twice: once with the true history, once
after replacing every pickup count at or after the origin with random numbers. A model that
only uses hours before the origin returns exactly the same forecasts. Weather and calendar
columns are left untouched: calendar facts are known in advance, and the observed weather
stands for a perfect weather forecast, an assumption stated in the README.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from taxi_forecast.evaluation.folds import target_grid
from taxi_forecast.evaluation.metrics import quantile_column
from taxi_forecast.models.base import Forecaster


def future_sensitivity(
    model: Forecaster,
    history: pd.DataFrame,
    origin: pd.Timestamp,
    horizon: int,
    quantiles: tuple[float, ...],
    seed: int = 0,
) -> float:
    """Return the largest change in the forecasts when the future pickups are replaced.

    ``model`` must already be fitted on hours before ``origin``. Zero means no leakage.
    """
    zones = sorted(history["zone_id"].unique())
    grid = target_grid(pd.DatetimeIndex([origin]), horizon, zones)
    future = history["hour_utc"] >= origin
    if not future.any():
        raise ValueError("history has no hour at or after the origin to corrupt")

    noisy = history.copy()
    rng = np.random.default_rng(seed)
    noisy.loc[future, "pickups"] = rng.integers(0, 10_000, int(future.sum()))

    columns = [quantile_column(level) for level in quantiles]
    clean = model.predict(history, grid)[columns].to_numpy()
    corrupted = model.predict(noisy, grid)[columns].to_numpy()
    return float(np.max(np.abs(clean - corrupted)))
