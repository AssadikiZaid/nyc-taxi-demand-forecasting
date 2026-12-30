"""Point and probabilistic forecast metrics.

Point metrics score the median forecast (P50):

- MAE and RMSE, in pickups per hour;
- WAPE, the total absolute error divided by the total demand. Unlike MAPE it stays defined
  when a zone has no pickup in an hour, and it weights busy hours more;
- MASE, the MAE divided by the MAE that the seasonal naive forecast (same hour last week)
  made on the training data. Below 1, the model beats that naive rule on average.

Probabilistic metrics score the quantiles:

- the pinball loss of each quantile, the loss minimized by quantile regression;
- the coverage of the P10-P90 interval, the share of actual values inside it (80 % for a
  well calibrated interval), and its mean width.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def quantile_column(level: float) -> str:
    """Return the column name of a quantile level, e.g. ``p10`` for 0.1."""
    return f"p{round(level * 100)}"


def pinball_loss(actual: np.ndarray, forecast: np.ndarray, level: float) -> float:
    """Return the mean pinball (quantile) loss of ``forecast`` at quantile ``level``."""
    error = np.asarray(actual, dtype=float) - np.asarray(forecast, dtype=float)
    return float(np.mean(np.maximum(level * error, (level - 1) * error)))


def seasonal_naive_scale(history: pd.DataFrame, season: int = 168) -> float:
    """Return the mean absolute error of the naive rule y(t) = y(t - season) on ``history``.

    ``history`` holds ``zone_id``, ``hour_utc`` and ``pickups`` on a complete hourly grid,
    so shifting each zone by ``season`` rows shifts it by ``season`` hours.
    """
    ordered = history.sort_values(["zone_id", "hour_utc"])
    previous = ordered.groupby("zone_id")["pickups"].shift(season)
    errors = (ordered["pickups"] - previous).abs().dropna()
    if errors.empty:
        raise ValueError(f"history is shorter than one season ({season} hours)")
    return float(errors.mean())


def score(frame: pd.DataFrame, quantiles: tuple[float, ...], scale: float) -> dict[str, float]:
    """Return every metric for a frame of forecasts and actual values.

    Args:
        frame: One row per forecast hour, with the actual value in ``pickups`` and one
            column per quantile (``p10``, ``p50``, ``p90``...).
        quantiles: The quantile levels; the median must be one of them.
        scale: The seasonal naive MAE used to compute the MASE.
    """
    actual = frame["pickups"].to_numpy(dtype=float)
    median = frame[quantile_column(0.5)].to_numpy(dtype=float)
    error = actual - median
    total = actual.sum()
    metrics = {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": float(np.abs(error).sum() / total) if total > 0 else float("nan"),
        "mase": float(np.mean(np.abs(error)) / scale) if scale > 0 else float("nan"),
    }
    for level in quantiles:
        column = quantile_column(level)
        metrics[f"pinball_{column}"] = pinball_loss(actual, frame[column], level)
    low, high = quantile_column(min(quantiles)), quantile_column(max(quantiles))
    inside = (actual >= frame[low].to_numpy()) & (actual <= frame[high].to_numpy())
    metrics[f"coverage_{low}_{high}"] = float(inside.mean())
    metrics[f"width_{low}_{high}"] = float((frame[high] - frame[low]).mean())
    return metrics


def score_by(
    frame: pd.DataFrame, by: str | list[str], quantiles: tuple[float, ...], scale: float
) -> pd.DataFrame:
    """Return the metrics of each group of ``frame`` (by fold, zone, hour of the day...)."""
    rows = {key: score(group, quantiles, scale) for key, group in frame.groupby(by, observed=True)}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.names = [by] if isinstance(by, str) else by
    return table
