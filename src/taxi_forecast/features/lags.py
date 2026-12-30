"""Lag and rolling features of the hourly pickups, leakage-free for a 24-hour horizon.

Every feature of hour t only uses pickups at t - 24 h or earlier. A forecast issued at an
origin covers the hours origin to origin + 23 h, so for all of them t - 24 h is before the
origin: the features can be computed once on the whole panel, for every hour, without ever
seeing the hours being forecast. The panel is complete (one row per zone and hour, D-012),
so shifting a zone by k rows shifts it by k hours.
"""

from __future__ import annotations

import pandas as pd

MIN_LAG = 24
LAGS = (24, 48, 72, 168, 336)

LAG_FEATURES = [
    *(f"lag_{lag}" for lag in LAGS),
    "mean_24_before_lag_24",
    "mean_168_before_lag_24",
    "same_hour_mean_4_weeks",
]


def add_lag_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` sorted by zone and hour, with the columns of ``LAG_FEATURES``.

    ``frame`` must hold ``zone_id``, ``hour_utc`` and ``pickups`` on a complete hourly grid.
    The first two weeks of each zone get missing values.
    """
    ordered = frame.sort_values(["zone_id", "hour_utc"], ignore_index=True)
    pickups = ordered.groupby("zone_id")["pickups"]
    features = {f"lag_{lag}": pickups.shift(lag) for lag in LAGS}

    recent = pickups.shift(MIN_LAG)  # the last pickup count a forecast may use
    by_zone = recent.groupby(ordered["zone_id"])
    features["mean_24_before_lag_24"] = by_zone.transform(
        lambda s: s.rolling(24, min_periods=24).mean()
    )
    features["mean_168_before_lag_24"] = by_zone.transform(
        lambda s: s.rolling(168, min_periods=168).mean()
    )
    features["same_hour_mean_4_weeks"] = sum(pickups.shift(168 * k) for k in (1, 2, 3, 4)) / 4
    return ordered.assign(**features)
