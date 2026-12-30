"""Small synthetic base tables for the evaluation and model tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

NEW_YORK = "America/New_York"


def weekly_base(
    zones=(1, 2), start="2025-01-01", end="2025-04-01", noise=0.0, seed=0
) -> pd.DataFrame:
    """Return a complete zone x UTC hour table whose pickups repeat every week.

    Zone ``z`` has ``10 * z`` pickups on average, with a daily and a weekly cycle in New
    York time, plus Gaussian noise of standard deviation ``noise`` (rounded, never below 0).
    """
    hours = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
    local = hours.tz_convert(NEW_YORK)
    rng = np.random.default_rng(seed)
    frames = []
    for zone in zones:
        level = 10 * zone
        pattern = (
            level
            * (1 + 0.5 * np.sin(2 * np.pi * local.hour / 24))
            * (1 + 0.2 * (local.dayofweek >= 5))
        )
        pickups = np.maximum(np.round(pattern + rng.normal(0, noise, len(hours))), 0)
        frames.append(
            pd.DataFrame(
                {
                    "zone_id": zone,
                    "hour_utc": hours,
                    "pickups": pickups.astype("int64"),
                    "local_hour": local.hour.astype("int8"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


WEATHER = ("temperature_2m", "precipitation")


def with_features(base: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Add the calendar and weather columns of a real base table (no holiday, random weather)."""
    local = base["hour_utc"].dt.tz_convert(NEW_YORK)
    rng = np.random.default_rng(seed)
    hours = base["hour_utc"].drop_duplicates().sort_values()
    weather = pd.DataFrame(
        {
            "hour_utc": hours,
            "temperature_2m": rng.normal(10, 5, len(hours)),
            "precipitation": rng.exponential(0.2, len(hours)),
        }
    )
    frame = base.assign(
        day_of_week=local.dt.dayofweek.astype("int8"),
        is_weekend=local.dt.dayofweek >= 5,
        is_holiday=False,
        is_day_before_holiday=False,
        is_day_after_holiday=False,
        is_ny_state_holiday=False,
        is_clock_change_day=False,
    )
    return frame.merge(weather, on="hour_utc", how="left")
