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
