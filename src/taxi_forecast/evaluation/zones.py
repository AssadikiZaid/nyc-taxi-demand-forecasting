"""Choice of the zones that are forecast.

Demand is concentrated in a few zones, and the per-zone models (Prophet) and the TFT are
costly, so every model is scored on the same top-N zones. They are ranked by pickups over
the twelve months before the test period, so the choice uses no test data.
"""

from __future__ import annotations

import pandas as pd


def top_zones(panel: pd.DataFrame, n: int, before: pd.Timestamp, months: int = 12) -> list[int]:
    """Return the ``n`` zones with the most pickups in the ``months`` months before ``before``.

    The zones are returned in decreasing order of pickups.
    """
    start = before - pd.DateOffset(months=months)
    window = panel[(panel["hour_utc"] >= start) & (panel["hour_utc"] < before)]
    if window.empty:
        raise ValueError(f"no pickup between {start} and {before}")
    totals = window.groupby("zone_id")["pickups"].sum().sort_values(ascending=False)
    return [int(zone) for zone in totals.index[:n]]


def coverage_curve(panel: pd.DataFrame, before: pd.Timestamp, months: int = 12) -> pd.Series:
    """Return the cumulative share of pickups covered by the top 1, 2, ... zones."""
    start = before - pd.DateOffset(months=months)
    window = panel[(panel["hour_utc"] >= start) & (panel["hour_utc"] < before)]
    totals = window.groupby("zone_id")["pickups"].sum().sort_values(ascending=False)
    curve = totals.cumsum() / totals.sum()
    curve.index = pd.RangeIndex(1, len(curve) + 1, name="zones")
    return curve
