import pandas as pd
import pytest

from taxi_forecast.evaluation.zones import coverage_curve, top_zones

BEFORE = pd.Timestamp("2025-09-01 04:00", tz="UTC")


def panel():
    rows = [
        # zone 1 is busy during the ranking window, zone 2 only after it (test period)
        (1, pd.Timestamp("2025-06-01", tz="UTC"), 100),
        (2, pd.Timestamp("2025-06-01", tz="UTC"), 10),
        (3, pd.Timestamp("2025-06-01", tz="UTC"), 40),
        (2, pd.Timestamp("2025-10-01", tz="UTC"), 1_000),
        (3, pd.Timestamp("2024-01-01", tz="UTC"), 1_000),  # before the 12-month window
    ]
    return pd.DataFrame(rows, columns=["zone_id", "hour_utc", "pickups"])


def test_zones_are_ranked_on_the_year_before_the_test_period():
    assert top_zones(panel(), 2, before=BEFORE) == [1, 3]


def test_coverage_curve_reaches_one():
    curve = coverage_curve(panel(), before=BEFORE)

    assert curve.loc[1] == pytest.approx(100 / 150)
    assert curve.iloc[-1] == pytest.approx(1.0)


def test_an_empty_window_is_an_error():
    with pytest.raises(ValueError, match="no pickup"):
        top_zones(panel(), 2, before=pd.Timestamp("2020-01-01", tz="UTC"))
