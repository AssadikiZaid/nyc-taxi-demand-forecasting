import pandas as pd
import pytest

from forecast_samples import NEW_YORK, weekly_base
from taxi_forecast.config import load_config
from taxi_forecast.models.seasonal_naive import SeasonalNaive
from taxi_forecast.monitoring.challenger import score_month
from taxi_forecast.monitoring.drift import drift_report, month_bounds, split_periods


def test_month_bounds_follow_new_york_months():
    start, end = month_bounds("2025-11", NEW_YORK)

    assert start == pd.Timestamp("2025-11-01 04:00", tz="UTC")  # midnight, summer time
    assert end == pd.Timestamp("2025-12-01 05:00", tz="UTC")  # midnight, winter time


def test_a_level_shift_is_reported_as_drift():
    base = weekly_base(start="2025-01-01", end="2025-05-01", noise=1.0)
    shifted = base.hour_utc >= pd.Timestamp("2025-04-01 04:00", tz="UTC")
    base.loc[shifted, "pickups"] *= 3
    reference, current = split_periods(base, "2025-04", NEW_YORK, reference_months=2)

    _, summary = drift_report(reference, current, "2025-04")

    assert summary["columns"]["pickups"]["drifted"]
    assert summary["current_rows"] == len(current)
    assert 0 < summary["drifted_share"] <= 1


def test_a_stable_month_is_not_reported_as_drift():
    base = weekly_base(start="2025-01-01", end="2025-05-01", noise=1.0)
    reference, current = split_periods(base, "2025-04", NEW_YORK, reference_months=2)

    _, summary = drift_report(reference, current, "2025-04")

    assert not summary["dataset_drift"]


def test_a_model_is_scored_on_every_day_of_the_new_month():
    config = load_config()
    base = weekly_base(start="2025-01-01", end="2025-05-02", noise=2.0)
    start, _ = month_bounds("2025-04", NEW_YORK)
    model = SeasonalNaive(config.forecast.quantiles, residual_weeks=4).fit(
        base[base.hour_utc < start]
    )

    metrics = score_month(model, base, "2025-04", config)

    assert 0 < metrics["wape"] < 0.2
    assert metrics["coverage_p10_p90"] == pytest.approx(0.8, abs=0.15)
