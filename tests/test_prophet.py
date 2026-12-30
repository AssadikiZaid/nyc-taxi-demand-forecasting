import pandas as pd
import pytest

from forecast_samples import weekly_base, with_features
from taxi_forecast.evaluation.folds import target_grid
from taxi_forecast.evaluation.leakage import future_sensitivity
from taxi_forecast.models.prophet_zones import ProphetZones

QUANTILES = (0.1, 0.5, 0.9)
ORIGIN = pd.Timestamp("2025-03-03 05:00", tz="UTC")  # midnight in New York (winter time)


@pytest.fixture(scope="module")
def setup():
    base = with_features(weekly_base(zones=(1, 2), start="2025-01-01", end="2025-03-10", noise=2))
    model = ProphetZones(
        QUANTILES,
        regressors=("temperature_2m",),
        history_days=42,
        workers=1,
        uncertainty_samples=50,
    ).fit(base[base.hour_utc < ORIGIN])
    return base, model


def test_forecasts_follow_the_daily_pattern(setup):
    base, model = setup
    grid = target_grid(pd.DatetimeIndex([ORIGIN]), 24, [1, 2])

    forecast = model.predict(base, grid)

    assert len(forecast) == 48
    assert forecast[["p10", "p50", "p90"]].notna().all().all()
    assert (forecast["p10"] <= forecast["p50"]).all()
    assert (forecast["p50"] <= forecast["p90"]).all()
    actual = grid.merge(base, on=["zone_id", "hour_utc"])["pickups"].to_numpy()
    assert abs(forecast["p50"].to_numpy() - actual).mean() < 4


def test_the_forecasts_ignore_every_pickup_after_the_origin(setup):
    base, model = setup

    assert future_sensitivity(model, base, ORIGIN, 24, QUANTILES) == pytest.approx(0, abs=1e-9)


def test_only_an_80_percent_interval_is_supported():
    with pytest.raises(ValueError, match="80 %"):
        ProphetZones(quantiles=(0.05, 0.5, 0.95))
