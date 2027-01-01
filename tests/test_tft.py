import pandas as pd
import pytest

from forecast_samples import weekly_base, with_features
from taxi_forecast.evaluation.folds import target_grid
from taxi_forecast.evaluation.leakage import future_sensitivity

pytest.importorskip("darts")  # the deep learning group is optional

from taxi_forecast.models.tft import TFT

QUANTILES = (0.1, 0.5, 0.9)
ORIGINS = pd.DatetimeIndex(
    [pd.Timestamp("2025-03-03 05:00", tz="UTC"), pd.Timestamp("2025-03-04 05:00", tz="UTC")]
)


@pytest.fixture(scope="module")
def setup():
    base = with_features(weekly_base(start="2025-01-01", end="2025-03-10", noise=1.0))
    model = TFT(
        QUANTILES,
        weather_features=("temperature_2m",),
        epochs=1,
        max_samples_per_ts=50,
        hidden_size=8,
        batch_size=32,
    ).fit(base[base.hour_utc < ORIGINS[0]])
    return base, model


def test_forecasts_cover_the_grid_with_ordered_quantiles(setup):
    base, model = setup
    grid = target_grid(ORIGINS, 24, [1, 2])

    forecast = model.predict(base, grid)

    assert len(forecast) == len(grid) == 96
    assert forecast[["p10", "p50", "p90"]].notna().all().all()
    assert (forecast["p10"] <= forecast["p50"]).all()
    assert (forecast["p50"] <= forecast["p90"]).all()


def test_the_forecasts_ignore_every_pickup_after_the_origin(setup):
    base, model = setup

    assert future_sensitivity(model, base, ORIGINS[0], 24, QUANTILES) == pytest.approx(0, abs=1e-6)
