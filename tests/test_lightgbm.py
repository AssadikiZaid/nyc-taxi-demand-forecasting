import numpy as np
import pandas as pd
import pytest

from forecast_samples import WEATHER, weekly_base, with_features
from taxi_forecast.evaluation.folds import target_grid
from taxi_forecast.evaluation.leakage import future_sensitivity
from taxi_forecast.features.lags import LAG_FEATURES, add_lag_features
from taxi_forecast.models.lightgbm_quantile import LightGBMQuantile

QUANTILES = (0.1, 0.5, 0.9)
ORIGIN = pd.Timestamp("2025-04-07 04:00", tz="UTC")  # midnight in New York


@pytest.fixture(scope="module")
def base():
    return with_features(weekly_base(start="2025-01-01", end="2025-04-15", noise=2.0))


@pytest.fixture(scope="module")
def model(base):
    small = {"num_leaves": 15, "min_data_in_leaf": 20}
    return LightGBMQuantile(
        QUANTILES, weather_features=WEATHER, validation_months=1, max_rounds=200, params=small
    ).fit(base[base.hour_utc < ORIGIN])


def test_lag_features_only_look_24_hours_back_or_more():
    hours = pd.date_range("2025-01-01", periods=700, freq="h", tz="UTC")
    frame = pd.DataFrame({"zone_id": 1, "hour_utc": hours, "pickups": np.arange(700)})

    features = add_lag_features(frame)

    row = features.iloc[699]  # pickups equal the row number, so each lag is easy to check
    assert row["lag_24"] == 675
    assert row["lag_336"] == 363
    assert row["mean_24_before_lag_24"] == pytest.approx(np.arange(652, 676).mean())
    assert row["mean_168_before_lag_24"] == pytest.approx(np.arange(508, 676).mean())
    assert row["same_hour_mean_4_weeks"] == pytest.approx((531 + 363 + 195 + 27) / 4)
    assert features[LAG_FEATURES].iloc[:24].isna().all().all()


def test_forecasts_are_complete_ordered_and_close_to_the_pattern(model, base):
    grid = target_grid(pd.DatetimeIndex([ORIGIN]), 24, [1, 2])

    forecast = model.predict(base, grid)

    assert len(forecast) == 48
    assert (forecast["p10"] <= forecast["p50"]).all()
    assert (forecast["p50"] <= forecast["p90"]).all()
    actual = grid.merge(base, on=["zone_id", "hour_utc"])["pickups"].to_numpy()
    assert np.mean(np.abs(forecast["p50"].to_numpy() - actual)) < 5
    assert set(model.best_rounds_) == set(QUANTILES)


def test_the_forecasts_ignore_every_pickup_after_the_origin(model, base):
    assert future_sensitivity(model, base, ORIGIN, 24, QUANTILES) == 0.0


def test_misuse_is_reported(model, base):
    with pytest.raises(ValueError, match="24-hour horizon"):
        model.predict(base, target_grid(pd.DatetimeIndex([ORIGIN]), 25, [1]))
    with pytest.raises(ValueError, match="not in the training data"):
        model.predict(base, target_grid(pd.DatetimeIndex([ORIGIN]), 24, [3]))
    with pytest.raises(RuntimeError, match="fit"):
        LightGBMQuantile().predict(base, target_grid(pd.DatetimeIndex([ORIGIN]), 24, [1]))


def test_conformal_calibration_widens_too_narrow_intervals(base):
    small = {"num_leaves": 15, "min_data_in_leaf": 20}
    train = base[base.hour_utc < ORIGIN]
    kwargs = dict(weather_features=WEATHER, validation_months=1, max_rounds=30, params=small)
    raw = LightGBMQuantile(QUANTILES, calibrate=False, **kwargs).fit(train)
    calibrated = LightGBMQuantile(QUANTILES, calibrate=True, **kwargs).fit(train)
    grid = target_grid(pd.DatetimeIndex([ORIGIN]), 24, [1, 2])

    narrow = raw.predict(base, grid)
    wide = calibrated.predict(base, grid)

    assert raw.conformal_ == 0.0
    assert np.allclose(narrow["p50"], wide["p50"])
    widened = calibrated.conformal_ > 0
    assert ((wide["p90"] - wide["p10"]) >= (narrow["p90"] - narrow["p10"]) - 1e-9).all() == widened


def test_a_saved_model_gives_the_same_forecasts(model, base, tmp_path):
    grid = target_grid(pd.DatetimeIndex([ORIGIN]), 24, [1, 2])
    model.save(tmp_path / "model")

    loaded = LightGBMQuantile.load(tmp_path / "model")

    assert loaded.conformal_ == model.conformal_
    pd.testing.assert_frame_equal(loaded.predict(base, grid), model.predict(base, grid))
