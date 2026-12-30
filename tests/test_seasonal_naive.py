import numpy as np
import pandas as pd
import pytest

from forecast_samples import weekly_base
from taxi_forecast.evaluation.folds import target_grid
from taxi_forecast.evaluation.leakage import future_sensitivity
from taxi_forecast.models.base import uncross
from taxi_forecast.models.seasonal_naive import SeasonalNaive

QUANTILES = (0.1, 0.5, 0.9)
ORIGIN = pd.Timestamp("2025-03-10 04:00", tz="UTC")  # midnight in New York (summer time)


def fitted(base):
    return SeasonalNaive(QUANTILES, residual_weeks=4).fit(base[base.hour_utc < ORIGIN])


def test_a_weekly_pattern_is_forecast_exactly():
    base = weekly_base()
    grid = target_grid(pd.DatetimeIndex([ORIGIN]), 24, [1, 2])

    forecast = fitted(base).predict(base, grid)

    actual = grid.merge(base, on=["zone_id", "hour_utc"])["pickups"].to_numpy()
    # The clock change of 9 March shifts the local pattern by one hour for a week, so only
    # hours far from it are exact: compare with the same hour one week later instead.
    week_later = base.set_index(["zone_id", "hour_utc"])["pickups"].reindex(
        pd.MultiIndex.from_arrays([grid.zone_id, grid.hour_utc - pd.Timedelta(168, unit="h")])
    )
    assert np.array_equal(forecast["p50"].to_numpy(), week_later.to_numpy())
    assert forecast[["p10", "p50", "p90"]].notna().all().all()
    assert len(actual) == len(forecast)


def test_quantiles_come_from_past_errors_and_do_not_cross():
    base = weekly_base(noise=3.0)
    grid = target_grid(pd.DatetimeIndex([ORIGIN]), 24, [1, 2])

    forecast = fitted(base).predict(base, grid)

    assert (forecast["p10"] <= forecast["p50"]).all()
    assert (forecast["p50"] <= forecast["p90"]).all()
    assert (forecast["p90"] - forecast["p10"]).mean() > 1  # noise widens the interval
    assert (forecast[["p10", "p50", "p90"]] >= 0).all().all()


def test_the_forecasts_ignore_every_pickup_after_the_origin():
    base = weekly_base(noise=3.0)

    assert future_sensitivity(fitted(base), base, ORIGIN, 24, QUANTILES) == 0.0


def test_unknown_zones_and_missing_history_are_errors():
    base = weekly_base()
    model = fitted(base)

    with pytest.raises(ValueError, match="not in the training data"):
        model.predict(base, target_grid(pd.DatetimeIndex([ORIGIN]), 24, [3]))
    early = pd.Timestamp("2025-01-02 05:00", tz="UTC")
    with pytest.raises(ValueError, match="one season before"):
        model.predict(base, target_grid(pd.DatetimeIndex([early]), 24, [1]))
    with pytest.raises(RuntimeError, match="fit"):
        SeasonalNaive().predict(base, target_grid(pd.DatetimeIndex([ORIGIN]), 24, [1]))


def test_uncross_keeps_the_median():
    values = np.array([[5.0, 4.0, 3.0], [1.0, 2.0, 3.0]])

    fixed = uncross(values, median_index=1)

    assert fixed.tolist() == [[4.0, 4.0, 4.0], [1.0, 2.0, 3.0]]
