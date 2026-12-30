import numpy as np
import pandas as pd
import pytest

from taxi_forecast.evaluation.metrics import (
    pinball_loss,
    quantile_column,
    score,
    score_by,
    seasonal_naive_scale,
)

QUANTILES = (0.1, 0.5, 0.9)


def test_quantile_column_names():
    assert [quantile_column(q) for q in QUANTILES] == ["p10", "p50", "p90"]


def test_pinball_loss_by_hand():
    # Errors y - q are 2 and -1: at level 0.9, the losses are 0.9 * 2 and 0.1 * 1.
    assert pinball_loss(np.array([5, 3]), np.array([3, 4]), 0.9) == pytest.approx(0.95)
    # At the median, the pinball loss is half the absolute error.
    assert pinball_loss(np.array([5, 3]), np.array([3, 4]), 0.5) == pytest.approx(0.75)


def test_score_by_hand():
    frame = pd.DataFrame(
        {
            "pickups": [10, 0, 5, 5],
            "p10": [8, 0, 1, 6],
            "p50": [9, 1, 5, 7],
            "p90": [12, 2, 6, 8],
        }
    )

    metrics = score(frame, QUANTILES, scale=2.0)

    # Absolute errors of the median: 1, 1, 0, 2.
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(6 / 4))
    assert metrics["wape"] == pytest.approx(4 / 20)
    assert metrics["mase"] == pytest.approx(0.5)
    # Three of the four actual values lie in [p10, p90]; the last one is below p10.
    assert metrics["coverage_p10_p90"] == pytest.approx(0.75)
    assert metrics["width_p10_p90"] == pytest.approx((4 + 2 + 5 + 2) / 4)
    assert metrics["pinball_p50"] == pytest.approx(metrics["mae"] / 2)


def test_score_by_group():
    frame = pd.DataFrame(
        {"zone_id": [1, 1, 2], "pickups": [1, 3, 10], "p10": 0, "p50": [2, 2, 10], "p90": 20}
    )

    table = score_by(frame, "zone_id", QUANTILES, scale=1.0)

    assert table.loc[1, "mae"] == pytest.approx(1.0)
    assert table.loc[2, "mae"] == pytest.approx(0.0)


def test_seasonal_naive_scale_compares_each_zone_with_its_own_past():
    hours = pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC")
    history = pd.DataFrame(
        {
            "zone_id": [1] * 4 + [2] * 4,
            "hour_utc": list(hours) * 2,
            "pickups": [1, 2, 3, 4, 10, 10, 10, 10],
        }
    )

    # Season of 2 hours: zone 1 errors are 2 and 2, zone 2 errors are 0 and 0.
    assert seasonal_naive_scale(history, season=2) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="shorter"):
        seasonal_naive_scale(history, season=4)
