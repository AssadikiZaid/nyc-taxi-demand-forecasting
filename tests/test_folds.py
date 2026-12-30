from datetime import date

import pandas as pd

from taxi_forecast.config import EvaluationConfig, load_config
from taxi_forecast.evaluation.folds import daily_origins, make_folds, target_grid

CONFIG = load_config()
NEW_YORK = CONFIG.data.timezone


def test_the_test_year_is_split_into_four_folds_of_three_months():
    folds = make_folds(CONFIG.evaluation, CONFIG.forecast, NEW_YORK)

    assert [fold.number for fold in folds] == [1, 2, 3, 4]
    assert sum(len(fold.origins) for fold in folds) == 365
    assert folds[0].label == "fold 1 (2025-09-01 to 2025-11-30)"
    assert folds[-1].label == "fold 4 (2026-06-01 to 2026-08-31)"


def test_origins_are_midnight_in_new_york_across_clock_changes():
    origins = daily_origins(date(2025, 11, 1), date(2025, 11, 3), 0, NEW_YORK)

    assert list(origins.tz_convert(NEW_YORK).hour) == [0, 0, 0]
    # 04:00 UTC in summer time, 05:00 UTC once the clocks fall back on 2 November.
    assert list(origins.hour) == [4, 4, 5]


def test_a_shorter_last_fold_keeps_the_remaining_months():
    evaluation = EvaluationConfig("2025-09", "2025-12", fold_months=3, validation_months=0)

    folds = make_folds(evaluation, CONFIG.forecast, NEW_YORK)

    assert [len(fold.origins) for fold in folds] == [30 + 31 + 30, 31]


def test_target_grid_covers_the_hours_from_the_origin():
    origin = pd.Timestamp("2025-09-01 04:00", tz="UTC")

    grid = target_grid(pd.DatetimeIndex([origin]), 24, [7, 9])

    assert len(grid) == 2 * 24
    first = grid[grid.zone_id == 7]
    assert first["hour_utc"].iloc[0] == origin
    assert first["hour_utc"].iloc[-1] == origin + pd.Timedelta(23, unit="h")
    assert first["step"].tolist() == list(range(1, 25))
