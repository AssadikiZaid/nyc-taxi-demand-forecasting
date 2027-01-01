import json

import mlflow
import pandas as pd
import pytest

from forecast_samples import NEW_YORK, weekly_base
from taxi_forecast.config import EvaluationConfig, load_config
from taxi_forecast.evaluation.backtest import check_predictions, run_backtest, write_outputs
from taxi_forecast.evaluation.folds import make_folds, target_grid
from taxi_forecast.evaluation.tracking import load_saved, log_backtest, tracking_uri
from taxi_forecast.models.seasonal_naive import SeasonalNaive

QUANTILES = (0.1, 0.5, 0.9)
FORECAST = load_config().forecast


@pytest.fixture(scope="module")
def result():
    base = weekly_base(start="2025-01-01", end="2025-05-02", noise=2.0)
    evaluation = EvaluationConfig("2025-03", "2025-04", fold_months=1, validation_months=0)
    folds = make_folds(evaluation, FORECAST, NEW_YORK)
    return run_backtest(
        lambda: SeasonalNaive(QUANTILES, residual_weeks=4), base, folds, 24, QUANTILES, NEW_YORK
    )


def test_every_origin_of_every_fold_is_forecast(result):
    predictions = result.predictions

    assert sorted(predictions["fold"].unique()) == [1, 2]
    assert len(predictions) == 2 * (31 + 30) * 24  # two zones, March and April
    assert predictions["pickups"].notna().all()
    assert set(result.scales) == {1, 2}


def test_metric_tables(result):
    by_fold = result.by_fold()
    by_hour = result.by_hour()

    assert list(by_fold.index) == [1, 2]
    assert list(by_hour.index) == list(range(24))
    assert set(result.by_zone().index) == {1, 2}
    overall = result.overall()
    assert 0 < overall["mae"] < 5  # noise of standard deviation 2 on both weeks
    assert 0 <= overall["coverage_p10_p90"] <= 1


def test_outputs_and_mlflow_run(result, tmp_path):
    paths = write_outputs(result, tmp_path / "backtests" / "seasonal_naive", {"zones": 2})

    summary = json.loads(paths["summary"].read_text())
    assert summary["model"] == "seasonal_naive"
    assert set(summary["fold_mean"]) == set(summary["overall"])
    assert len(pd.read_parquet(paths["predictions"])) == len(result.predictions)

    run_id = log_backtest(tmp_path, result, {"zones": 2}, paths)

    mlflow.set_tracking_uri(tracking_uri(tmp_path))
    run = mlflow.get_run(run_id)
    assert run.data.params["zones"] == "2"
    assert run.data.metrics["mae"] == pytest.approx(result.overall()["mae"])
    children = mlflow.search_runs(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{run_id}'",
    )
    assert len(children) == 2


def test_incomplete_or_crossing_forecasts_are_rejected():
    grid = target_grid(pd.DatetimeIndex([pd.Timestamp("2025-03-10 04:00", tz="UTC")]), 2, [1])
    good = grid.assign(p10=[1.0, 1.0], p50=[2.0, 2.0], p90=[3.0, 3.0])

    check_predictions(good, grid, QUANTILES)
    with pytest.raises(ValueError, match="cross"):
        check_predictions(good.assign(p10=[5.0, 1.0]), grid, QUANTILES)
    with pytest.raises(ValueError, match="for 2 rows"):
        check_predictions(good.iloc[:1], grid, QUANTILES)


def test_a_saved_backtest_can_be_reloaded(result, tmp_path):
    write_outputs(result, tmp_path, {"zones": 2})

    loaded, params, files = load_saved(tmp_path)

    assert params == {"zones": 2}
    assert loaded.scales == result.scales
    assert loaded.overall() == pytest.approx(result.overall())
    assert "predictions" in files
