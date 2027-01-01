from forecast_samples import NEW_YORK, weekly_base
from taxi_forecast.config import EvaluationConfig, load_config
from taxi_forecast.evaluation.backtest import run_backtest, write_outputs
from taxi_forecast.evaluation.folds import make_folds
from taxi_forecast.evaluation.report import load_summaries, render
from taxi_forecast.models.seasonal_naive import SeasonalNaive

QUANTILES = (0.1, 0.5, 0.9)


def test_the_report_has_one_row_per_model(tmp_path):
    base = weekly_base(start="2025-01-01", end="2025-04-02", noise=2.0)
    evaluation = EvaluationConfig("2025-03", "2025-03", fold_months=1, validation_months=0)
    folds = make_folds(evaluation, load_config().forecast, NEW_YORK)
    result = run_backtest(
        lambda: SeasonalNaive(QUANTILES, residual_weeks=4), base, folds, 24, QUANTILES, NEW_YORK
    )
    params = {
        "zones": 2,
        "horizon_hours": 24,
        "test_start": "2025-03",
        "test_end": "2025-03",
        "fold_months": 1,
        "folds": 1,
    }
    write_outputs(result, tmp_path / "backtests" / "seasonal_naive", params)

    report = render(load_summaries(tmp_path))

    assert "| Seasonal naive (same hour last week) |" in report
    assert "2 busiest zones" in report
