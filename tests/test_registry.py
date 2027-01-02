import mlflow
import pandas as pd

from forecast_samples import weekly_base, with_features
from taxi_forecast.evaluation.folds import target_grid
from taxi_forecast.evaluation.registry import MODEL_NAME, register
from taxi_forecast.evaluation.tracking import tracking_uri
from taxi_forecast.models.lightgbm_quantile import LightGBMQuantile

ORIGIN = pd.Timestamp("2025-04-07 04:00", tz="UTC")


def test_the_champion_alias_serves_the_registered_model(tmp_path):
    base = with_features(weekly_base(start="2025-01-01", end="2025-04-15", noise=2.0))
    model = LightGBMQuantile(
        validation_months=1, max_rounds=20, params={"num_leaves": 15, "min_data_in_leaf": 20}
    )
    model.fit(base[base.hour_utc < ORIGIN]).save(tmp_path / "model")

    first = register(tmp_path, tmp_path / "model", "first", champion=True)
    second = register(tmp_path, tmp_path / "model", "second", champion=True)

    mlflow.set_tracking_uri(tracking_uri(tmp_path))
    assert (first, second) == (1, 2)
    alias = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
    assert int(alias.version) == 2
    grid = target_grid(pd.DatetimeIndex([ORIGIN]), 24, [1, 2])
    rows = grid.merge(model.design(base), on=["zone_id", "hour_utc"])
    served = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion").predict(rows)
    direct = model.predict(base, grid)
    assert served["p50"].round(6).tolist() == direct["p50"].round(6).tolist()
