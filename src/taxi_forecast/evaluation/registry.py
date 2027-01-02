r"""Register a served model in the MLflow Model Registry and point the ``champion`` alias at it.

The model is logged as an MLflow ``pyfunc`` model wrapping ``LightGBMQuantile``: loaded with
``mlflow.pyfunc.load_model("models:/nyc-taxi-demand@champion")``, it takes rows of model
inputs (the output of ``LightGBMQuantile.design`` for the hours to forecast) and returns
their P10, P50 and P90. Moving the alias is how a promotion is recorded.

Usage::

    python -m taxi_forecast.evaluation.registry data/models/champion \
        --description "Challenger trained before 2026-10, promoted" --champion
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from taxi_forecast.evaluation.metrics import quantile_column
from taxi_forecast.evaluation.tracking import use_local_store
from taxi_forecast.models.base import uncross
from taxi_forecast.models.lightgbm_quantile import LightGBMQuantile
from taxi_forecast.paths import default_data_dir

MODEL_NAME = "nyc-taxi-demand"


class QuantileModel(mlflow.pyfunc.PythonModel):
    """MLflow wrapper of a saved ``LightGBMQuantile``."""

    def load_context(self, context) -> None:
        """Load the boosters from the logged artifacts."""
        self.model = LightGBMQuantile.load(Path(context.artifacts["model"]))

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        """Return the quantile forecasts of rows of model inputs."""
        rows = model_input.copy()
        rows["zone_id"] = pd.Categorical(rows["zone_id"], categories=self.model.zones_)
        levels = self.model.quantiles
        values = np.column_stack(
            [self.model.boosters_[level].predict(rows[self.model.features]) for level in levels]
        )
        if self.model.conformal_:
            widening = self.model.conformal_ * np.maximum(values[:, -1] - values[:, 0], 1.0)
            values[:, 0] -= widening
            values[:, -1] += widening
        values = uncross(np.clip(values, 0, None), levels.index(0.5))
        return pd.DataFrame(values, columns=[quantile_column(level) for level in levels])


def register(
    data_dir: Path, model_dir: Path, description: str, champion: bool, metrics: dict | None = None
) -> int:
    """Log ``model_dir`` as a new version of the registered model; return the version."""
    experiment_id = use_local_store(data_dir, experiment="registry")
    settings = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    with mlflow.start_run(experiment_id=experiment_id, run_name=description):
        mlflow.log_params({"model": settings["name"], "zones": len(settings["zones"])})
        if metrics:
            mlflow.log_metrics(metrics)
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=QuantileModel(),
            artifacts={"model": str(model_dir)},
        )
    version = mlflow.register_model(info.model_uri, MODEL_NAME)
    client = MlflowClient()
    client.update_model_version(MODEL_NAME, version.version, description=description)
    if champion:
        client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
    return int(version.version)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--description", required=True)
    parser.add_argument("--champion", action="store_true", help="point the alias at it")
    parser.add_argument("--wape", type=float, help="WAPE to record with the version")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    args = parser.parse_args(argv)
    metrics = {"wape": args.wape} if args.wape is not None else None
    version = register(args.data_dir, args.model_dir, args.description, args.champion, metrics)
    alias = " (alias champion)" if args.champion else ""
    print(f"{MODEL_NAME} version {version}{alias}")


if __name__ == "__main__":
    main()
