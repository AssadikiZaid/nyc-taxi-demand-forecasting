"""Log backtests to a local MLflow store.

The store is a SQLite database with an artifact folder, both under ``data/mlflow/``. Each
backtest is one parent run, named after the model, holding the parameters, the metrics over
the whole test year, their mean and spread over the folds, and the result files. Each fold
is a nested child run with its own metrics. ``make mlflow-ui`` opens the interface.
"""

from __future__ import annotations

import os
from pathlib import Path

# MLflow sends anonymous usage data by default; this project keeps everything local.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow

from taxi_forecast.evaluation.backtest import BacktestResult
from taxi_forecast.paths import mlflow_dir

EXPERIMENT = "backtests"


def tracking_uri(data_dir: Path) -> str:
    """Return the URI of the local MLflow database."""
    return f"sqlite:///{(mlflow_dir(data_dir) / 'mlflow.db').resolve()}"


def use_local_store(data_dir: Path, experiment: str = EXPERIMENT) -> str:
    """Point MLflow at the local store and return the id of ``experiment``."""
    store = mlflow_dir(data_dir)
    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri(data_dir))
    found = mlflow.get_experiment_by_name(experiment)
    if found is not None:
        return found.experiment_id
    artifacts = (store / "artifacts").resolve().as_uri()
    return mlflow.create_experiment(experiment, artifact_location=artifacts)


def log_backtest(
    data_dir: Path, result: BacktestResult, params: dict, files: dict[str, Path]
) -> str:
    """Log one backtest as a parent run with one child run per fold; return its run id."""
    experiment_id = use_local_store(data_dir)
    by_fold = result.by_fold()
    with mlflow.start_run(experiment_id=experiment_id, run_name=result.model) as parent:
        mlflow.log_params(params)
        mlflow.log_metrics(result.overall())
        mlflow.log_metrics({f"fold_mean_{k}": v for k, v in by_fold.mean().items()})
        if len(by_fold) > 1:
            mlflow.log_metrics({f"fold_std_{k}": v for k, v in by_fold.std(ddof=1).items()})
        for path in files.values():
            mlflow.log_artifact(str(path))
        for fold, metrics in by_fold.iterrows():
            with mlflow.start_run(
                experiment_id=experiment_id, run_name=f"{result.model} fold {fold}", nested=True
            ):
                mlflow.log_params({"model": result.model, "fold": int(fold)})
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
                mlflow.log_metric("seconds", result.seconds.get(int(fold), float("nan")))
        return parent.info.run_id
