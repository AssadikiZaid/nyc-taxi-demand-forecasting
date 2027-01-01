"""Log backtests to a local MLflow store.

The store is a SQLite database with an artifact folder, both under ``data/mlflow/``. Each
backtest is one parent run, named after the model, holding the parameters, the metrics over
the whole test year, their mean and spread over the folds, and the result files. Each fold
is a nested child run with its own metrics. ``make mlflow-ui`` opens the interface.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# MLflow sends anonymous usage data by default; this project keeps everything local.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import pandas as pd

from taxi_forecast.evaluation.backtest import BacktestResult
from taxi_forecast.paths import default_data_dir, mlflow_dir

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


def load_saved(directory: Path) -> tuple[BacktestResult, dict, dict[str, Path]]:
    """Rebuild a backtest written by ``write_outputs`` (for example by the CI workflow)."""
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    result = BacktestResult(
        model=summary["model"],
        quantiles=tuple(summary["quantiles"]),
        timezone=summary["timezone"],
        predictions=pd.read_parquet(directory / "predictions.parquet"),
        scales={int(k): v for k, v in summary["naive_scale_per_fold"].items()},
        seconds={int(k): v for k, v in summary["seconds_per_fold"].items()},
    )
    files = {path.stem: path for path in sorted(directory.iterdir()) if path.is_file()}
    return result, summary["params"], files


def main(argv: list[str] | None = None) -> None:
    """Log backtests saved on disk (e.g. downloaded from CI) to the local MLflow store."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("directories", nargs="+", type=Path, help="data/backtests/<model>")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    args = parser.parse_args(argv)
    for directory in args.directories:
        result, params, files = load_saved(directory)
        run_id = log_backtest(args.data_dir, result, params, files)
        print(f"{result.model}: logged as run {run_id}")


if __name__ == "__main__":
    main()
