"""Monthly DAG: ingest the new TLC month, check drift, retrain when needed.

Runs on the 5th of each month. TLC publishes a month about two months late, so the month
processed is the one that ended about 75 days before the run (or the ``month`` parameter):

1. ``resolve_month``: picks the month to process;
2. ``ingest``: downloads its trip file and its hourly weather;
3. ``build_panel``: builds its hourly demand panel with PySpark;
4. ``build_features``: extends the calendar and joins the month into the base table;
5. ``drift_report``: Evidently report of the month against the twelve months before;
6. ``decide``: retrains on the quarterly schedule of the backtest (a new fold starts in
   March, June, September and December) or out of schedule when Evidently reports drift;
7. ``retrain``: fits a challenger on every hour before the month, scores it against the
   champion on the month, and promotes it only if it does better.

Every task calls the project's command-line modules with ``uv run``, so Airflow runs in its
own environment: its pinned dependencies (pandas 3 among them) do not mix with the
project's. On GitHub Actions, ``.github/workflows/monthly-retrain.yml`` runs this DAG with
``airflow dags test`` and publishes the reports.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.python import BranchPythonOperator, PythonOperator
from airflow.sdk import DAG, Param

PROJECT = Path(os.environ.get("TAXI_FORECAST_PROJECT", Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get("TAXI_FORECAST_DATA_DIR", PROJECT / "data"))
CHAMPION = Path(os.environ.get("TAXI_FORECAST_CHAMPION", DATA / "models" / "champion"))
RUN = "uv run --extra spark --extra models python -m"
MONTH = "{{ ti.xcom_pull(task_ids='resolve_month') }}"
PUBLICATION_LAG_DAYS = 75
REFIT_MONTHS = {3, 6, 9, 12}


def resolve_month(params: dict, logical_date: datetime | None = None, **_) -> str:
    """Return the month to process: the ``month`` parameter, or ~75 days before the run."""
    if params.get("month"):
        return params["month"]
    moment = (logical_date or datetime.now()) - timedelta(days=PUBLICATION_LAG_DAYS)
    return moment.strftime("%Y-%m")


def decide(ti, **_) -> str:
    """Return the next task: retrain on schedule or on drift, otherwise skip."""
    month = ti.xcom_pull(task_ids="resolve_month")
    summary = json.loads((DATA / "monitoring" / f"drift_{month}.json").read_text())
    scheduled = int(month[5:]) in REFIT_MONTHS
    return "retrain" if scheduled or summary["dataset_drift"] else "skip_retrain"


def command(body: str) -> str:
    """Prefix a shell command with the month to process and strict error handling."""
    return f'set -euo pipefail; M="{MONTH}"; echo "Month: $M"; {body}'


with DAG(
    dag_id="monthly_retrain",
    description="Ingest the new TLC month, report drift with Evidently, retrain if needed",
    schedule="0 6 5 * *",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    params={"month": Param("", type="string", description="Month to process, YYYY-MM")},
    tags=["nyc-taxi", "mlops"],
) as dag:
    environment = {"TAXI_FORECAST_DATA_DIR": str(DATA)}

    def bash(task_id: str, body: str) -> BashOperator:
        """Return a task that runs ``body`` from the project directory."""
        return BashOperator(
            task_id=task_id,
            bash_command=command(body),
            cwd=str(PROJECT),
            env=environment,
            append_env=True,
        )

    month = PythonOperator(task_id="resolve_month", python_callable=resolve_month)
    ingest = bash(
        "ingest",
        f"{RUN} taxi_forecast.ingestion.tlc --start $M --end $M"
        f" && {RUN} taxi_forecast.ingestion.weather --start $M --end $M",
    )
    panel = bash("build_panel", f"{RUN} taxi_forecast.pipeline.demand_hourly --start $M --end $M")
    features = bash(
        "build_features",
        'NEXT=$(date -d "$M-01 +1 month" +%Y-%m)'
        f" && {RUN} taxi_forecast.features.calendar --end $NEXT"
        f" && {RUN} taxi_forecast.features.base_table --start $M --end $M",
    )
    drift = bash("drift_report", f"{RUN} taxi_forecast.monitoring.drift --month $M")
    branch = BranchPythonOperator(task_id="decide", python_callable=decide)
    retrain = bash(
        "retrain", f"{RUN} taxi_forecast.monitoring.challenger --month $M --champion {CHAMPION}"
    )
    skip = EmptyOperator(task_id="skip_retrain")

    month >> ingest >> panel >> features >> drift >> branch >> [retrain, skip]
