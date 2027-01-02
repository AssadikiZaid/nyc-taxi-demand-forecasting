"""Data drift report of a new month with Evidently.

Compares the distribution of the served model's inputs (the lag features) and of the target
in a new month with the twelve months before it, on the forecast zones, one row per zone
and hour. The weather is not monitored: the served model does not use it (D-024). Evidently picks
a test per column (on samples this large, the normalized Wasserstein distance for numbers)
and flags a column as drifted above its threshold; the dataset drifts when at least half
of the monitored columns do. The monthly DAG reads the summary to decide whether to retrain
out of schedule.

Outputs, in ``data/monitoring/``: ``drift_<month>.html`` (the interactive report) and
``drift_<month>.json`` (the summary used by the DAG).

Usage::

    python -m taxi_forecast.monitoring.drift --month 2026-09
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path

import pandas as pd

from taxi_forecast.config import ProjectConfig, load_config, parse_month
from taxi_forecast.evaluation.zones import top_zones
from taxi_forecast.features import base_table
from taxi_forecast.features.calendar import next_month
from taxi_forecast.features.lags import add_lag_features
from taxi_forecast.paths import default_data_dir

logger = logging.getLogger(__name__)

MONITORED = [
    "pickups",
    "lag_24",
    "lag_168",
    "mean_24_before_lag_24",
    "mean_168_before_lag_24",
    "same_hour_mean_4_weeks",
]
DRIFT_SHARE = 0.5
REFERENCE_SAMPLE = 100_000


def monitoring_dir(data_dir: Path) -> Path:
    """Return the directory of the monitoring reports."""
    return data_dir / "monitoring"


def month_bounds(month: str, timezone: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the first hour of ``month`` and of the next month, New York time, in UTC."""
    year, number = parse_month(month)
    start = pd.Timestamp(year=year, month=number, day=1, tz=timezone)
    after_year, after_number = parse_month(next_month(month))
    end = pd.Timestamp(year=after_year, month=after_number, day=1, tz=timezone)
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def split_periods(
    base: pd.DataFrame, month: str, timezone: str, reference_months: int = 12
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the reference rows (the months before) and the current rows (``month``)."""
    start, end = month_bounds(month, timezone)
    reference_start = start - pd.DateOffset(months=reference_months)
    frame = add_lag_features(base)
    current = frame[(frame["hour_utc"] >= start) & (frame["hour_utc"] < end)]
    reference = frame[(frame["hour_utc"] >= reference_start) & (frame["hour_utc"] < start)]
    if current.empty or reference.empty:
        raise ValueError(f"no data for {month} or for the {reference_months} months before it")
    return reference[MONITORED].dropna(), current[MONITORED].dropna()


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, month: str):
    """Run the Evidently drift preset; return the snapshot and a summary dict."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    if len(reference) > REFERENCE_SAMPLE:
        reference = reference.sample(REFERENCE_SAMPLE, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        snapshot = Report([DataDriftPreset(drift_share=DRIFT_SHARE)]).run(
            reference_data=reference, current_data=current
        )
    columns = {}
    share = 0.0
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if config["type"].endswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
        elif config["type"].endswith("ValueDrift"):
            score, threshold = float(metric["value"]), float(config["threshold"])
            # Statistical tests report a p-value (drift when small), distances a distance
            # (drift when large).
            is_p_value = "p_value" in config["method"]
            columns[config["column"]] = {
                "method": config["method"],
                "threshold": threshold,
                "score": score,
                "drifted": score < threshold if is_p_value else score > threshold,
            }
    summary = {
        "month": month,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drifted_share": share,
        "dataset_drift": share >= DRIFT_SHARE,
        "columns": columns,
    }
    return snapshot, summary


def run(config: ProjectConfig, data_dir: Path, month: str, output: Path) -> dict:
    """Write the HTML report and the JSON summary of ``month``; return the summary."""
    year, number = parse_month(config.evaluation.test_start)
    test_start = pd.Timestamp(year=year, month=number, day=1, tz=config.data.timezone)
    panel = base_table.load(data_dir, columns=["zone_id", "hour_utc", "pickups"])
    zones = top_zones(panel, config.forecast.top_n_zones, before=test_start.tz_convert("UTC"))
    base = base_table.load(data_dir, zones=zones)
    reference, current = split_periods(base, month, config.data.timezone)
    snapshot, summary = drift_report(reference, current, month)
    output.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output / f"drift_{month}.html"))
    (output / f"drift_{month}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--month", required=True, help="month to check, YYYY-MM")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run(load_config(), args.data_dir, args.month, monitoring_dir(args.data_dir))
    drifted = [name for name, column in summary["columns"].items() if column["drifted"]]
    logger.info(
        "%s: %.0f %% of the monitored columns drifted (%s); dataset drift: %s",
        args.month,
        100 * summary["drifted_share"],
        ", ".join(drifted) or "none",
        summary["dataset_drift"],
    )


if __name__ == "__main__":
    main()
