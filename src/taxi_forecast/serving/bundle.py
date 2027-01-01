"""Build the bundle the forecasting API serves: models, recent history and zone metadata.

The API demonstrates the champion model on the test year: LightGBM without weather, as
accurate as with the observed weather in the backtest and free of the need for a weather
forecast (D-024; see docs/results.md). For any day of the test year,
it forecasts the 24 hours from midnight and shows what happened. To give
exactly the backtest's forecasts, the bundle holds the model of each fold, fitted on every
hour before the fold, and the API uses the fold that contains the requested day. TLC data
are published about two months late, so a forecast for tomorrow is not possible anyway.

The bundle (``data/serving/`` by default) contains:

- ``manifest.json``: period, folds, zones, quantiles, horizon;
- ``folds/<n>/``: the LightGBM boosters of fold n (``LightGBMQuantile.save``);
- ``history.parquet``: the pickups and model inputs of the forecast zones over the test
  year and the three weeks before it, lag features included (computed here once, so the
  API does no feature engineering at start-up and stays within 512 MB of memory);
- ``zones.json``: id, name and borough of each forecast zone, busiest first;
- ``results.json``: the backtest metrics of every model, for the interface.

Usage::

    python -m taxi_forecast.serving.bundle
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from taxi_forecast.config import ProjectConfig, load_config, parse_month
from taxi_forecast.evaluation.folds import make_folds
from taxi_forecast.evaluation.report import load_summaries
from taxi_forecast.evaluation.zones import top_zones
from taxi_forecast.features import base_table
from taxi_forecast.features.lags import LAG_FEATURES
from taxi_forecast.models.lightgbm_quantile import CALENDAR_FEATURES, LightGBMQuantile
from taxi_forecast.paths import default_data_dir, zone_lookup_file

logger = logging.getLogger(__name__)

LEAD_DAYS = 21  # history kept before the test year: the longest lag is 14 days


def serving_dir(data_dir: Path) -> Path:
    """Return the default location of the serving bundle."""
    return data_dir / "serving"


def build(config: ProjectConfig, data_dir: Path, output: Path) -> dict:
    """Fit the fold models and write the bundle to ``output``; return the manifest."""
    year, month = parse_month(config.evaluation.test_start)
    test_start = pd.Timestamp(year=year, month=month, day=1, tz=config.data.timezone)
    panel = base_table.load(data_dir, columns=["zone_id", "hour_utc", "pickups"])
    zones = top_zones(panel, config.forecast.top_n_zones, before=test_start.tz_convert("UTC"))
    base = base_table.load(data_dir, zones=zones)
    folds = make_folds(config.evaluation, config.forecast, config.data.timezone)

    output.mkdir(parents=True, exist_ok=True)
    fold_entries = []
    for fold in folds:
        model = LightGBMQuantile(
            quantiles=config.forecast.quantiles,
            validation_months=config.evaluation.validation_months,
            timezone=config.data.timezone,
        ).fit(base[base["hour_utc"] < fold.start])
        model.save(output / "folds" / str(fold.number))
        fold_entries.append(
            {
                "number": fold.number,
                "first_origin": fold.origins[0].isoformat(),
                "last_origin": fold.origins[-1].isoformat(),
                "label": fold.label,
            }
        )
        logger.info("%s: model saved", fold.label)

    history_start = test_start.tz_convert("UTC") - pd.Timedelta(LEAD_DAYS, unit="D")
    # Only what the served model reads, in small types: the API runs in 512 MB of memory.
    columns = ["zone_id", "hour_utc", "pickups", *(c for c in CALENDAR_FEATURES if c in base)]
    history = base.loc[base["hour_utc"] >= history_start, columns].reset_index(drop=True)
    history = history.astype({"zone_id": "int16", "pickups": "int32"})
    history = model.design(history).astype(dict.fromkeys(LAG_FEATURES, "float32"))
    history.to_parquet(output / "history.parquet", index=False)

    lookup = pd.read_csv(zone_lookup_file(data_dir)).set_index("LocationID")
    zone_list = [
        {
            "id": zone,
            "name": str(lookup.loc[zone, "Zone"]),
            "borough": str(lookup.loc[zone, "Borough"]),
        }
        for zone in zones
    ]
    (output / "zones.json").write_text(json.dumps(zone_list, indent=2), encoding="utf-8")

    results = {
        model: {"overall": s["overall"], "fold_mean": s["fold_mean"], "fold_std": s["fold_std"]}
        for model, s in load_summaries(data_dir).items()
    }
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    manifest = {
        "model": "lightgbm_no_weather",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "timezone": config.data.timezone,
        "horizon_hours": config.forecast.horizon_hours,
        "quantiles": list(config.forecast.quantiles),
        "test_start": config.evaluation.test_start,
        "test_end": config.evaluation.test_end,
        "zones": zones,
        "folds": fold_entries,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--output", type=Path, default=None, help="default: data/serving")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output = args.output or serving_dir(args.data_dir)
    manifest = build(load_config(), args.data_dir, output)
    logger.info(
        "Bundle written to %s: %d zones, %d folds",
        output,
        len(manifest["zones"]),
        len(manifest["folds"]),
    )


if __name__ == "__main__":
    main()
