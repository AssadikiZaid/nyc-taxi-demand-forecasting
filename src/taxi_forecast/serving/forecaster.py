"""Forecasts served by the API, read from a bundle built by ``taxi_forecast.serving.bundle``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from taxi_forecast.evaluation.folds import daily_origins, target_grid
from taxi_forecast.evaluation.metrics import quantile_column
from taxi_forecast.features.lags import LAG_FEATURES
from taxi_forecast.models.lightgbm_quantile import LightGBMQuantile


class ForecastRequestError(ValueError):
    """Raised for a request the bundle cannot answer (unknown zone, day outside the test)."""


@dataclass
class ServingModel:
    """The fold models, the recent history and the zone metadata of a bundle.

    ``history`` holds the recent pickups with every model input already computed, once at
    start-up: the features of an hour do not depend on the forecast origin.
    """

    manifest: dict
    models: dict[int, LightGBMQuantile]
    history: pd.DataFrame
    zones: list[dict]
    results: dict

    @classmethod
    def load(cls, directory: Path) -> ServingModel:
        """Read a bundle directory."""
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        models = {
            fold["number"]: LightGBMQuantile.load(directory / "folds" / str(fold["number"]))
            for fold in manifest["folds"]
        }
        history = pd.read_parquet(directory / "history.parquet")
        if not set(LAG_FEATURES) <= set(history.columns):  # raw history: compute the inputs
            history = next(iter(models.values())).design(history)
        zones = json.loads((directory / "zones.json").read_text(encoding="utf-8"))
        results_file = directory / "results.json"
        results = (
            json.loads(results_file.read_text(encoding="utf-8")) if results_file.exists() else {}
        )
        return cls(manifest, models, history, zones, results)

    @property
    def timezone(self) -> str:
        """Time zone of the forecast origins (New York)."""
        return self.manifest["timezone"]

    @property
    def first_day(self) -> date:
        """First day that can be forecast."""
        return (
            pd.Timestamp(self.manifest["folds"][0]["first_origin"]).tz_convert(self.timezone).date()
        )

    @property
    def last_day(self) -> date:
        """Last day that can be forecast."""
        return (
            pd.Timestamp(self.manifest["folds"][-1]["last_origin"]).tz_convert(self.timezone).date()
        )

    def fold_of(self, origin: pd.Timestamp) -> int:
        """Return the fold whose model forecasts from ``origin``."""
        for fold in self.manifest["folds"]:
            if pd.Timestamp(fold["first_origin"]) <= origin <= pd.Timestamp(fold["last_origin"]):
                return fold["number"]
        raise ForecastRequestError(f"no model covers {origin}")

    def forecast(
        self, day: date, zones: list[int] | None = None, horizon: int = 24
    ) -> pd.DataFrame:
        """Return the forecast issued at midnight of ``day`` (New York), with the actuals.

        One row per zone and hour: ``zone_id``, ``step``, ``hour_utc``, ``hour_local``, the
        quantiles (``p10``, ``p50``, ``p90``) and ``actual``.
        """
        if not self.first_day <= day <= self.last_day:
            raise ForecastRequestError(
                f"the day must be between {self.first_day} and {self.last_day}"
            )
        if not 1 <= horizon <= self.manifest["horizon_hours"]:
            raise ForecastRequestError(
                f"the horizon must be between 1 and {self.manifest['horizon_hours']} hours"
            )
        known = self.manifest["zones"]
        zones = zones or known
        unknown = sorted(set(zones) - set(known))
        if unknown:
            raise ForecastRequestError(f"zones {unknown} are not forecast by this model")

        hour_local = self.manifest["folds"][0].get("origin_hour_local", 0)
        origin = daily_origins(day, day, hour_local, self.timezone)[0]
        grid = target_grid(pd.DatetimeIndex([origin]), horizon, sorted(zones))
        model = self.models[self.fold_of(origin)]
        forecast = model.predict(self.history, grid, design=self.history)
        hours = self.history["hour_utc"].isin(grid["hour_utc"].unique())
        actual = self.history.loc[hours, ["zone_id", "hour_utc", "pickups"]]
        actual = actual.rename(columns={"pickups": "actual"})
        forecast = forecast.merge(actual, on=["zone_id", "hour_utc"], how="left")
        forecast["hour_local"] = forecast["hour_utc"].dt.tz_convert(self.timezone)
        columns = [quantile_column(level) for level in self.manifest["quantiles"]]
        keep = ["zone_id", "step", "hour_utc", "hour_local", *columns, "actual"]
        return forecast[keep]
