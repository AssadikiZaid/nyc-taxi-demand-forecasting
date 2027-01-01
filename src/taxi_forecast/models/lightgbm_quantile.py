"""Global LightGBM model with lag features, one booster per quantile.

One model is shared by every zone (the zone is a categorical feature), so busy and quiet
zones learn from each other. Features of hour t: the zone, New York calendar facts, the
weather (observed, see D-017) and pickups at t - 24 h or earlier (``features.lags``). Each
quantile has its own booster trained with the pinball loss (``objective="quantile"``); the
number of trees is chosen by early stopping on the last months of the training data, which
are left out of the trees (the lag features still bring the latest hours at forecast time;
``refit=True`` retrains on every hour, at twice the cost). Quantiles are sorted around the
median if they cross.

Quantile boosters tend to give intervals that are too narrow on new data. With
``calibrate=True`` (the default) the P10-P90 interval is widened by conformalized quantile
regression (Romano et al., 2019) on those held-out months: each validation hour gets the
score max(P10 - y, y - P90) divided by the interval width, and every interval is then
widened on both sides by the 80th percentile of the scores times its width, so that about
80 % of held-out values fall inside (D-023).
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from taxi_forecast.evaluation.metrics import quantile_column
from taxi_forecast.features.lags import LAG_FEATURES, add_lag_features
from taxi_forecast.models.base import PREDICTION_KEYS, uncross

CALENDAR_FEATURES = [
    "local_hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "is_ny_state_holiday",
    "is_clock_change_day",
]

DEFAULT_PARAMS = {
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
}


class LightGBMQuantile:
    """Global gradient-boosted trees forecasting P10, P50 and P90."""

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        weather_features: tuple[str, ...] = (),
        validation_months: int = 2,
        max_rounds: int = 1000,
        early_stopping_rounds: int = 50,
        refit: bool = False,
        calibrate: bool = True,
        timezone: str = "America/New_York",
        params: dict | None = None,
        name: str = "lightgbm",
    ) -> None:
        """Set the quantiles, the weather columns (empty to ignore the weather) and boosting."""
        if 0.5 not in quantiles:
            raise ValueError("quantiles must include the median (0.5)")
        self.quantiles = tuple(sorted(quantiles))
        self.weather_features = tuple(weather_features)
        self.validation_months = validation_months
        self.max_rounds = max_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.refit = refit
        self.calibrate = calibrate
        self.conformal_: float = 0.0
        self.timezone = timezone
        self.boosting = {**DEFAULT_PARAMS, **(params or {})}
        self.name = name
        self.zones_: list[int] | None = None
        self.boosters_: dict[float, lgb.Booster] = {}
        self.best_rounds_: dict[float, int] = {}

    @property
    def features(self) -> list[str]:
        """Names of the model inputs, in order."""
        return ["zone_id", *CALENDAR_FEATURES, *self.weather_features, *LAG_FEATURES]

    def params(self) -> dict[str, object]:
        """Return the settings worth logging with a run."""
        return {
            "weather": ",".join(self.weather_features) or "none",
            "validation_months": self.validation_months,
            "refit": self.refit,
            "calibrate": self.calibrate,
            **{key: value for key, value in self.boosting.items() if key != "verbosity"},
            **{f"rounds_{quantile_column(q)}": r for q, r in self.best_rounds_.items()},
        }

    def design(self, history: pd.DataFrame) -> pd.DataFrame:
        """Return ``history`` with every model input, sorted by zone and hour.

        The features of an hour only depend on earlier hours, not on the forecast origin, so
        the result can be computed once and reused for many forecasts (as the API does).
        """
        frame = add_lag_features(history)
        frame["month"] = frame["hour_utc"].dt.tz_convert(self.timezone).dt.month.astype("int8")
        for column in CALENDAR_FEATURES:
            if frame[column].dtype == bool:
                frame[column] = frame[column].astype("int8")
        return frame

    def fit(self, history: pd.DataFrame) -> LightGBMQuantile:
        """Train one booster per quantile on ``history``."""
        self.zones_ = sorted(int(zone) for zone in history["zone_id"].unique())
        frame = self.design(history).dropna(subset=LAG_FEATURES)
        frame["zone_id"] = pd.Categorical(frame["zone_id"], categories=self.zones_)
        cutoff = frame["hour_utc"].max() - pd.DateOffset(months=self.validation_months)
        train, valid = frame[frame["hour_utc"] <= cutoff], frame[frame["hour_utc"] > cutoff]
        if train.empty or (self.validation_months and valid.empty):
            raise ValueError("history is too short for the lags and the validation months")

        for level in self.quantiles:
            params = {**self.boosting, "objective": "quantile", "alpha": level}
            rounds, booster = self.max_rounds, None
            if self.validation_months:
                booster = lgb.train(
                    params,
                    lgb.Dataset(train[self.features], train["pickups"]),
                    num_boost_round=self.max_rounds,
                    valid_sets=[lgb.Dataset(valid[self.features], valid["pickups"])],
                    callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                )
                rounds = max(booster.best_iteration, 1)
            self.best_rounds_[level] = rounds
            if booster is None or self.refit:
                booster = lgb.train(
                    params, lgb.Dataset(frame[self.features], frame["pickups"]), rounds
                )
            self.boosters_[level] = booster

        self.conformal_ = 0.0
        if self.calibrate and self.validation_months and not self.refit:
            self.conformal_ = self._conformal_widening(valid)
        return self

    def save(self, directory: Path) -> None:
        """Write the boosters (LightGBM text format) and the settings to ``directory``."""
        if not self.boosters_:
            raise RuntimeError("call fit() before save()")
        directory.mkdir(parents=True, exist_ok=True)
        for level, booster in self.boosters_.items():
            booster.save_model(str(directory / f"{quantile_column(level)}.txt"))
        settings = {
            "name": self.name,
            "quantiles": list(self.quantiles),
            "weather_features": list(self.weather_features),
            "timezone": self.timezone,
            "zones": self.zones_,
            "conformal": self.conformal_,
            "best_rounds": {quantile_column(q): r for q, r in self.best_rounds_.items()},
        }
        (directory / "model.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> LightGBMQuantile:
        """Read a model written by ``save``; it can forecast but not be refitted."""
        settings = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        model = cls(
            quantiles=tuple(settings["quantiles"]),
            weather_features=tuple(settings["weather_features"]),
            timezone=settings["timezone"],
            name=settings["name"],
        )
        model.zones_ = [int(zone) for zone in settings["zones"]]
        model.conformal_ = float(settings["conformal"])
        model.boosters_ = {
            level: lgb.Booster(model_file=str(directory / f"{quantile_column(level)}.txt"))
            for level in model.quantiles
        }
        return model

    def _interval(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return the raw lowest and highest quantile forecasts of ``rows``."""
        low, high = self.boosters_[self.quantiles[0]], self.boosters_[self.quantiles[-1]]
        return low.predict(rows[self.features]), high.predict(rows[self.features])

    def _conformal_widening(self, valid: pd.DataFrame) -> float:
        """Return the widening factor that gives the nominal coverage on ``valid``."""
        low, high = self._interval(valid)
        width = np.maximum(high - low, 1.0)
        actual = valid["pickups"].to_numpy(dtype=float)
        scores = np.maximum(low - actual, actual - high) / width
        target = self.quantiles[-1] - self.quantiles[0]  # 0.8 for P10-P90
        level = min(1.0, np.ceil((len(scores) + 1) * target) / len(scores))
        return float(np.quantile(scores, level))

    def predict(
        self, history: pd.DataFrame, grid: pd.DataFrame, design: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """Return the quantile forecasts of every row of ``grid``.

        ``design``, the output of ``design(history)``, saves recomputing the features.
        """
        if not self.boosters_:
            raise RuntimeError("call fit() before predict()")
        if grid["step"].max() > 24:
            raise ValueError("lag features are only leakage-free up to a 24-hour horizon")
        unknown = set(grid["zone_id"].unique()) - set(self.zones_ or [])
        if unknown:
            raise ValueError(f"zones {sorted(unknown)} were not in the training data")

        frame = self.design(history) if design is None else design
        frame = frame[frame["hour_utc"].isin(grid["hour_utc"].unique())]  # rows needed only
        rows = grid[PREDICTION_KEYS].merge(
            frame[["hour_utc", *self.features]], on=["zone_id", "hour_utc"], how="left"
        )
        if rows[LAG_FEATURES].isna().any().any():
            raise ValueError("history is too short to compute the lags of some forecast hours")
        rows["zone_id"] = pd.Categorical(rows["zone_id"], categories=self.zones_)

        values = np.column_stack(
            [self.boosters_[level].predict(rows[self.features]) for level in self.quantiles]
        )
        if self.conformal_:
            widening = self.conformal_ * np.maximum(values[:, -1] - values[:, 0], 1.0)
            values[:, 0] -= widening
            values[:, -1] += widening
        values = uncross(np.clip(values, 0, None), self.quantiles.index(0.5))
        result = grid[PREDICTION_KEYS].reset_index(drop=True)
        result[[quantile_column(level) for level in self.quantiles]] = values
        return result
