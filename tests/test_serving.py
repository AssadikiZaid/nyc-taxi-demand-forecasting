import json

import pandas as pd
import pytest

from forecast_samples import WEATHER, weekly_base, with_features

pytest.importorskip("fastapi")  # the serving group is optional

from fastapi.testclient import TestClient

from taxi_forecast.evaluation.folds import daily_origins
from taxi_forecast.models.lightgbm_quantile import LightGBMQuantile
from taxi_forecast.serving.app import create_app

NEW_YORK = "America/New_York"


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """A bundle with one fold covering 7 to 13 April 2025, for zones 1 and 2."""
    directory = tmp_path_factory.mktemp("bundle")
    base = with_features(weekly_base(start="2025-01-01", end="2025-04-15", noise=2.0))
    origins = daily_origins(
        pd.Timestamp("2025-04-07").date(), pd.Timestamp("2025-04-13").date(), 0, NEW_YORK
    )
    model = LightGBMQuantile(
        weather_features=WEATHER,
        validation_months=1,
        max_rounds=30,
        params={"num_leaves": 15, "min_data_in_leaf": 20},
    ).fit(base[base.hour_utc < origins[0]])
    model.save(directory / "folds" / "1")
    base[base.hour_utc >= pd.Timestamp("2025-03-01", tz="UTC")].to_parquet(
        directory / "history.parquet", index=False
    )
    manifest = {
        "model": "lightgbm",
        "timezone": NEW_YORK,
        "horizon_hours": 24,
        "quantiles": [0.1, 0.5, 0.9],
        "zones": [1, 2],
        "folds": [
            {
                "number": 1,
                "first_origin": origins[0].isoformat(),
                "last_origin": origins[-1].isoformat(),
                "label": "fold 1",
            }
        ],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    zones = [
        {"id": 1, "name": "Alpha", "borough": "Manhattan"},
        {"id": 2, "name": "Beta", "borough": "Queens"},
    ]
    (directory / "zones.json").write_text(json.dumps(zones))
    (directory / "results.json").write_text(json.dumps({"lightgbm": {"overall": {"wape": 0.1}}}))
    return directory


@pytest.fixture(scope="module")
def client(bundle):
    with TestClient(create_app(bundle)) as client:
        yield client


def test_health_and_zones(client):
    health = client.get("/health").json()

    assert health["status"] == "ok"
    assert (health["first_day"], health["last_day"]) == ("2025-04-07", "2025-04-13")
    assert [zone["name"] for zone in client.get("/zones").json()] == ["Alpha", "Beta"]
    assert client.get("/results").json()["lightgbm"]["overall"]["wape"] == 0.1


def test_a_day_is_forecast_from_midnight_with_the_actuals(client):
    response = client.post("/forecast", json={"date": "2025-04-09", "zone_ids": [2]})

    assert response.status_code == 200
    body = response.json()
    assert body["fold"] == 1
    assert body["origin_local"].startswith("2025-04-09T00:00:00")
    hours = body["zones"][0]["hours"]
    assert len(hours) == 24
    assert body["zones"][0]["name"] == "Beta"
    assert all(h["p10"] <= h["p50"] <= h["p90"] for h in hours)
    assert all(isinstance(h["actual"], int) for h in hours)
    assert hours[-1]["hour_local"].startswith("2025-04-09T23:00:00")


def test_all_zones_and_a_shorter_horizon(client):
    body = client.post("/forecast", json={"date": "2025-04-07", "horizon": 6}).json()

    assert [zone["zone_id"] for zone in body["zones"]] == [1, 2]
    assert all(len(zone["hours"]) == 6 for zone in body["zones"])


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"date": "2025-05-01"}, "between 2025-04-07 and 2025-04-13"),
        ({"date": "2025-04-09", "zone_ids": [99]}, "not forecast"),
    ],
)
def test_requests_the_model_cannot_answer_are_rejected(client, payload, message):
    response = client.post("/forecast", json=payload)

    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_an_invalid_horizon_is_rejected_by_validation(client):
    assert client.post("/forecast", json={"date": "2025-04-09", "horizon": 30}).status_code == 422


def test_the_interface_is_served_at_the_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "<title>NYC Taxi Demand Forecast</title>" in response.text


def test_the_zone_shapes_are_served(client):
    shapes = client.get("/zones.geojson").json()

    assert shapes["type"] == "FeatureCollection"
    assert len(shapes["features"]) == 263
