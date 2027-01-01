r"""Convert the TLC taxi zone shapefile into a small GeoJSON for the web interface.

Run once; the output is committed as ``src/taxi_forecast/serving/static/taxi_zones.geojson``.
Needs ``pyshp``, ``pyproj`` and ``shapely``, which are not project dependencies:

    uv run --with pyshp --with pyproj --with shapely python scripts/make_zone_shapes.py \\
        taxi_zones/taxi_zones.shp

The shapes come in the New York State Plane projection (feet); they are converted to
longitude and latitude, simplified to about 15 m and rounded to 5 decimals (about 1 m).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import shapefile
import shapely
from pyproj import Transformer
from shapely.geometry import mapping, shape

OUTPUT = Path(__file__).resolve().parents[1] / "src/taxi_forecast/serving/static/taxi_zones.geojson"


def round_coordinates(geometry: dict, digits: int = 5) -> dict:
    """Round every coordinate of a GeoJSON geometry."""

    def walk(value):
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], (int, float)):
            return [round(value[0], digits), round(value[1], digits)]
        return [walk(item) for item in value]

    return {"type": geometry["type"], "coordinates": walk(geometry["coordinates"])}


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shapefile", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    to_lonlat = Transformer.from_crs("EPSG:2263", "EPSG:4326", always_xy=True).transform
    reader = shapefile.Reader(str(args.shapefile))
    fields = [field[0] for field in reader.fields[1:]]
    features = {}
    for record in reader.shapeRecords():
        attributes = dict(zip(fields, record.record, strict=True))
        zone_id = int(attributes["LocationID"])
        geometry = shapely.transform(
            shape(record.shape.__geo_interface__), to_lonlat, interleaved=False
        )
        geometry = geometry.simplify(0.00015, preserve_topology=True)
        if zone_id in features:  # a few zones come in several records
            geometry = geometry.union(shape(features[zone_id]["geometry"]))
        features[zone_id] = {
            "type": "Feature",
            "properties": {
                "id": zone_id,
                "zone": attributes["zone"],
                "borough": attributes["borough"],
            },
            "geometry": mapping(geometry),
        }
    collection = {
        "type": "FeatureCollection",
        "features": [
            {**feature, "geometry": round_coordinates(feature["geometry"])}
            for _, feature in sorted(features.items())
        ],
    }
    args.output.write_text(json.dumps(collection, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {args.output}: {len(features)} zones, {args.output.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
