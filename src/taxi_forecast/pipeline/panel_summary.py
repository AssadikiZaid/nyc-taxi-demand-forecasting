"""Print a short overview of the hourly demand panel that was built.

It reads only local files (the panel, the monthly quality reports and the zone table), so
it runs offline in a few seconds. Useful to check a run at a glance.

Usage::

    python -m taxi_forecast.pipeline.panel_summary
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from taxi_forecast.config import load_config
from taxi_forecast.paths import default_data_dir, demand_hourly_dir, zone_lookup_file


@dataclass(frozen=True)
class PanelSummary:
    """Key figures of the demand panel."""

    months: list[str]
    rules_versions: list[int]
    zones: int
    hours: int
    rows: int
    pickups: int
    raw_trips: int
    zero_cell_share: float
    top_zones: pd.DataFrame  # columns: zone_id, name, borough, pickups, share
    mean_by_local_hour: pd.Series  # mean pickups per hour of the day, all zones


def summarize(data_dir: Path, timezone: str, top: int = 10) -> PanelSummary:
    """Compute the key figures of the panel stored under ``data_dir``.

    Raises:
        FileNotFoundError: If no panel has been built yet.
    """
    panel_dir = demand_hourly_dir(data_dir)
    if not panel_dir.exists():
        raise FileNotFoundError(f"No panel in {panel_dir}: build it first with `make panel`")
    panel = pd.read_parquet(panel_dir, columns=["zone_id", "hour_utc", "pickups", "year", "month"])
    panel["year"] = panel["year"].astype(int)
    panel["month"] = panel["month"].astype(int)

    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((data_dir / "quality").glob("quality_*.json"))
    ]
    months = sorted(f"{y}-{m:02d}" for y, m in panel[["year", "month"]].drop_duplicates().values)
    reports = [report for report in reports if report["month"] in months]

    zones = pd.read_csv(zone_lookup_file(data_dir)).set_index("LocationID")
    by_zone = panel.groupby("zone_id")["pickups"].sum().sort_values(ascending=False)
    total = int(by_zone.sum())
    top_zones = by_zone.head(top).rename("pickups").reset_index()
    top_zones["name"] = top_zones["zone_id"].map(zones["Zone"])
    top_zones["borough"] = top_zones["zone_id"].map(zones["Borough"])
    top_zones["share"] = top_zones["pickups"] / total if total else 0.0

    local_hour = panel["hour_utc"].dt.tz_convert(timezone).dt.hour.rename("local_hour")
    hourly_total = panel.groupby([panel["hour_utc"], local_hour])["pickups"].sum()
    mean_by_local_hour = hourly_total.groupby(level="local_hour").mean()

    return PanelSummary(
        months=months,
        rules_versions=sorted({report.get("rules_version", 1) for report in reports}),
        zones=panel["zone_id"].nunique(),
        hours=panel["hour_utc"].nunique(),
        rows=len(panel),
        pickups=total,
        raw_trips=sum(report["rows_raw"] for report in reports),
        zero_cell_share=float((panel["pickups"] == 0).mean()),
        top_zones=top_zones,
        mean_by_local_hour=mean_by_local_hour,
    )


def render(summary: PanelSummary, data_dir: Path) -> str:
    """Format the summary as plain text for the terminal."""
    kept = f" ({summary.pickups / summary.raw_trips:.2%} of {summary.raw_trips:,} raw trips)"
    versions = ", ".join(str(version) for version in summary.rules_versions) or "unknown"
    peak = summary.mean_by_local_hour.idxmax()
    low = summary.mean_by_local_hour.idxmin()
    lines = [
        f"Hourly demand panel in {data_dir}",
        f"  Months        {len(summary.months)} ({summary.months[0]} to {summary.months[-1]})"
        f", cleaning rules version {versions}",
        f"  Grid          {summary.zones} zones x {summary.hours:,} hours = {summary.rows:,} rows",
        f"  Pickups       {summary.pickups:,}" + (kept if summary.raw_trips else ""),
        f"  Empty cells   {summary.zero_cell_share:.1%} of zone-hours have no pickup",
        "",
        "Busiest zones (share of all pickups)",
    ]
    for rank, row in enumerate(summary.top_zones.itertuples(), start=1):
        label = f"{row.zone_id} {row.name} ({row.borough})"
        lines.append(f"  {rank:>2}. {label:<48} {row.share:6.1%}")
    lines += [
        "",
        "Average pickups per hour, all zones (New York time)",
        f"  busiest {peak:02d}:00 -> {summary.mean_by_local_hour[peak]:,.0f}"
        f"   quietest {low:02d}:00 -> {summary.mean_by_local_hour[low]:,.0f}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--top", type=int, default=10, help="number of zones to list")
    args = parser.parse_args(argv)
    print(render(summarize(args.data_dir, config.data.timezone, args.top), args.data_dir))


if __name__ == "__main__":
    main()
