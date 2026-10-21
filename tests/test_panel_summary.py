import json
from pathlib import Path

import pandas as pd
import pytest

from taxi_forecast.paths import demand_hourly_dir, quality_report_file, zone_lookup_file
from taxi_forecast.pipeline.panel_summary import main, render, summarize
from tlc_samples import write_zone_lookup

NEW_YORK = "America/New_York"


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    write_zone_lookup(zone_lookup_file(tmp_path), [1, 2])
    hours = pd.date_range("2025-01-01 05:00", periods=3, freq="h", tz="UTC")  # 00:00-02:00 EST
    panel = pd.DataFrame(
        {
            "zone_id": [1, 1, 1, 2, 2, 2],
            "hour_utc": list(hours) * 2,
            "pickups": [5, 1, 0, 2, 0, 0],
        }
    )
    partition = demand_hourly_dir(tmp_path) / "year=2025" / "month=1"
    partition.mkdir(parents=True)
    panel.to_parquet(partition / "part-0.parquet", index=False)
    report = quality_report_file(tmp_path, 2025, 1)
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"month": "2025-01", "rows_raw": 10, "rules_version": 3}))
    return tmp_path


def test_summary_figures(data_dir):
    summary = summarize(data_dir, NEW_YORK)

    assert summary.months == ["2025-01"]
    assert summary.rules_versions == [3]
    assert (summary.zones, summary.hours, summary.rows) == (2, 3, 6)
    assert summary.pickups == 8
    assert summary.raw_trips == 10
    assert summary.zero_cell_share == pytest.approx(3 / 6)
    assert summary.top_zones["zone_id"].tolist() == [1, 2]
    assert summary.top_zones["share"].tolist() == pytest.approx([6 / 8, 2 / 8])
    assert summary.mean_by_local_hour.to_dict() == {0: 7, 1: 1, 2: 0}


def test_render_and_command_line(data_dir, capsys):
    text = render(summarize(data_dir, NEW_YORK), data_dir)
    assert "80.00% of 10 raw trips" in text
    assert "busiest 00:00" in text

    main(["--data-dir", str(data_dir), "--top", "1"])
    assert "1 Zone 1 (Manhattan)" in capsys.readouterr().out


def test_missing_panel_points_to_make_panel(tmp_path):
    with pytest.raises(FileNotFoundError, match="make panel"):
        summarize(tmp_path, NEW_YORK)
