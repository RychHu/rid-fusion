"""Exercise report and command contracts from the public entry point."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from rid_fusion.desktop_api import build_parser
from rid_fusion.models import RIDObservation
from rid_fusion.pipeline import process_observations
from rid_fusion.comparison import compare_algorithms, fuse_group_simple_average
from rid_fusion.training.metrics import horizontal_error_m

SAMPLE = (
    Path(__file__).resolve().parents[1] / "sample_data" / "observations_example.csv"
)


@pytest.mark.parametrize("fmt", ["json", "csv", "md"])
@pytest.mark.parametrize("source", ["import", "export"])
def test_reports(tmp_path: Path, fmt: str, source: str) -> None:
    path = tmp_path / "nested" / f"states.{fmt}"
    inputs = ["--path", str(SAMPLE)] if source == "import" else ["--duration", "3"]
    args = build_parser().parse_args(
        [source, *inputs, "--format", fmt, "--output", str(path)]
    )
    response = args.func(args)
    assert response["state_count"] == 3
    text = path.read_text(encoding="utf-8-sig")
    if fmt == "json":
        data = json.loads(text)
        assert len(data["states"]) == 3
        assert bool(data["comparison"]) == (source == "export")
        assert data["states"][0]["used_observation_ids"]
    elif fmt == "csv":
        assert len(list(csv.DictReader(text.splitlines()))) == 3
    else:
        assert "融合状态" in text
        assert ("算法对比" in text) == (source == "export")


def test_input_protected_and_jsonl_recovers(tmp_path: Path) -> None:
    source = tmp_path / "mixed.jsonl"
    row = dict(
        uas_id="X", protocol="BLE", lat=0, lon=0, alt=0, vx_ms="null", timestamp=0
    )
    data = json.dumps(row) + "\n{broken\n" + json.dumps(dict(row, timestamp=1))
    source.write_text(data)
    args = build_parser().parse_args(["import", "--path", str(source)])
    result = args.func(args)
    assert result["import"]["issues"][0]["row"] == 2
    assert result["state_count"] == 2
    assert result["states"][0]["alt"] == 0
    assert result["states"][0]["vx"] is None
    args.output = str(source)
    with pytest.raises(ValueError, match="differ"):
        args.func(args)
    assert source.read_text() == data


def test_antimeridian_and_unknown_error() -> None:
    rows = [
        RIDObservation(uas_id="X", lat_deg=0, lon_deg=x) for x in (179.9999, -179.9999)
    ]
    result = process_observations(rows)
    group = result["groups"][0]
    assert not group.identity_conflict
    assert horizontal_error_m(0, 179.9999, 0, -179.9999) == pytest.approx(22.264)
    for state in (result["states"][0], fuse_group_simple_average(group)):
        assert abs(state.lon_deg) == pytest.approx(180)
    for score in compare_algorithms([group]).values():
        assert score["sample_count"] == 0
        assert score["horizontal_rmse_m"] is None


def test_invalid_input_is_a_json_error() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "rid_fusion.desktop_api",
            "multi",
            "--altitude-step-m",
            "inf",
        ],
        capture_output=True,
    )
    assert result.returncode == 1
    assert not result.stdout
    assert json.loads(result.stderr)["error"] == "ValueError"
