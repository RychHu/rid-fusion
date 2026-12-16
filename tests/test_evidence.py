"""Regression checks for traceable imports and optional replay exclusion."""

import hashlib
import json
from pathlib import Path

import pytest

from rid_fusion.desktop_api import build_parser
from rid_fusion.fusion import RIDFusionEngine
from rid_fusion.replay import ReplaySession
from rid_fusion.comparison import fuse_group_simple_average
from rid_fusion.reporting import export_csv, export_markdown
from rid_fusion.models import FusedState, SpatioTemporalToken
from rid_fusion.tokenizer import deduplicate_tokens
import csv
from rid_fusion.importers import load_observation_file
from rid_fusion.models import RIDObservation, ProtocolType


def test_duplicate_records_are_auditable_and_optional(tmp_path: Path) -> None:
    path = tmp_path / "records.json"
    out = tmp_path / "report.json"
    row = dict(
        observation_id="same",
        uas_id="A",
        protocol="WIFI",
        timestamp_utc=3,
        lat_deg=0,
        lon_deg=0,
        receiver_id="RX1",
    )
    path.write_text(
        json.dumps([row, row, dict(row, receiver_id="RX2", lon_deg=0.0003)])
    )
    parser = build_parser()
    args = parser.parse_args(["import", "--path", str(path)])
    first = args.func(args)
    assert first["states"][0]["lon"] == pytest.approx(0.0001)
    assert first["states"][0]["evidence_count"] == 3
    args = parser.parse_args(
        [
            "import",
            "--path",
            str(path),
            "--deduplicate",
            "--format",
            "json",
            "--output",
            str(out),
        ]
    )
    second = args.func(args)
    assert second["import"]["accepted_rows"] == 3
    assert second["frames"][0]["observation_count"] == 3
    assert second["states"][0]["lon"] == pytest.approx(0.00015)
    assert second["states"][0]["evidence_count"] == 2
    assert second["states"][0]["excluded_count"] == 1
    assert second["anomalies"] == first["anomalies"]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["metadata"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["metadata"]["deduplicate"] is True
    assert report["states"][0]["used_observation_ids"] == ["same", "same#row-3"]
    assert report["states"][0]["excluded_observations"] == {
        "same#row-2": "repeat of same"
    }
    assert report["anomalies"][0]["observation_ids"] == ["same#row-2"]


def test_replay_key_respects_receiver_protocol_and_missing_digest() -> None:
    engine = RIDFusionEngine([ProtocolType.WIFI_BEACON], enable_dedup=True)
    rows = [
        RIDObservation(
            uas_id="A",
            source_digest=digest,
            receiver_id=rx,
            protocol=proto,
            lat_deg=0,
            lon_deg=0,
        )
        for digest, rx, proto in [
            ("d", "a", ProtocolType.WIFI_BEACON),
            ("d", "a", ProtocolType.WIFI_BEACON),
            ("d", "b", ProtocolType.WIFI_BEACON),
            ("d", "a", ProtocolType.BLE_ADVB),
            ("", "a", ProtocolType.WIFI_BEACON),
            ("", "a", ProtocolType.WIFI_BEACON),
        ]
    ]
    result = engine.process_observations(rows)
    assert len(result["groups"][0].observations) == 6
    assert len(result["states"][0].used_observation_ids) == 5
    baseline = fuse_group_simple_average(result["groups"][0], engine.config)
    assert baseline.used_observation_ids == result["states"][0].used_observation_ids
    assert [e.code for e in result["anomalies"]] == ["POSSIBLE_REPLAY"]
    engine.enable_dedup = False
    assert len(engine.ingest_batch(rows)[0].used_observation_ids) == 6


def test_invalid_json_field_types_do_not_become_measurements(tmp_path: Path) -> None:
    path = tmp_path / "input.json"
    row = dict(uas_id="A", protocol="BLE", timestamp_utc=0, lat_deg=0, lon_deg=0)
    path.write_text(
        json.dumps(
            [
                row,
                dict(row, lat_deg=True),
                dict(row, alt_m=10001),
                dict(row, uas_id=["A"]),
            ]
        )
    )
    result = load_observation_file(path)
    assert result.accepted_rows == 1
    assert [issue["row"] for issue in result.issues] == [2, 3, 4]


def test_no_measurements_do_not_imply_zero_uncertainty() -> None:
    args = build_parser().parse_args(
        ["fusion", "--protocols", "wifi", "--duration", "1", "--seed", "4"]
    )
    data = args.func(args)
    assert not data["states"]
    assert data["average_horizontal_std_m"] is None


def test_decimal_replay_frames_stay_on_boundaries() -> None:
    times = [1700000000.0, 1700000000.1, 1700000000.3, 1700000000.301]
    session = ReplaySession(
        [RIDObservation(source_timestamp_utc=t) for t in times], 0.1
    )
    assert [f.index for f in session.frames] == [0, 1, 3]
    assert len(session.frames[-1].observations) == 2


def test_export_labels_are_plain_text(tmp_path: Path) -> None:
    state = FusedState(track_key="=A1|B2", timestamp_utc=0)
    export_csv(tmp_path / "state.csv", [state])
    with (tmp_path / "state.csv").open(encoding="utf-8-sig") as stream:
        assert next(csv.DictReader(stream))["track_key"] == "'=A1|B2"
    export_markdown(tmp_path / "state.md", [state], {})
    assert "=A1&#124;B2" in (tmp_path / "state.md").read_text(encoding="utf-8")


def test_representative_selection_keeps_raw_tokens_and_crosses_date_line() -> None:
    samples = [
        SpatioTemporalToken(lon_deg=lon, rssi_dbm=rssi, protocol=proto)
        for lon, rssi, proto in [
            (179.9999, -50, ProtocolType.WIFI_BEACON),
            (-179.9999, -40, ProtocolType.BLE_ADVB),
            (179.99, -30, ProtocolType.NR_BROADCAST),
        ]
    ]
    (best,) = deduplicate_tokens(samples)
    assert best.protocol == ProtocolType.BLE_ADVB
    assert best.protocol_payload["dedup_outliers"] == ["NR_BROADCAST"]
    assert all(not row.protocol_payload for row in samples)
