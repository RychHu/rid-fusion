"""Contracts for reproducibility, input validation and evaluation."""

import json
from pathlib import Path

import pytest

from rid_fusion.association import associate_observations
from rid_fusion.comparison import compare_algorithms
from rid_fusion.importers import load_observation_file
from rid_fusion.meta_learner import simulate_meta_learning_demo
from rid_fusion.models import RIDObservation


def test_timestamp_ties_preserve_input_order() -> None:
    rows = [RIDObservation(observation_id=i) for i in ("z", "a")]
    assert associate_observations(rows)[0].observations == rows


def test_import_isolates_infinite_values(tmp_path: Path) -> None:
    path = tmp_path / "rows.json"
    row = dict(uas_id="A", protocol="BLE", timestamp_utc=0, lat_deg=0, lon_deg=0)
    path.write_text(
        json.dumps([row, dict(row, timestamp_utc="inf"), dict(row, alt_m="-inf")])
    )
    result = load_observation_file(path)
    assert result.accepted_rows == 1
    assert [issue["row"] for issue in result.issues] == [2, 3]


@pytest.mark.parametrize("time", [0, 0.1])
def test_comparison_matches_target_and_nearest_time(time: float) -> None:
    groups = associate_observations([RIDObservation(uas_id="A", lat_deg=0, lon_deg=0)])
    sample = dict(drone_id="A", timestamp_utc=time, lat_deg=0, lon_deg=0)
    truth = [
        dict(sample, drone_id="B", lat_deg=1),
        dict(sample, timestamp_utc=1, lat_deg=2),
        sample,
        dict(sample, lat_deg=3),
    ]
    for score in compare_algorithms(groups, truth).values():
        assert score["sample_count"] == 1
        assert score["horizontal_rmse_m"] == 0


def test_adaptation_is_seeded_and_uses_pre_adaptation_baseline() -> None:
    result = simulate_meta_learning_demo(42)
    assert result == simulate_meta_learning_demo(42)
    assert (
        result["n_query_samples"] + result["n_adaptation_shots"]
        <= result["n_target_tokens"]
    )
    assert result["improvement_factor"] == pytest.approx(
        result["unadapted_query_loss"] / result["adapted_loss"]
    )
