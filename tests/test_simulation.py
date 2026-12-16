"""Geometry, time and source isolation for simulated experiments."""

import numpy as np
import pytest

from rid_fusion.encoders import FusionEncoder, MultiHeadCrossAttention
from rid_fusion.fusion import RIDFusionEngine
from rid_fusion.models import ProtocolType, SpatioTemporalToken
from rid_fusion.signals import generate_complex_trajectory, generate_drone_trajectory


@pytest.mark.parametrize(
    "heading,east,north", [(0, 0, 90), (90, 90, 0), (180, 0, -90), (270, -90, 0)]
)
def test_heading_matches_east_north_velocity(heading, east, north):
    path = generate_drone_trajectory("A", 0, 0, 50, 10, 1, 10, heading)
    for coordinate, velocity, distance in [
        ("lon_deg", "vx_ms", east),
        ("lat_deg", "vy_ms", north),
    ]:
        observed = 111320 * (path[-1][coordinate] - path[0][coordinate])
        assert observed == pytest.approx(distance, abs=2)
        assert path[0][velocity] * 9 == pytest.approx(distance, abs=2)


def test_sampling_starts_at_zero_and_stops_before_duration():
    points = generate_drone_trajectory("A", 0, 0, 0, 1, 0.3)
    assert [p["timestamp_utc"] for p in points] == pytest.approx([0, 0.3, 0.6, 0.9])
    assert len(generate_drone_trajectory("A", 0, 0, 0, 1, 3)) == 1
    assert len(generate_drone_trajectory("A", 0, 0, 0, 0.3, 0.1)) == 3
    with pytest.raises(ValueError):
        generate_drone_trajectory("A", 0, 0, 0, 10, 0)


def test_waypoints_follow_short_arc_and_departure_speed():
    path = generate_complex_trajectory(
        "A",
        [
            dict(lat=0, lon=179.9999, alt=0, speed_ms=10, hover_s=0.5),
            dict(lat=0, lon=-179.9999, alt=0, speed_ms=2, hover_s=0),
        ],
    )
    assert path[0]["vx_ms"] == pytest.approx(0, abs=0.2)
    assert path[1]["vx_ms"] == pytest.approx(10, abs=0.4)
    assert path[-1]["timestamp_utc"] == pytest.approx(0.5 + 22.264 / 10)
    assert all(179.999 < abs(p["lon_deg"]) <= 180 for p in path)
    assert all(0 < dt <= 1.000001 for dt in np.diff([p["timestamp_utc"] for p in path]))


def test_group_attention_uses_distinct_keys_per_head():
    attention = MultiHeadCrossAttention(d_model=4, n_heads=2)
    attention.W_q = attention.W_k = attention.W_v = attention.W_o = np.eye(4)
    query = np.array([1.0, 0.0, 0.0, 1.0])
    keys = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    weight = 1 / (1 + np.exp(-1 / np.sqrt(2)))
    actual = attention.forward(query, keys, keys)
    np.testing.assert_allclose(actual, [[weight, 1 - weight, 1 - weight, weight]])
    np.testing.assert_allclose(
        attention.forward(query, keys, keys, mask=np.array([0.0, -np.inf])), keys[:1]
    )
    with pytest.raises(ValueError):
        MultiHeadCrossAttention(5, 2)


def test_direct_encoder_keeps_simultaneous_targets_separate():
    encoder = FusionEncoder(d_model=16)
    a = SpatioTemporalToken(drone_id="A")
    b = SpatioTemporalToken(drone_id="B", protocol=ProtocolType.BLE_ADVB)
    mixed = encoder.fuse([a], [b], [])
    assert mixed == encoder.fuse([a], [], []) + encoder.fuse([], [b], [])


def test_lora_only_produces_semantic_and_physical_results():
    engine = RIDFusionEngine([ProtocolType.LORAWAN], seed=0)
    result = engine.run_on_trajectory("L", 0, 179.99999, 50, 10, 1, 20, 90)
    assert result["states"]
    assert all(-180 <= p["lon_deg"] <= 180 for p in result["trajectory"])
    assert (
        len(result["states"])
        == len(result["fused_tokens"])
        == result["stats"]["total_fused_tokens"]
    )
    for state, token in zip(result["states"], result["fused_tokens"]):
        assert state.semantic_embedding == token.embedding
        assert token.source_protocols == [ProtocolType.LORAWAN]
        assert state.alt_m is None
