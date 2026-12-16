"""Comparison baselines and truth-based evaluation."""

from __future__ import annotations

from statistics import mean
from .classical_fusion import fuse_group_covariance_weighted
from .models import FusionConfig, FusedState, ObservationGroup
from .training.metrics import horizontal_error_m, rmse, wrap_longitude


def fuse_group_simple_average(
    group: ObservationGroup, config: FusionConfig | None = None
) -> FusedState:
    """Average each component over observations that supply it."""
    config = config or FusionConfig()
    observations, excluded = group.fusion_inputs(config)

    def average(name: str) -> float | None:
        values = [
            getattr(o, name) for o in observations if getattr(o, name) is not None
        ]
        if name == "lon_deg" and values and max(values) - min(values) > 180:
            origin = values[0]
            return wrap_longitude(
                origin + mean(wrap_longitude(v - origin) for v in values)
            )
        return mean(values) if values else None

    return FusedState(
        track_key=group.track_key,
        excluded_observations=excluded,
        timestamp_utc=group.window_end_utc,
        lat_deg=average("lat_deg"),
        lon_deg=average("lon_deg"),
        alt_m=average("alt_m"),
        vx_ms=average("vx_ms"),
        vy_ms=average("vy_ms"),
        vz_ms=average("vz_ms"),
        used_observation_ids=[o.observation_id for o in observations],
        source_protocols=sorted(
            {o.protocol for o in observations}, key=lambda p: p.value
        ),
        identity_conflict=group.identity_conflict,
        algorithm_version="simple-average/v1",
        config_digest=config.digest,
    )


def fuse_group_best_source(
    group: ObservationGroup, config: FusionConfig | None = None
) -> FusedState:
    """Choose the lowest reported horizontal variance, breaking ties by order."""
    config = config or FusionConfig()
    observations, excluded = group.fusion_inputs(config)
    observation = min(
        observations,
        key=lambda o: o.horizontal_variance_m2
        if o.horizontal_variance_m2 is not None
        else float("inf"),
    )
    return FusedState(
        track_key=group.track_key,
        excluded_observations=excluded,
        timestamp_utc=group.window_end_utc,
        lat_deg=observation.lat_deg,
        lon_deg=observation.lon_deg,
        alt_m=observation.alt_m,
        vx_ms=observation.vx_ms,
        vy_ms=observation.vy_ms,
        vz_ms=observation.vz_ms,
        used_observation_ids=[observation.observation_id],
        source_protocols=[observation.protocol],
        identity_conflict=group.identity_conflict,
        algorithm_version="best-source/v1",
        config_digest=config.digest,
    )


def compare_algorithms(
    groups: list[ObservationGroup],
    truth: list[dict] | None = None,
    config: FusionConfig | None = None,
) -> dict:
    """Score each method against the nearest timestamp of the same target."""
    config = config or FusionConfig()
    algorithms = {
        "best_single_source": fuse_group_best_source,
        "simple_average": fuse_group_simple_average,
        "covariance_weighted": fuse_group_covariance_weighted,
    }
    # Simulations share exact timestamps. Preserve first-match and nearest
    # semantics for duplicate samples and external asynchronous trajectories.
    by_track: dict[str, list[dict]] = {}
    exact: dict[tuple[str, float], dict] = {}
    for sample in truth or []:
        track = sample.get("drone_id")
        if track is not None:
            by_track.setdefault(track, []).append(sample)
            exact.setdefault((track, float(sample["timestamp_utc"])), sample)
    results = {}
    for name, function in algorithms.items():
        states = [function(group, config) for group in groups]
        errors = []
        for state in states:
            candidates = by_track.get(state.track_key)
            if state.lat_deg is None or state.lon_deg is None or not candidates:
                continue
            point = exact.get((state.track_key, state.timestamp_utc)) or min(
                candidates,
                key=lambda p: abs(float(p["timestamp_utc"]) - state.timestamp_utc),
            )
            errors.append(
                horizontal_error_m(
                    state.lat_deg, state.lon_deg, point["lat_deg"], point["lon_deg"]
                )
            )
        results[name] = {
            "horizontal_rmse_m": rmse(errors) if errors else None,
            "sample_count": len(errors),
            "state_count": len(states),
        }
    return results
