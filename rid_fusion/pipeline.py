"""Physical fusion for decoded observations, independent of the simulator and encoder."""

from __future__ import annotations
from typing import TypedDict
from .anomaly import AnomalyEvent, detect_anomalies
from .association import associate_observations
from .classical_fusion import fuse_group_covariance_weighted
from .models import FusedState, FusionConfig, ObservationGroup, RIDObservation


class BatchResult(TypedDict):
    """Aligned groups and states plus batch-level events."""

    groups: list[ObservationGroup]
    states: list[FusedState]
    anomalies: list[AnomalyEvent]


def process_observations(
    observations: list[RIDObservation], config: FusionConfig | None = None
) -> BatchResult:
    """Fuse a batch without generating synthetic data or running attention."""
    config = config or FusionConfig()
    groups = associate_observations(observations, config)
    states = [fuse_group_covariance_weighted(group, config) for group in groups]
    anomalies = detect_anomalies(observations, groups)
    by_target: dict[str, int] = {}
    for event in anomalies:
        by_target[event.target_id] = by_target.get(event.target_id, 0) + 1
    for state in states:
        state.anomaly_score = float(by_target.get(state.track_key, 0))
    return {"groups": groups, "states": states, "anomalies": anomalies}
