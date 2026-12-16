"""Top-level simulation, association, fusion and anomaly pipeline."""

from __future__ import annotations

import numpy as np
from .pipeline import process_observations, BatchResult
from .encoders import FusionEncoder
from .models import (
    FusionConfig,
    FusedState,
    ProtocolType,
    RIDObservation,
    SpatioTemporalToken,
)
from .signals import RIDSignalSimulator, generate_drone_trajectory


class RIDFusionEngine:
    """Deterministic research pipeline used by both Python and WPF clients."""

    def __init__(
        self,
        protocols: list[ProtocolType],
        d_model: int = 128,
        seed: int = 42,
        enable_dedup: bool = True,
    ) -> None:
        self.protocols = protocols
        self.seed = seed
        self.config = FusionConfig(
            d_model=d_model, seed=seed, enable_dedup=enable_dedup
        )
        self.simulator = RIDSignalSimulator(protocols, seed=seed)
        self.encoder = FusionEncoder(
            d_model=d_model, n_heads=self.config.n_heads, seed=seed
        )
        self.rng = np.random.default_rng(seed)

    @property
    def enable_dedup(self) -> bool:
        """Whether exact replayed records are excluded from physical weighting."""
        return self.config.enable_dedup

    @enable_dedup.setter
    def enable_dedup(self, enabled: bool) -> None:
        self.config.enable_dedup = enabled

    def run_on_trajectory(
        self,
        drone_id: str,
        start_lat: float,
        start_lon: float,
        start_alt: float,
        duration_s: float = 60.0,
        dt_s: float = 1.0,
        speed_ms: float = 8.0,
        heading_deg: float = 45.0,
        wind_speed_ms: float = 0.0,
        precipitation_mmh: float = 0.0,
        visibility_m: float = 10000.0,
    ) -> dict:
        """Simulate one track and return truth, evidence and fused states."""
        target = dict(
            drone_id=drone_id,
            start_lat=start_lat,
            start_lon=start_lon,
            start_alt=start_alt,
            speed_ms=speed_ms,
            heading_deg=heading_deg,
        )
        return self._simulate_targets(
            [target], duration_s, dt_s, wind_speed_ms, precipitation_mmh, visibility_m
        )

    def _process_tokens(
        self,
        all_tokens: list[SpatioTemporalToken],
        trajectory: list[dict],
        duration_s: float,
    ) -> dict:
        observations = [RIDObservation.from_token(token) for token in all_tokens]
        result = self.process_observations(observations)
        states: list[FusedState] = result["states"]

        # Keep the attention representation as an auxiliary feature. The
        # explainable physical state remains the primary output.
        end_times = {(s.track_key, s.timestamp_utc) for s in states}
        fused_tokens = self.encoder.fuse_tokens(
            t for t in all_tokens if (t.drone_id, t.timestamp_utc) in end_times
        )
        by_key = {(t.drone_id, t.timestamp_utc): t.embedding for t in fused_tokens}
        for state in states:
            state.semantic_embedding = by_key[(state.track_key, state.timestamp_utc)]

        protocol_distribution: dict[str, int] = {}
        for observation in observations:
            name = observation.protocol.value
            protocol_distribution[name] = protocol_distribution.get(name, 0) + 1
        stats = {
            "total_raw_tokens": len(all_tokens),
            "total_fused_tokens": len(fused_tokens),
            "protocol_distribution": protocol_distribution,
            "dedup_enabled": self.enable_dedup,
            "trajectory_duration_s": duration_s,
            "trajectory_steps": len(trajectory),
            "received_observations": len(observations),
            "parsed_observations": len(observations),
            "rejected_observations": 0,
            "associated_groups": len(result["groups"]),
            "used_observations": sum(
                len(state.used_observation_ids) for state in states
            ),
            "excluded_observations": sum(
                len(state.excluded_observations) for state in states
            ),
            "fused_states": len(states),
            "config_digest": self.config.digest,
            "target_count": len({state.track_key for state in states}),
        }
        return {
            "raw_tokens": all_tokens,
            "observations": observations,
            "groups": result["groups"],
            "states": states,
            "fused_tokens": fused_tokens,
            "trajectory": trajectory,
            "anomalies": result["anomalies"],
            "stats": stats,
        }

    def ingest_batch(self, observations: list[RIDObservation]) -> list[FusedState]:
        """Return only physical states for a batch of decoded observations."""
        return self.process_observations(observations)["states"]

    def process_observations(self, observations: list[RIDObservation]) -> BatchResult:
        """Keep groups and anomaly events alongside the physical estimates."""
        return process_observations(observations, self.config)

    def run_multi_target(
        self,
        targets: list[dict],
        duration_s: float = 60.0,
        dt_s: float = 1.0,
        wind_speed_ms: float = 0.0,
        precipitation_mmh: float = 0.0,
        visibility_m: float = 10000.0,
    ) -> dict:
        """Simulate multiple tracks and associate their observations together."""
        result = self._simulate_targets(
            targets, duration_s, dt_s, wind_speed_ms, precipitation_mmh, visibility_m
        )
        result["targets"] = targets
        return result

    def _simulate_targets(
        self,
        targets: list[dict],
        duration_s: float,
        dt_s: float,
        wind_speed_ms: float,
        precipitation_mmh: float,
        visibility_m: float,
    ) -> dict:
        trajectory: list[dict] = []
        tokens: list[SpatioTemporalToken] = []
        for target in targets:
            points = generate_drone_trajectory(
                target["drone_id"],
                target["start_lat"],
                target["start_lon"],
                target["start_alt"],
                duration_s,
                dt_s,
                target.get("speed_ms", 8.0),
                target.get("heading_deg", 45.0),
                self.rng,
            )
            trajectory.extend(points)
            for point in points:
                tokens.extend(
                    self.simulator.observe(
                        **point,
                        wind_speed_ms=wind_speed_ms,
                        precipitation_mmh=precipitation_mmh,
                        visibility_m=visibility_m,
                    )
                )
        return self._process_tokens(tokens, trajectory, duration_s)


def compare_single_vs_fused(
    engine: RIDFusionEngine,
    drone_id: str = "DJI-2024-A17F",
    start_lat: float = 30.5728,
    start_lon: float = 104.0668,
    start_alt: float = 100.0,
    duration_s: float = 30.0,
) -> dict:
    result = engine.run_on_trajectory(
        drone_id, start_lat, start_lon, start_alt, duration_s
    )
    counts = {
        protocol.value.lower(): sum(
            1 for token in result["raw_tokens"] if token.protocol == protocol
        )
        for protocol in engine.protocols
    }
    enriched = sum(
        1 for token in result["fused_tokens"] if len(token.source_protocols) >= 2
    )
    return {
        "single_protocol": counts,
        "fused_total": len(result["fused_tokens"]),
        "fused_enriched": enriched,
        "enrichment_ratio": enriched / max(len(result["fused_tokens"]), 1),
        "trajectory": result["trajectory"],
        "fused_tokens": result["fused_tokens"],
    }
