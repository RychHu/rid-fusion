"""
signals.py — Multi-protocol RID signal simulator.

Generates synthetic Remote ID signals for:
  - ASTM F3411 Wi-Fi Beacon (802.11)
  - Bluetooth 5.0 BLE Extended Advertising
  - 4G/5G NR Sidelink Broadcast

Each protocol has its own noise profile, detection probability,
field availability, and error characteristics — mirroring real-world
deployment heterogeneity.
"""

from __future__ import annotations
import logging
import math
import numpy as np
from typing import Optional
from .training.metrics import wrap_longitude
from rid_fusion.models import SpatioTemporalToken, ProtocolType

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# Protocol-specific noise profiles
# ═══════════════════════════════════════════════════════════

PROTOCOL_PROFILES = {
    ProtocolType.WIFI_BEACON: {
        "range_m": 1000,
        "pos_error_std_m": 3.0,  # GPS-level accuracy
        "alt_error_std_m": 5.0,
        "vel_error_std_ms": 0.3,
        "rssi_range_dbm": (-70, -30),
        "snr_range_db": (10, 30),
        "detection_prob": 0.92,
        "has_drone_id": True,
        "has_altitude": True,
        "has_velocity": True,
        "fields_available": ["drone_id", "lat", "lon", "alt", "vx", "vy", "vz", "rssi"],
    },
    ProtocolType.BLE_ADVB: {
        "range_m": 300,
        "pos_error_std_m": 5.0,  # BLE positioning less accurate
        "alt_error_std_m": 8.0,
        "vel_error_std_ms": 0.5,
        "rssi_range_dbm": (-85, -45),
        "snr_range_db": (5, 20),
        "detection_prob": 0.85,  # BLE more likely to miss
        "has_drone_id": True,
        "has_altitude": True,
        "has_velocity": False,  # BLE ADVB typically no velocity
        "fields_available": ["drone_id", "lat", "lon", "alt", "rssi"],
    },
    ProtocolType.NR_BROADCAST: {
        "range_m": 3000,
        "pos_error_std_m": 2.0,  # 5G positioning very accurate
        "alt_error_std_m": 3.0,
        "vel_error_std_ms": 0.2,
        "rssi_range_dbm": (-90, -50),
        "snr_range_db": (8, 25),
        "detection_prob": 0.95,
        "has_drone_id": True,
        "has_altitude": True,
        "has_velocity": True,
        "fields_available": [
            "drone_id",
            "lat",
            "lon",
            "alt",
            "vx",
            "vy",
            "vz",
            "rssi",
            "snr",
        ],
    },
    ProtocolType.LORAWAN: {
        "range_m": 5000,
        "pos_error_std_m": 20.0,  # LoRaWAN TDOA coarse
        "alt_error_std_m": 25.0,
        "vel_error_std_ms": 1.0,
        "rssi_range_dbm": (-120, -80),
        "snr_range_db": (-10, 10),
        "detection_prob": 0.70,
        "has_drone_id": True,
        "has_altitude": False,
        "has_velocity": False,
        "fields_available": ["drone_id", "lat", "lon", "rssi"],
    },
}


# ═══════════════════════════════════════════════════════════
# Signal generator
# ═══════════════════════════════════════════════════════════


class RIDSignalSimulator:
    """
    Generates synthetic RID tokens for a drone flying a given trajectory.

    Each call to .observe() produces one token per active protocol,
    with protocol-specific noise and detection failures.
    """

    def __init__(
        self,
        protocols: list[ProtocolType],
        seed: int = 42,
    ):
        self.protocols = protocols
        self.rng = np.random.default_rng(seed)

    def observe(
        self,
        drone_id: str,
        timestamp_utc: float,
        lat_deg: float,
        lon_deg: float,
        alt_m: float,
        vx_ms: float = 0.0,
        vy_ms: float = 0.0,
        vz_ms: float = 0.0,
        geosot_grid: str = "",
        wind_speed_ms: float = 0.0,
        precipitation_mmh: float = 0.0,
        visibility_m: float = 10000.0,
    ) -> list[SpatioTemporalToken]:
        """
        Generate tokens for all active protocols at one timestep.

        Returns:
            list of SpatioTemporalToken (one per protocol that detected the drone)
        """
        tokens: list[SpatioTemporalToken] = []

        for proto in self.protocols:
            profile = PROTOCOL_PROFILES[proto]

            # Detection check
            if self.rng.random() > profile["detection_prob"]:
                logger.debug(
                    "Missed detection: drone=%s protocol=%s ts=%.1f",
                    drone_id,
                    proto.value,
                    timestamp_utc,
                )
                continue  # missed detection

            token = SpatioTemporalToken(
                drone_id=drone_id,
                protocol=proto,
                timestamp_utc=timestamp_utc,
            )

            # Apply protocol-specific noise
            # Latitude: 1° ≈ 111,320 m (nearly constant)
            # Longitude: 1° ≈ 111,320 m × cos(latitude) — correction is essential
            #            at mid-to-high latitudes (error reaches ~29% at 45°N)
            cos_lat = math.cos(math.radians(lat_deg))
            lon_m_per_deg = 111320.0 * max(cos_lat, 1e-3)

            if "lat" in profile["fields_available"]:
                token.lat_deg = lat_deg + self.rng.normal(
                    0, profile["pos_error_std_m"] / 111320
                )
                token.lat_error_m = profile["pos_error_std_m"]
            if "lon" in profile["fields_available"]:
                token.lon_deg = lon_deg + self.rng.normal(
                    0, profile["pos_error_std_m"] / lon_m_per_deg
                )
                token.lon_error_m = profile["pos_error_std_m"]
            if "alt" in profile["fields_available"]:
                token.alt_m = alt_m + self.rng.normal(0, profile["alt_error_std_m"])
                token.alt_error_m = profile["alt_error_std_m"]
            if "vx" in profile["fields_available"]:
                token.vx_ms = vx_ms + self.rng.normal(0, profile["vel_error_std_ms"])
            if "vy" in profile["fields_available"]:
                token.vy_ms = vy_ms + self.rng.normal(0, profile["vel_error_std_ms"])
            if "vz" in profile["fields_available"]:
                token.vz_ms = vz_ms + self.rng.normal(0, profile["vel_error_std_ms"])

            token.lat_deg = max(-90.0, min(90.0, token.lat_deg))
            token.lon_deg = wrap_longitude(token.lon_deg)
            # Sample signal quality from the protocol profile.
            rssi_base = self.rng.uniform(*profile["rssi_range_dbm"])
            token.rssi_dbm = rssi_base
            token.snr_db = self.rng.uniform(*profile["snr_range_db"])

            # Context
            token.geosot_grid = geosot_grid
            token.wind_speed_ms = wind_speed_ms
            token.precipitation_mmh = precipitation_mmh
            token.visibility_m = visibility_m

            # Protocol-specific payload
            token.protocol_payload = {
                "protocol": proto.value,
                "profile": profile,
                "vel_error_std_ms": profile["vel_error_std_ms"],
            }
            token.field_validity = {
                "lat": "lat" in profile["fields_available"],
                "lon": "lon" in profile["fields_available"],
                "alt": "alt" in profile["fields_available"],
                "vx": "vx" in profile["fields_available"],
                "vy": "vy" in profile["fields_available"],
                "vz": "vz" in profile["fields_available"],
                "rssi": "rssi" in profile["fields_available"],
                "snr": "snr" in profile["fields_available"],
            }
            token.receiver_id = f"SIM-{proto.value}"

            tokens.append(token)

        return tokens


def generate_drone_trajectory(
    drone_id: str,
    start_lat: float,
    start_lon: float,
    start_alt: float,
    duration_s: float = 120.0,
    dt_s: float = 1.0,
    speed_ms: float = 8.0,
    heading_deg: float = 45.0,
    rng: Optional[np.random.Generator] = None,
) -> list[dict]:
    """
    Sample [0, duration_s) with a heading measured clockwise from north.
    The local x axis points east and the y axis north. Distances use the
    starting latitude as a local scale factor.
    Returns a list of dicts with lat, lon, alt, vx, vy, vz at each timestep.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    if (
        not math.isfinite(duration_s)
        or duration_s <= 0
        or not math.isfinite(dt_s)
        or dt_s <= 0
    ):
        raise ValueError("duration_s and dt_s must be finite and positive")
    if not -90 <= start_lat <= 90 or not -180 <= start_lon <= 180:
        raise ValueError("invalid starting latitude or longitude")
    if (
        not all(math.isfinite(v) for v in (speed_ms, heading_deg, start_alt))
        or speed_ms < 0
    ):
        raise ValueError("invalid speed, heading or altitude")
    heading_rad = math.radians(heading_deg)
    vx = speed_ms * math.sin(heading_rad)
    vy = speed_ms * math.cos(heading_rad)

    steps = math.ceil(duration_s / dt_s)
    lon_m_per_deg = 111320.0 * max(math.cos(math.radians(start_lat)), 1e-3)
    points = []

    for i in range(steps):
        t = i * dt_s
        if t >= duration_s:
            break
        latitude = start_lat + vy * t / 111320
        if not -90 <= latitude <= 90:
            raise ValueError("local trajectory crosses a pole")

        # Random perturbation
        delta_lat = rng.normal(0, 0.5) / 111320  # ~0.5 m jitter
        delta_lon = rng.normal(0, 0.5) / lon_m_per_deg
        delta_alt = rng.normal(0, 1.0)

        points.append(
            {
                "drone_id": drone_id,
                "timestamp_utc": t,
                "lat_deg": max(-90.0, min(90.0, latitude + delta_lat)),
                "lon_deg": wrap_longitude(
                    start_lon + vx * t / lon_m_per_deg + delta_lon
                ),
                "alt_m": start_alt + delta_alt,
                "vx_ms": vx + rng.normal(0, 0.1),
                "vy_ms": vy + rng.normal(0, 0.1),
                "vz_ms": rng.normal(0, 0.05),
            }
        )

    return points


def generate_complex_trajectory(
    drone_id: str,
    waypoints: list[dict],
    dt_s: float = 1.0,
    hover_duration_s: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> list[dict]:
    """
    Generate a multi-segment trajectory with turns, hover, and variable speed.

    Unlike ``generate_drone_trajectory`` which produces a single straight line,
    this function stitches together multiple waypoints, supporting realistic
    drone flight patterns: take-off, cruise, loiter (hover), and descent.

    Each waypoint dict may contain:
        ``lat``, ``lon``, ``alt`` — target position (required)
        ``speed_ms`` — cruise speed between this and the next waypoint
        ``hover_s`` — hover duration at this waypoint before moving on

    Args:
        drone_id:        identifier for the drone
        waypoints:       list of dicts with 'lat', 'lon', 'alt' and optional
                         'speed_ms' (default 8.0), 'hover_s' (default 0)
        dt_s:            time step in seconds
        hover_duration_s: global hover at every waypoint if not overridden
        rng:             NumPy random generator for perturbation

    Returns:
        list of dicts with lat, lon, alt, vx, vy, vz at each timestep
    """
    if rng is None:
        rng = np.random.default_rng(42)
    if len(waypoints) < 2:
        raise ValueError("At least 2 waypoints are required for a trajectory")

    if not math.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and positive")

    points: list[dict] = []
    elapsed = 0.0

    def sample(
        t: float,
        lat: float,
        lon: float,
        alt: float,
        vx: float = 0,
        vy: float = 0,
        vz: float = 0,
    ) -> None:
        """Add one noisy sample with velocity in east, north and up order."""
        moving = bool(vx or vy or vz)
        jitter = 0.5 if moving else 0.3
        scale = 111320.0 * max(math.cos(math.radians(lat)), 1e-3)
        points.append(
            {
                "drone_id": drone_id,
                "timestamp_utc": t,
                "lat_deg": max(
                    -90.0, min(90.0, lat + rng.normal(0, jitter) / 111320.0)
                ),
                "lon_deg": wrap_longitude(lon + rng.normal(0, jitter) / scale),
                "alt_m": alt + rng.normal(0, 1.0 if moving else 0.3),
                "vx_ms": vx + rng.normal(0, 0.1 if moving else 0.05),
                "vy_ms": vy + rng.normal(0, 0.1 if moving else 0.05),
                "vz_ms": vz + rng.normal(0, 0.05),
            }
        )

    # Each segment owns its start. The next segment supplies the boundary
    # sample, including transitions into and out of a hover.
    for i, start in enumerate(waypoints):
        lat, lon, alt = start["lat"], start["lon"], start["alt"]
        hover = start.get("hover_s", hover_duration_s)
        if not math.isfinite(hover) or hover < 0:
            raise ValueError("hover_s must be finite and nonnegative")
        for step in range(math.ceil(hover / dt_s)):
            if step * dt_s < hover:
                sample(elapsed + step * dt_s, lat, lon, alt)
        elapsed += hover
        if i == len(waypoints) - 1:
            sample(elapsed, lat, lon, alt)
            break
        end = waypoints[i + 1]
        speed = start.get("speed_ms", 8.0)
        dlat = end["lat"] - lat
        dlon = wrap_longitude(end["lon"] - lon)
        dz = end["alt"] - alt
        dx = dlon * 111320.0 * max(math.cos(math.radians(lat + dlat / 2)), 1e-3)
        dy = dlat * 111320.0
        distance = math.hypot(dx, dy, dz)
        if distance < 1e-3:
            continue
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("speed_ms must be finite and positive for travel")
        duration = distance / speed
        for step in range(math.ceil(duration / dt_s)):
            offset = step * dt_s
            if offset >= duration:
                break
            f = offset / duration
            sample(
                elapsed + offset,
                lat + f * dlat,
                lon + f * dlon,
                alt + f * dz,
                dx / duration,
                dy / duration,
                dz / duration,
            )
        elapsed += duration
    return points
