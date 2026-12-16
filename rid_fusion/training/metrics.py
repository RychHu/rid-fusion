"""Local distance and error metrics used by tests and reports."""

from __future__ import annotations

from collections.abc import Iterable
import math
import numpy as np


def wrap_longitude(degrees: float) -> float:
    """Keep local differences precise and cross the antimeridian by the short arc."""
    if -180 <= degrees <= 180:
        return degrees
    return (degrees + 180) % 360 - 180


def horizontal_error_m(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    """Approximate local separation in metres using mean latitude."""
    mean_lat = math.radians((lat_a + lat_b) / 2.0)
    dy = (lat_b - lat_a) * 111_320.0
    dx = wrap_longitude(lon_b - lon_a) * 111_320.0 * max(math.cos(mean_lat), 1e-3)
    return math.hypot(dx, dy)


def rmse(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    return float(np.sqrt(np.mean(array * array))) if array.size else 0.0


def percentile(values: Iterable[float], q: float) -> float:
    array = np.asarray(list(values), dtype=float)
    return float(np.percentile(array, q)) if array.size else 0.0
