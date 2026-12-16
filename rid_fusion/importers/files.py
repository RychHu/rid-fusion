"""CSV, JSON and JSONL import with field aliases and row-level issues."""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import io
import hashlib
import json
import math
from pathlib import Path
from ..models import ProtocolType, RIDObservation


PROTOCOL_ALIASES = {
    "WIFI": ProtocolType.WIFI_BEACON,
    "WIFI_BEACON": ProtocolType.WIFI_BEACON,
    "BLE": ProtocolType.BLE_ADVB,
    "BLE_ADVB": ProtocolType.BLE_ADVB,
    "NR": ProtocolType.NR_BROADCAST,
    "NR_BROADCAST": ProtocolType.NR_BROADCAST,
    "LORA": ProtocolType.LORAWAN,
    "LORAWAN": ProtocolType.LORAWAN,
    "ADS_B": ProtocolType.ADS_B,
    "ADS-B": ProtocolType.ADS_B,
}


@dataclass
class ImportResult:
    path: str
    observations: list[RIDObservation] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)
    total_rows: int = 0
    sha256: str = ""

    @property
    def accepted_rows(self) -> int:
        return len(self.observations)

    @property
    def rejected_rows(self) -> int:
        return self.total_rows - self.accepted_rows

    def summary(self) -> dict:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "total_rows": self.total_rows,
            "accepted_rows": self.accepted_rows,
            "rejected_rows": self.rejected_rows,
            "target_count": len({o.uas_id for o in self.observations}),
            "protocol_distribution": _counts(
                o.protocol.value for o in self.observations
            ),
            "time_start": min(
                (o.source_timestamp_utc for o in self.observations), default=None
            ),
            "time_end": max(
                (o.source_timestamp_utc for o in self.observations), default=None
            ),
            "issues": self.issues,
        }


def _counts(values) -> dict:
    result: dict[str, int] = {}
    for value in values:
        result[value] = result.get(value, 0) + 1
    return result


def _optional_float(value: object) -> float | None:
    if value is None or str(value).strip().lower() in {"", "none", "null", "nan"}:
        return None
    if isinstance(value, bool):
        raise ValueError("numeric fields cannot be booleans")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("numeric fields must be finite")
    return number


def _first(row: dict, *names):
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    return None


def _row_to_observation(
    row: dict, row_number: int, source_digest: str
) -> RIDObservation:
    identity = _first(row, "uas_id", "drone_id", "target_id")
    if isinstance(identity, (dict, list, bool)):
        raise ValueError("invalid target ID")
    uas_id = str(identity).strip() if identity is not None else ""
    if not uas_id or len(uas_id) > 64:
        raise ValueError("uas_id/drone_id must contain 1-64 characters")
    protocol_text = (
        str(_first(row, "protocol", "protocol_type", "source") or "").strip().upper()
    )
    if protocol_text not in PROTOCOL_ALIASES:
        raise ValueError(f"unsupported protocol: {protocol_text or '<empty>'}")
    timestamp = _optional_float(
        _first(row, "timestamp_utc", "source_timestamp_utc", "timestamp")
    )
    lat = _optional_float(_first(row, "lat_deg", "lat", "latitude"))
    lon = _optional_float(_first(row, "lon_deg", "lon", "longitude"))
    if timestamp is None or lat is None or lon is None:
        raise ValueError("timestamp_utc, lat_deg and lon_deg are required")
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("latitude or longitude out of range")

    horizontal_variance = _optional_float(
        _first(row, "horizontal_variance_m2", "position_variance_m2")
    )
    vertical_variance = _optional_float(
        _first(row, "vertical_variance_m2", "altitude_variance_m2")
    )
    velocity_variance = _optional_float(_first(row, "velocity_variance_ms2"))
    for name, value in (
        ("horizontal_variance_m2", horizontal_variance),
        ("vertical_variance_m2", vertical_variance),
        ("velocity_variance_ms2", velocity_variance),
    ):
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive")

    canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256((source_digest + canonical).encode("utf-8")).hexdigest()
    receive_time = _optional_float(_first(row, "receive_timestamp_utc"))
    optional = dict(
        alt_m=_optional_float(_first(row, "alt_m", "alt", "altitude")),
        vx_ms=_optional_float(_first(row, "vx_ms")),
        vy_ms=_optional_float(_first(row, "vy_ms")),
        vz_ms=_optional_float(_first(row, "vz_ms")),
        rssi_dbm=_optional_float(_first(row, "rssi_dbm", "rssi")),
        snr_db=_optional_float(_first(row, "snr_db", "snr")),
    )
    if optional["alt_m"] is not None and not -500 <= optional["alt_m"] <= 10000:
        raise ValueError("alt_m outside [-500, 10000]")
    record_id = _first(row, "observation_id")
    if record_id is None:
        record_id = f"row-{row_number}-{digest[:12]}"
    if (
        not isinstance(record_id, (str, int))
        or isinstance(record_id, bool)
        or not 1 <= len(str(record_id).strip()) <= 128
    ):
        raise ValueError("invalid observation_id")
    return RIDObservation(
        observation_id=str(record_id).strip(),
        uas_id=uas_id,
        protocol=PROTOCOL_ALIASES[protocol_text],
        transport_type=str(_first(row, "transport_type") or protocol_text),
        receiver_id=str(_first(row, "receiver_id") or ""),
        source_timestamp_utc=timestamp,
        receive_timestamp_utc=timestamp if receive_time is None else receive_time,
        lat_deg=lat,
        lon_deg=lon,
        **optional,
        horizontal_variance_m2=horizontal_variance or 100.0,
        vertical_variance_m2=vertical_variance or 225.0,
        velocity_variance_ms2=velocity_variance or 4.0,
        valid_fields={name: value is not None for name, value in optional.items()},
        source_digest=digest,
        metadata={"row_number": row_number},
    )


def _read_rows(suffix: str, text: str) -> list[object]:
    if suffix == ".csv":
        return list(csv.DictReader(io.StringIO(text, newline="")))
    if suffix == ".jsonl":
        rows = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                rows.append(ValueError(f"invalid JSON: {exc.msg}"))
        return rows
    if suffix == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("observations", data.get("rows"))
        if not isinstance(data, list):
            raise ValueError("JSON must contain an observation array")
        return data
    raise ValueError("only CSV, JSON and JSONL files are supported")


def load_observation_file(path: str | Path) -> ImportResult:
    """Parse a file, recording rejected rows separately from valid evidence."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    content = source.read_bytes()
    file_digest = hashlib.sha256(content).hexdigest()
    rows = _read_rows(source.suffix.lower(), content.decode("utf-8-sig"))
    result = ImportResult(str(source), total_rows=len(rows), sha256=file_digest)
    seen_ids: set[str] = set()
    for number, row in enumerate(rows, start=1):
        try:
            if isinstance(row, ValueError):
                raise row
            if not isinstance(row, dict):
                raise ValueError("row is not an object")
            if None in row:
                raise ValueError("extra CSV fields")
            observation = _row_to_observation(row, number, file_digest)
            if observation.observation_id in seen_ids:
                # Keep repeated evidence addressable without hiding replay events.
                original = observation.observation_id
                observation.metadata["source_observation_id"] = original
                observation.observation_id = f"{original}#row-{number}"
                while observation.observation_id in seen_ids:
                    observation.observation_id += "#"
            seen_ids.add(observation.observation_id)
            result.observations.append(observation)
        except (ValueError, TypeError, OverflowError) as exc:
            result.issues.append({"row": number, "message": str(exc)})
    return result
