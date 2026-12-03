"""Telemetry record model, validation and a deterministic patrol simulator."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, asdict
from datetime import timedelta
from typing import Optional, Sequence

from config import FLYING_STATUSES, ZONE_COORDS
from src.utils.timeutils import iso, parse_ts

VALID_STATUSES = ("docked", "takeoff", "patrolling", "hovering", "transit", "returning_to_dock", "landed")


class TelemetryValidationError(ValueError):
    pass


@dataclass
class TelemetryRecord:
    drone_id: str
    timestamp: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    altitude_m: Optional[float] = None
    battery_pct: Optional[float] = None
    status: str = "patrolling"
    speed_mps: float = 0.0
    signal_ok: bool = True
    source: str = "simulated"
    frame_id: Optional[str] = None

    def __post_init__(self):
        if not self.drone_id:
            raise TelemetryValidationError("drone_id is required")
        try:
            self.timestamp = iso(self.timestamp)
        except ValueError as e:
            raise TelemetryValidationError(str(e)) from e
        for f in ("latitude", "longitude", "altitude_m", "battery_pct", "speed_mps"):
            v = getattr(self, f)
            if v is not None:
                try:
                    setattr(self, f, float(v))
                except (TypeError, ValueError) as e:
                    raise TelemetryValidationError(f"{f} must be numeric, got {v!r}") from e

    def anomalies(self) -> list[str]:
        """Human-readable data-quality problems (does not raise)."""
        out = []
        if self.battery_pct is None: out.append("battery missing")
        elif not 0 <= self.battery_pct <= 100: out.append(f"battery out of range ({self.battery_pct})")
        if self.altitude_m is None: out.append("altitude missing")
        elif self.altitude_m < 0: out.append(f"negative altitude ({self.altitude_m})")
        if self.latitude is None or self.longitude is None: out.append("position missing")
        elif not (-90 <= self.latitude <= 90 and -180 <= self.longitude <= 180): out.append("position out of range")
        if self.status not in VALID_STATUSES: out.append(f"unknown status '{self.status}'")
        if not self.signal_ok: out.append("signal degraded")
        return out

    def to_dict(self) -> dict:
        return asdict(self)


def anomalies_for_row(row: dict) -> list[str]:
    try:
        return TelemetryRecord(**{k: row.get(k) for k in (
            "drone_id", "timestamp", "latitude", "longitude", "altitude_m", "battery_pct", "status",
            "speed_mps")}, signal_ok=bool(row.get("signal_ok", 1))).anomalies()
    except TelemetryValidationError as e:
        return [str(e)]


def simulate_patrol(drone_id: str, start: str, duration_s: int, interval_s: int,
                    zone_schedule: Sequence[tuple[int, str]], battery_start: float, battery_end: float,
                    altitude_m: float = 30.0, altitude_spikes: Sequence[tuple[int, int, float]] = (),
                    gaps: Sequence[tuple[int, int]] = (), seed: int = 7,
                    end_docked: bool = True) -> list[TelemetryRecord]:
    """Deterministic simulated telemetry.

    zone_schedule: [(offset_seconds, zone_name)] - drone hovers near that zone from that offset on.
    altitude_spikes: [(from_s, to_s, altitude)] overrides altitude in a window.
    gaps: [(from_s, to_s)] windows where NO telemetry is emitted (simulated link loss).
    """
    rng = random.Random(seed)
    t0 = parse_ts(start)
    sched = sorted(zone_schedule)
    out: list[TelemetryRecord] = []
    for off in range(0, duration_s + 1, interval_s):
        if any(a <= off <= b for a, b in gaps):
            continue
        zone = [z for o, z in sched if o <= off][-1] if any(o <= off for o, _ in sched) else sched[0][1]
        lat0, lon0 = ZONE_COORDS[zone]
        frac = off / max(duration_s, 1)
        batt = battery_start + (battery_end - battery_start) * frac
        alt = altitude_m + rng.uniform(-1.5, 1.5)
        for a, b, v in altitude_spikes:
            if a <= off <= b:
                alt = v + rng.uniform(-1, 1)
        status = "returning_to_dock" if batt <= 15 else "patrolling"
        out.append(TelemetryRecord(
            drone_id=drone_id, timestamp=(t0 + timedelta(seconds=off)).strftime("%Y-%m-%dT%H:%M:%S"),
            latitude=round(lat0 + rng.uniform(-0.00002, 0.00002), 6),
            longitude=round(lon0 + rng.uniform(-0.00002, 0.00002), 6),
            altitude_m=round(alt, 1), battery_pct=round(batt, 1), status=status,
            speed_mps=round(abs(rng.gauss(1.2, 0.3)), 2), signal_ok=True, source="simulated"))
    if end_docked and out:   # session ends with the drone back on its dock
        last = out[-1]
        out.append(TelemetryRecord(
            drone_id=drone_id, timestamp=(parse_ts(last.timestamp) + timedelta(seconds=interval_s)).strftime("%Y-%m-%dT%H:%M:%S"),
            latitude=last.latitude, longitude=last.longitude, altitude_m=0.0, battery_pct=last.battery_pct,
            status="docked", speed_mps=0.0, signal_ok=True, source="simulated"))
    return out
