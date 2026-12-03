import pytest
from src.telemetry.models import TelemetryRecord, TelemetryValidationError, simulate_patrol, anomalies_for_row


def test_validation_errors():
    with pytest.raises(TelemetryValidationError):
        TelemetryRecord("", "2026-12-02T10:00:00")
    with pytest.raises(TelemetryValidationError):
        TelemetryRecord("D", "garbage")
    with pytest.raises(TelemetryValidationError):
        TelemetryRecord("D", "2026-12-02T10:00:00", battery_pct="abc")


def test_anomaly_detection():
    r = TelemetryRecord("D", "2026-12-02T10:00:00", 12.9, 77.6, -3, 140, "patrolling")
    assert any("battery" in a for a in r.anomalies()) and any("altitude" in a for a in r.anomalies())
    assert TelemetryRecord("D", "2026-12-02T10:00:00", None, None, 30, 50).anomalies() == ["position missing"]
    assert anomalies_for_row(r.to_dict())


def test_simulator_is_deterministic_and_supports_gaps_and_spikes():
    kw = dict(zone_schedule=[(0, "Main Gate")], battery_start=90, battery_end=50, altitude_spikes=[(60, 90, 140)],
              gaps=[(120, 180)])
    a = simulate_patrol("D", "2026-12-02T10:00:00", 300, 30, **kw)
    b = simulate_patrol("D", "2026-12-02T10:00:00", 300, 30, **kw)
    assert [r.to_dict() for r in a] == [r.to_dict() for r in b]
    ts = [r.timestamp[11:19] for r in a]
    assert "10:02:00" not in ts and "10:03:00" not in ts                      # gap honoured
    assert any(r.altitude_m > 120 for r in a if r.timestamp[11:19] in ("10:01:00", "10:01:30"))
    assert a[0].battery_pct > a[-2].battery_pct and a[-1].status == "docked"


def test_nearest_telemetry_respects_tolerance(repo):
    repo.insert_telemetry(TelemetryRecord("D", "2026-12-02T10:00:00", 1, 1, 30, 80).to_dict())
    assert repo.nearest_telemetry("D", "2026-12-02T10:00:20", 45)["timestamp"] == "2026-12-02T10:00:00"
    assert repo.nearest_telemetry("D", "2026-12-02T10:02:00", 45) is None
