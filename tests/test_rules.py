import pytest
from src.alerts.manager import AlertManager
from src.alerts.rules import RuleEngine, RULE_CATALOG
from src.telemetry.models import TelemetryRecord


def rules(repo, settings, only=None):
    return {a["rule"]: a for a in RuleEngine(repo, settings, {only} if only else None).evaluate()}


def tel(repo, drone, ts, batt=80, alt=30, status="patrolling"):
    repo.insert_telemetry(TelemetryRecord(drone, ts, 12.9, 77.6, alt, batt, status).to_dict())


def test_restricted_zone_person_high_by_day_critical_by_night(repo, settings, seed_frame):
    d = seed_frame("2026-12-02T14:00:00", "Restricted Zone", [("person", 0.9)])
    n = seed_frame("2026-12-02T02:00:00", "Restricted Zone", [("car", 0.9)])
    al = {a["evidence_frames"][0]: a for a in RuleEngine(repo, settings, {"restricted_zone_activity"}).evaluate()}
    assert al[d]["severity"] == "high" and al[n]["severity"] == "critical"
    assert "authorised" in al[d]["explanation"]


def test_restricted_zone_ignores_low_confidence(repo, settings, seed_frame):
    seed_frame("2026-12-02T14:00:00", "Restricted Zone", [("person", 0.3)])
    assert RuleEngine(repo, settings, {"restricted_zone_activity"}).evaluate() == []


def test_loitering_requires_multiple_timestamped_observations(repo, settings, seed_frame):
    seed_frame("2026-12-02T14:00:00", "Main Gate", [("person", 0.9)] * 5)           # one frame, many people
    assert RuleEngine(repo, settings, {"potential_loitering"}).evaluate() == []
    seed_frame("2026-12-02T14:00:30", "Main Gate"); seed_frame("2026-12-02T14:01:00", "Main Gate")
    assert RuleEngine(repo, settings, {"potential_loitering"}).evaluate() == []       # span 60s < 120s
    f4 = seed_frame("2026-12-02T14:04:00", "Main Gate")
    a = RuleEngine(repo, settings, {"potential_loitering"}).evaluate()
    assert len(a) == 1 and f4 in a[0]["evidence_frames"] and len(a[0]["evidence_frames"]) == 4
    assert "cannot be confirmed" in a[0]["explanation"]


def test_loitering_split_by_long_gap_and_by_zone(repo, settings, seed_frame):
    for t in ("14:00:00", "14:02:00"): seed_frame(f"2026-12-02T{t}", "Main Gate")
    for t in ("16:00:00", "16:02:00"): seed_frame(f"2026-12-02T{t}", "Main Gate")     # gap > 15 min -> separate clusters
    seed_frame("2026-12-02T14:01:00", "Parking Area")
    assert RuleEngine(repo, settings, {"potential_loitering"}).evaluate() == []


def test_night_activity_outside_restricted_zone(repo, settings, seed_frame):
    f = seed_frame("2026-12-02T23:15:00", "Loading Bay", [("truck", 0.9)])
    seed_frame("2026-12-02T12:00:00", "Loading Bay", [("truck", 0.9)])
    a = RuleEngine(repo, settings, {"night_activity"}).evaluate()
    assert len(a) == 1 and a[0]["evidence_frames"] == [f]


def _assoc(repo, f1, f2, cat="truck", label="possible_match", sim=0.95):
    d1, d2 = repo.get_detections(f1)[0]["detection_id"], repo.get_detections(f2)[0]["detection_id"]
    repo.replace_associations_for_frame(f2, [{"detection_a": d1, "detection_b": d2, "frame_a": f1, "frame_b": f2,
                                              "category": cat, "method": "t", "similarity": sim,
                                              "confidence_label": label, "notes": ""}])


def test_repeated_vehicle_needs_association_and_time_separation(repo, settings, seed_frame):
    f1 = seed_frame("2026-12-02T10:00:00", "Main Gate", [("truck", 0.9)])
    f2 = seed_frame("2026-12-02T10:02:00", "Main Gate", [("truck", 0.9)])
    assert RuleEngine(repo, settings, {"repeated_vehicle_observation"}).evaluate() == []   # no association -> no claim
    _assoc(repo, f1, f2)
    assert RuleEngine(repo, settings, {"repeated_vehicle_observation"}).evaluate() == []   # only 2 min apart (<5)
    f3 = seed_frame("2026-12-02T10:30:00", "Parking Area", [("truck", 0.9)])
    _assoc(repo, f2, f3)
    a = RuleEngine(repo, settings, {"repeated_vehicle_observation"}).evaluate()
    assert len(a) == 1 and set(a[0]["evidence_frames"]) == {f1, f2, f3}
    assert "not verified identity" in a[0]["explanation"]


def test_weak_similarity_never_triggers_repeat(repo, settings, seed_frame):
    f1 = seed_frame("2026-12-02T10:00:00", objs=[("car", 0.9)]); f2 = seed_frame("2026-12-02T11:00:00", objs=[("car", 0.9)])
    _assoc(repo, f1, f2, "car", "weak_similarity", 0.65)
    assert RuleEngine(repo, settings, {"repeated_vehicle_observation"}).evaluate() == []


def test_battery_levels(repo, settings):
    for i, b in enumerate([80, 40, 29, 25, 14]):
        tel(repo, "D1", f"2026-12-02T10:0{i}:00", batt=b)
    a = rules(repo, settings, "low_battery")["low_battery"]
    assert a["severity"] == "critical" and a["timestamp"] == "2026-12-02T10:02:00"
    repo2_rows = [r for r in repo.telemetry_between("D1")]
    assert len(repo2_rows) == 5


def test_battery_warning_only_is_medium(repo, settings):
    tel(repo, "D1", "2026-12-02T10:00:00", batt=28)
    assert rules(repo, settings, "low_battery")["low_battery"]["severity"] == "medium"


def test_altitude_only_when_airborne(repo, settings):
    tel(repo, "D1", "2026-12-02T10:00:00", alt=0, status="docked")
    tel(repo, "D1", "2026-12-02T10:01:00", alt=30)
    assert RuleEngine(repo, settings, {"unsafe_altitude"}).evaluate() == []
    tel(repo, "D1", "2026-12-02T10:02:00", alt=150)
    tel(repo, "D1", "2026-12-02T10:03:00", alt=2)
    assert len(RuleEngine(repo, settings, {"unsafe_altitude"}).evaluate()) == 1   # 150 run; the 2 m run adjoins -> same run


def test_telemetry_gap_only_when_last_seen_airborne(repo, settings, seed_frame):
    tel(repo, "D1", "2026-12-02T10:00:00", status="docked")
    tel(repo, "D1", "2026-12-02T14:00:00")                                       # long docked gap: normal
    assert RuleEngine(repo, settings, {"telemetry_loss"}).evaluate() == []
    tel(repo, "D1", "2026-12-02T14:00:30"); tel(repo, "D1", "2026-12-02T14:10:00")
    f = seed_frame("2026-12-02T14:05:00", drone="D1")
    a = RuleEngine(repo, settings, {"telemetry_loss"}).evaluate()
    assert len(a) == 1 and a[0]["severity"] == "high" and f in a[0]["evidence_frames"]


def test_missing_telemetry_event_creates_low_alert_unless_covered(repo, settings, seed_frame):
    f = seed_frame("2026-12-02T10:00:00")
    repo.replace_events(f, [{"event_id": "EVT-x", "frame_id": f, "timestamp": "2026-12-02T10:00:00",
                             "event_type": "telemetry_missing", "object_category": "telemetry", "description": "d",
                             "camera_zone": "Main Gate", "source": "system", "low_confidence": 0, "telemetry_available": 0}])
    a = RuleEngine(repo, settings, {"telemetry_loss"}).evaluate()
    assert len(a) == 1 and a[0]["severity"] == "low"


def test_every_alert_has_required_fields_and_catalog_complete(repo, settings, seed_frame):
    seed_frame("2026-12-02T14:00:00", "Restricted Zone", [("person", 0.9)])
    a = RuleEngine(repo, settings).evaluate()[0]
    for k in ("alert_id", "severity", "event_type", "timestamp", "location", "explanation", "evidence_frames", "rule",
              "recommended_action"):
        assert a[k]
    assert set(RULE_CATALOG) == {"restricted_zone_activity", "potential_loitering", "repeated_vehicle_observation",
                                 "night_activity", "low_battery", "unsafe_altitude", "telemetry_loss"}


def test_alert_lifecycle_and_dedupe(repo, settings, seed_frame):
    seed_frame("2026-12-02T14:00:00", "Restricted Zone", [("person", 0.9)])
    m = AlertManager(repo, settings)
    assert m.run_rules()["created"] == 1
    assert m.run_rules() == {"created": 0, "updated": 0, "unchanged": 1, "evaluated": 1}     # no duplicates
    aid = repo.list_alerts()[0]["alert_id"]
    assert m.acknowledge(aid, "looking") and repo.get_alert(aid)["status"] == "acknowledged"
    assert m.resolve(aid, "authorised delivery") and repo.get_alert(aid)["status"] == "resolved"
    m.run_rules()
    assert repo.get_alert(aid)["status"] == "resolved" and len(repo.list_alerts()) == 1     # never re-opened
    assert not m.acknowledge("ALR-NOPE")
    with pytest.raises(ValueError):
        repo.set_alert_status(aid, "deleted", "now")


def test_open_alert_is_refreshed_when_evidence_grows(repo, settings, seed_frame):
    for t in ("14:00:00", "14:01:00", "14:03:00"): seed_frame(f"2026-12-02T{t}", "Main Gate")
    m = AlertManager(repo, settings); m.run_rules()
    seed_frame("2026-12-02T14:06:00", "Main Gate")
    st = m.run_rules()
    loiter = [a for a in repo.list_alerts() if a["rule"] == "potential_loitering"]
    assert st["updated"] >= 1 and len(loiter) == 1 and len(loiter[0]["evidence_frames"]) == 4
