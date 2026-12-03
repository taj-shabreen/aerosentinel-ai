import json
from pathlib import Path
import pytest
from tests.conftest import FakeDetector, FakeVision, ROOT
from src.service import AeroSentinelService
from src.telemetry.models import TelemetryRecord
from src.reports.summary import session_summary, to_csv, build_pdf


def make_service(settings, script=None, vision=None):
    from src.memory.vector_memory import VectorMemory
    return AeroSentinelService(settings, detector=FakeDetector(script), vision=vision or FakeVision(),
                               memory=VectorMemory(settings, collection="svc_test"))


def test_process_frame_creates_complete_evidence_package(settings, img_bytes):
    svc = make_service(settings)
    svc.repo.insert_telemetry(TelemetryRecord("DRN-01", "2026-12-02T10:00:10", 12.9, 77.6, 31, 77, "patrolling").to_dict())
    r = svc.ingestor.ingest_bytes(img_bytes(1), "a.jpg", "2026-12-02T10:00:00", "Main Gate")
    out = svc.process_frame(r.frame_id)
    assert out["status"] == "processed" and out["telemetry_matched"] and out["gemini_status"] == "ok"
    ev = settings.evidence_dir / r.frame_id
    assert {p.name for p in ev.iterdir()} == {"original.jpg", "annotated.jpg", "detections.json", "description.json"}
    desc = json.loads((ev / "description.json").read_text())
    assert desc["analysis"]["scene_description"] and desc["yolo_vs_gemini"]["confirmed_by_both"] == ["person"]
    events = svc.repo.search_events(frame_id=r.frame_id)
    obj = next(e for e in events if e["event_type"] == "object_observed")
    assert obj["drone_alt"] == 31 and Path(obj["evidence_image"]).exists()
    assert svc.memory.count() == len(events)


def test_pipeline_survives_gemini_failure_and_missing_telemetry(settings, img_bytes):
    svc = make_service(settings, vision=FakeVision(status="api_error"))
    r = svc.ingestor.ingest_bytes(img_bytes(2), "a.jpg", "2026-12-02T10:00:00", "Main Gate")
    out = svc.process_frame(r.frame_id)
    f = svc.repo.get_frame(r.frame_id)
    assert out["status"] == "processed" and f["gemini_status"] == "api_error" and f["error_message"]
    types = {e["event_type"] for e in svc.repo.search_events(frame_id=r.frame_id)}
    assert types == {"object_observed", "telemetry_missing"}


def test_detector_crash_marks_frame_failed_not_batch(settings, img_bytes):
    calls = {"n": 0}

    class Flaky(FakeDetector):
        def detect(self, p, fid):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("model exploded")
            return super().detect(p, fid)
    svc = AeroSentinelService(settings, detector=Flaky(), vision=FakeVision(),
                              memory=__import__("src.memory.vector_memory", fromlist=["x"]).VectorMemory(settings, collection="svc_test2"))
    a = svc.ingestor.ingest_bytes(img_bytes(3), "a.jpg", "2026-12-02T10:00:00", "Main Gate")
    b = svc.ingestor.ingest_bytes(img_bytes(4), "b.jpg", "2026-12-02T10:01:00", "Main Gate")
    res = svc.process_pending()
    assert [r["status"] for r in res] == ["failed", "processed"]
    assert "model exploded" in svc.repo.get_frame(a.frame_id)["error_message"]


def test_reprocessing_is_idempotent(settings, img_bytes):
    svc = make_service(settings)
    r = svc.ingestor.ingest_bytes(img_bytes(5), "a.jpg", "2026-12-02T10:00:00", "Restricted Zone")
    svc.process_frame(r.frame_id); n1 = svc.repo.counts()
    svc.process_frame(r.frame_id)
    assert svc.repo.counts() == n1
    svc.run_rules(); svc.run_rules()
    # restricted-zone alert + telemetry_loss alert (no telemetry was supplied) - and no duplicates on re-run
    assert sorted(a["rule"] for a in svc.repo.list_alerts()) == ["restricted_zone_activity", "telemetry_loss"]


def test_ground_truth_is_not_read_by_pipeline():
    import inspect, src.service, src.ingestion.scenario_runner as sr
    assert "ground_truth" not in inspect.getsource(src.service) + inspect.getsource(sr)


def test_reports(settings, img_bytes):
    svc = make_service(settings)
    r = svc.ingestor.ingest_bytes(img_bytes(6), "a.jpg", "2026-12-02T14:00:00", "Restricted Zone")
    svc.process_frame(r.frame_id); svc.run_rules()
    s = session_summary(svc.repo, "2026-12-02")
    assert s["object_observations"] == 1 and s["alerts_by_rule"]["restricted_zone_activity"] == 1
    csv_text = to_csv(svc.repo.all_events()).decode()
    assert csv_text.splitlines()[0].startswith("event_id") and r.frame_id in csv_text
    pdf = build_pdf(svc.repo, "2026-12-02")
    assert pdf[:5] == b"%PDF-" and len(pdf) > 1500
    assert session_summary(svc.repo, "2020-01-01")["frames_total"] == 0
    assert build_pdf(svc.repo, "2020-01-01")[:5] == b"%PDF-"


@pytest.mark.yolo
def test_real_yolo_on_sample_images(settings):
    """Integration: REAL YOLO weights on real sample photos (no fakes, no Gemini)."""
    pytest.importorskip("ultralytics")
    weights = ROOT / "models" / "yolov8n.pt"
    if not weights.exists():
        pytest.skip("YOLO weights not present")
    from tests.conftest import FakeVision
    from src.memory.vector_memory import VectorMemory
    from src.vision.yolo_detector import YoloDetector
    s = settings.with_overrides(yolo_weights=str(weights))
    svc = AeroSentinelService(s, detector=YoloDetector(s), vision=FakeVision(status="unavailable_no_key"),
                              memory=VectorMemory(s, collection="yolo_it"))
    bus = svc.ingestor.ingest_path(ROOT / "data/sample_sources/bus.jpg", "2026-12-02T14:00:00", "Parking Area")
    zid = svc.ingestor.ingest_path(ROOT / "data/sample_sources/zidane.jpg", "2026-12-02T14:05:00", "Main Gate")
    assert svc.process_frame(bus.frame_id)["status"] == "processed" and svc.process_frame(zid.frame_id)["status"] == "processed"
    classes = lambda fid: sorted(d["class_name"] for d in svc.repo.get_detections(fid))
    assert "bus" in classes(bus.frame_id) and classes(bus.frame_id).count("person") >= 3
    assert classes(zid.frame_id) == ["person", "person"]
    assert all(d["class_name"] in ("person", "car", "truck", "bus", "bicycle", "motorcycle")
               for fid in (bus.frame_id, zid.frame_id) for d in svc.repo.get_detections(fid))   # stop sign/tie filtered out
