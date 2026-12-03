import json
import cv2, numpy as np
from src.event_processing.association import appearance_descriptor, similarity, associate_frame
from src.event_processing.extractor import build_events
from src.vision.models import Detection, GeminiAnalysis

FRAME = {"frame_id": "FRM-1", "timestamp": "2026-12-02T14:00:00", "camera_zone": "Parking Area",
         "width": 640, "height": 480}
TEL = {"latitude": 12.9, "longitude": 77.6, "altitude_m": 30.0}


def D(i, cls, conf):
    return Detection(f"FRM-1-D{i:02d}", "FRM-1", cls, conf, 10, 10, 100, 120, low_confidence=conf < 0.4)


def test_event_contains_all_required_fields():
    ev = build_events(FRAME, [D(1, "truck", 0.88)], None, TEL, "/e/a.jpg")
    e = ev[0]
    for k in ("event_id", "frame_id", "timestamp", "object_category", "description", "camera_zone",
              "drone_lat", "drone_lon", "drone_alt", "confidence", "evidence_image"):
        assert e[k] is not None, k
    assert e["object_category"] == "truck" and e["drone_alt"] == 30.0 and e["confidence"] == 0.88
    assert len({x["event_id"] for x in ev}) == len(ev)


def test_low_confidence_flagged_and_missing_telemetry_event():
    ev = build_events(FRAME, [D(1, "person", 0.30)], None, None, "/e/a.jpg")
    assert ev[0]["low_confidence"] == 1 and "LOW CONFIDENCE" in ev[0]["description"]
    assert any(e["event_type"] == "telemetry_missing" for e in ev)
    assert ev[0]["drone_lat"] is None and ev[0]["telemetry_available"] == 0


def test_gemini_concerns_are_marked_unverified_and_never_create_objects():
    a = GeminiAnalysis("ok", {"scene_description": "A lot with a red car.", "objects": ["red car"], "activities": [],
                              "camera_zone": "Parking Area", "potential_security_concerns": ["door ajar"],
                              "visual_uncertainties": ["dusk lighting"]}, None, "m")
    ev = build_events(FRAME, [], a, TEL, "/e/a.jpg")
    assert not [e for e in ev if e["event_type"] == "object_observed"]       # Gemini cannot create detections
    concern = next(e for e in ev if e["event_type"] == "ai_scene_concern")
    assert "unverified" in concern["description"] and concern["source"] == "gemini"
    scene = next(e for e in ev if e["event_type"] == "frame_observation")
    assert "Gemini-only" in scene["notes"] and "car" in scene["notes"]


def test_gemini_failure_still_yields_yolo_events():
    a = GeminiAnalysis("api_error", {}, "boom", "m")
    ev = build_events(FRAME, [D(1, "bus", 0.9)], a, TEL, "/e/a.jpg")
    assert [e["event_type"] for e in ev] == ["object_observed"]


def _img(color):
    im = np.zeros((200, 300, 3), np.uint8); im[:] = color; return im


def test_similarity_distinguishes_colours_and_never_claims_identity():
    red, blue = _img((0, 0, 255)), _img((255, 0, 0))
    bb = (10, 10, 200, 150)
    mk = lambda im: {"appearance_json": json.dumps(appearance_descriptor(im, bb)), "x1": 10, "y1": 10, "x2": 200, "y2": 150}
    same = similarity(mk(red), mk(red), 60000, 60000)
    diff = similarity(mk(red), mk(blue), 60000, 60000)
    assert same > 0.9 and diff < 0.6


def test_association_labels_and_notes(repo, settings, seed_frame):
    f1 = seed_frame("2026-12-02T14:00:00", "Parking Area", [("car", 0.9)])
    f2 = seed_frame("2026-12-02T14:20:00", "Loading Bay", [("car", 0.9)])
    app = json.dumps(appearance_descriptor(_img((0, 128, 255)), (5, 5, 150, 150)))
    for f in (f1, f2):
        d = repo.get_detections(f)[0]
        repo.replace_detections(f, [{**d, "appearance_json": app, "x2": 150, "y2": 150, "x1": 5, "y1": 5}])
    a = associate_frame(repo, repo.get_frame(f2), settings)
    assert len(a) == 1 and a[0]["confidence_label"] == "possible_match"
    assert a[0]["frame_a"] == f1 and a[0]["frame_b"] == f2                 # chronological order
    assert "NOT a verified identity" in a[0]["notes"]


def test_low_confidence_detections_are_not_associated(repo, settings, seed_frame):
    seed_frame("2026-12-02T14:00:00", "Parking Area", [("car", 0.3)])
    f2 = seed_frame("2026-12-02T14:20:00", "Loading Bay", [("car", 0.3)])
    assert associate_frame(repo, repo.get_frame(f2), settings) == []
