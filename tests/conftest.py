import io, sys, itertools
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Settings                                  # noqa: E402
from src.indexing.repository import Repository              # noqa: E402
from src.vision.models import Detection, GeminiAnalysis      # noqa: E402

_counter = itertools.count(1)


@pytest.fixture
def settings(tmp_path):
    s = Settings(data_dir=tmp_path / "data", gemini_api_key="")
    s.ensure_dirs()
    return s


@pytest.fixture
def repo(settings):
    return Repository(settings.db_path)


def make_image_bytes(seed=None, size=(160, 120), fmt=".jpg", color=None) -> bytes:
    """Synthetic test image (unique per seed) - used only to exercise ingestion/IO code."""
    rng = np.random.default_rng(seed if seed is not None else next(_counter))
    img = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    if color is not None:
        img[:] = color
    ok, buf = cv2.imencode(fmt, img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def img_bytes():
    return make_image_bytes


class FakeDetector:
    """TEST DOUBLE ONLY: returns scripted detections so pipeline logic can be tested deterministically.
    The production code path never uses this class."""
    model_name = "fake-detector"

    def __init__(self, script=None):
        self.script = script or (lambda frame_id: [("person", 0.9, (10, 10, 60, 100))])

    def detect(self, image_path, frame_id):
        out = []
        for i, (cls, conf, (x1, y1, x2, y2)) in enumerate(self.script(frame_id), 1):
            out.append(Detection(f"{frame_id}-D{i:02d}", frame_id, cls, conf, x1, y1, x2, y2,
                                 low_confidence=conf < 0.40, model=self.model_name))
        return out


class FakeVision:
    name = "fake-vision"

    def __init__(self, data=None, status="ok"):
        self.data, self.status = data, status
        self.calls = 0

    def analyze(self, image_bytes, mime_type, zone, timestamp):
        self.calls += 1
        d = {"scene_description": "A fenced area with one person near a gate.", "objects": ["person", "fence"],
             "activities": [], "camera_zone": zone, "potential_security_concerns": [],
             "visual_uncertainties": ["image is small"]}
        return GeminiAnalysis(self.status, self.data or d, None if self.status == "ok" else "err", self.name)


@pytest.fixture
def seed_frame(repo):
    """Insert a frame + object events directly (bypasses perception) to test indexing/rules."""
    def _seed(ts, zone="Main Gate", objs=(("person", 0.9),), drone="DRN-01", status="processed", low=False):
        n = next(_counter)
        fid = f"FRM-T{n:04d}"
        repo.insert_frame({"frame_id": fid, "sha256": f"sha{n}", "filename": f"{fid}.jpg", "stored_path": f"/x/{fid}.jpg",
                           "width": 640, "height": 480, "size_bytes": 1, "image_format": "JPEG", "timestamp": ts,
                           "drone_id": drone, "camera_zone": zone, "metadata_json": "{}", "ingested_at": ts})
        repo.update_frame(fid, processing_status=status)
        dets, evs = [], []
        for i, (cat, conf) in enumerate(objs, 1):
            lc = int(conf < 0.40)
            did = f"{fid}-D{i:02d}"
            dets.append({"detection_id": did, "frame_id": fid, "class_name": cat, "confidence": conf, "x1": 0, "y1": 0,
                         "x2": 50, "y2": 50, "low_confidence": lc, "appearance_json": "[]", "model": "t"})
            evs.append({"event_id": f"EVT-{fid}-{i:03d}", "frame_id": fid, "timestamp": ts, "event_type": "object_observed",
                        "object_category": cat, "description": f"{cat} detected in {zone}", "camera_zone": zone,
                        "confidence": conf, "evidence_image": f"/e/{fid}.jpg", "detection_id": did, "source": "yolo",
                        "low_confidence": lc, "telemetry_available": 1})
        repo.replace_detections(fid, dets)
        repo.replace_events(fid, evs)
        return fid
    return _seed
