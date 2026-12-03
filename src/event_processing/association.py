"""Appearance-based object association across frames.

IMPORTANT: Discrete still images have no temporal continuity, so true multi-object tracking
(track IDs) is not applicable. We therefore compute an appearance similarity (colour histogram +
size/aspect) between same-class detections in DIFFERENT frames. The result is a *similarity*,
never an identity claim. Labels: 'possible_match' (>= possible_match threshold) or
'weak_similarity'. Anything below min_similarity is not stored."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from config import Settings
from src.utils.timeutils import parse_ts


def appearance_descriptor(image_bgr: np.ndarray, bbox: tuple) -> list[float]:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = (int(max(0, v)) for v in bbox)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return []
    crop = image_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
    return [round(float(v), 6) for v in hist.flatten()]


def _hist_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    ha, hb = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    # Bhattacharyya distance -> similarity in [0, 1]
    return float(max(0.0, 1.0 - cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA)))


def _shape_sim(d1: dict, d2: dict, frame_area1: float, frame_area2: float) -> float:
    def feats(d, fa):
        w, h = max(d["x2"] - d["x1"], 1), max(d["y2"] - d["y1"], 1)
        return (w * h) / max(fa, 1), w / h
    a1, r1 = feats(d1, frame_area1)
    a2, r2 = feats(d2, frame_area2)
    size = min(a1, a2) / max(a1, a2)
    aspect = min(r1, r2) / max(r1, r2)
    return 0.6 * size + 0.4 * aspect


def similarity(d1: dict, d2: dict, fa1: float, fa2: float) -> float:
    import json
    app1 = json.loads(d1.get("appearance_json") or "[]")
    app2 = json.loads(d2.get("appearance_json") or "[]")
    return round(0.75 * _hist_sim(app1, app2) + 0.25 * _shape_sim(d1, d2, fa1, fa2), 4)


def associate_frame(repo, frame: dict, settings: Settings) -> list[dict]:
    """Compare detections of `frame` against same-class detections of all other frames."""
    out: list[dict] = []
    fa_this = float(frame["width"] * frame["height"])
    frames_cache: dict[str, dict] = {}
    for d in repo.get_detections(frame["frame_id"]):
        if d["low_confidence"]:
            continue  # do not associate unreliable detections
        for other in repo.detections_by_class(d["class_name"], exclude_frame=frame["frame_id"]):
            if other["low_confidence"]:
                continue
            of = frames_cache.get(other["frame_id"]) or repo.get_frame(other["frame_id"])
            frames_cache[other["frame_id"]] = of
            sim = similarity(d, other, fa_this, float(of["width"] * of["height"]))
            if sim < settings.association_min_similarity:
                continue
            label = "possible_match" if sim >= settings.association_possible_match else "weak_similarity"
            first, second = sorted(
                [(parse_ts(frame["timestamp"]), d, frame["frame_id"]),
                 (parse_ts(of["timestamp"]), other, of["frame_id"])], key=lambda t: (t[0], t[2]))
            out.append({"detection_a": first[1]["detection_id"], "detection_b": second[1]["detection_id"],
                        "frame_a": first[2], "frame_b": second[2], "category": d["class_name"],
                        "method": "hsv_histogram+shape", "similarity": sim, "confidence_label": label,
                        "notes": "Appearance similarity only; NOT a verified identity match."})
    return out
