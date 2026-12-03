"""Event extraction: Python validates and COMBINES YOLO detections, Gemini context,
frame metadata and telemetry into structured event records. No model output is invented here."""
from __future__ import annotations

from typing import Optional, Sequence

from src.vision.gemini_analyzer import reconcile
from src.vision.models import Detection, GeminiAnalysis


def build_events(frame: dict, detections: Sequence[Detection], analysis: Optional[GeminiAnalysis],
                 telemetry: Optional[dict], evidence_image: str) -> list[dict]:
    fid, ts, zone = frame["frame_id"], frame["timestamp"], frame["camera_zone"]
    lat = (telemetry or {}).get("latitude")
    lon = (telemetry or {}).get("longitude")
    alt = (telemetry or {}).get("altitude_m")
    has_tel = 1 if telemetry else 0
    events: list[dict] = []
    n = 0

    def nid() -> str:
        nonlocal n
        n += 1
        return f"EVT-{fid}-{n:03d}"

    base = dict(frame_id=fid, timestamp=ts, camera_zone=zone, drone_lat=lat, drone_lon=lon, drone_alt=alt,
                evidence_image=evidence_image, telemetry_available=has_tel)

    for d in detections:
        flag = " [LOW CONFIDENCE - verify]" if d.low_confidence else ""
        events.append({**base, "event_id": nid(), "event_type": "object_observed",
                       "object_category": d.class_name, "detection_id": d.detection_id,
                       "description": (f"{d.class_name.capitalize()} detected in {zone} at {ts[11:19]} "
                                       f"(YOLO confidence {d.confidence:.2f}){flag}."),
                       "confidence": d.confidence, "source": "yolo", "low_confidence": int(d.low_confidence),
                       "notes": None})

    if analysis is not None and analysis.ok:
        a = analysis.data
        rec = reconcile({d.class_name for d in detections if not d.low_confidence}, a)
        uncertain = "; ".join(a.get("visual_uncertainties", [])) or "none reported"
        notes = (f"Cross-check - confirmed by both: {rec['confirmed_by_both'] or 'none'}; "
                 f"Gemini-only (unverified by detector): {rec['gemini_only_unverified'] or 'none'}; "
                 f"detector-only: {rec['yolo_only'] or 'none'}. Visual uncertainties: {uncertain}.")
        if a.get("scene_description"):
            events.append({**base, "event_id": nid(), "event_type": "frame_observation",
                           "object_category": "scene", "detection_id": None,
                           "description": f"Scene ({zone}, {ts[11:19]}): {a['scene_description']}",
                           "confidence": None, "source": "gemini", "low_confidence": 0, "notes": notes})
        for c in a.get("potential_security_concerns", []):
            events.append({**base, "event_id": nid(), "event_type": "ai_scene_concern",
                           "object_category": "scene", "detection_id": None,
                           "description": f"AI-reported concern (unverified): {c}",
                           "confidence": None, "source": "gemini", "low_confidence": 0, "notes": notes})
    if not telemetry:
        events.append({**base, "event_id": nid(), "event_type": "telemetry_missing",
                       "object_category": "telemetry", "detection_id": None,
                       "description": f"No telemetry matched frame {fid} ({ts}); drone position unknown.",
                       "confidence": None, "source": "system", "low_confidence": 0, "notes": None})
    return events
