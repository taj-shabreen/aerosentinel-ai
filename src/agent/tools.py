"""Agent tools. Every tool reads stored evidence (SQLite first, Chroma as a helper) and returns
JSON-serialisable dicts that always include frame IDs and timestamps. Tools are READ-ONLY:
the agent cannot control drones, contact anyone or modify alerts."""
from __future__ import annotations

import re
from typing import Optional

from config import CAMERA_ZONES, VEHICLE_CLASSES, Settings
from src.indexing.repository import Repository
from src.reports.summary import session_summary
from src.telemetry.models import anomalies_for_row
from src.utils.timeutils import parse_ts

_CATEGORY_ALIASES = {
    "vehicle": list(VEHICLE_CLASSES), "vehicles": list(VEHICLE_CLASSES),
    "people": ["person"], "person": ["person"], "persons": ["person"], "human": ["person"], "humans": ["person"],
    "truck": ["truck"], "trucks": ["truck"], "car": ["car"], "cars": ["car"], "bus": ["bus"], "buses": ["bus"],
    "bicycle": ["bicycle"], "bicycles": ["bicycle"], "bike": ["bicycle"], "motorcycle": ["motorcycle"],
    "motorcycles": ["motorcycle"], "scene": ["scene"], "telemetry": ["telemetry"],
}
_ZONE_ALIASES = {"gate": "Main Gate", "main gate": "Main Gate", "parking": "Parking Area", "parking area": "Parking Area",
                 "loading": "Loading Bay", "loading bay": "Loading Bay", "restricted": "Restricted Zone",
                 "restricted zone": "Restricted Zone"}


def normalize_category(c: Optional[str]) -> Optional[list[str]]:
    if not c:
        return None
    return _CATEGORY_ALIASES.get(c.strip().lower(), [c.strip().lower()])


def normalize_zone(z: Optional[str]) -> Optional[str]:
    if not z:
        return None
    zl = z.strip().lower()
    for zone in CAMERA_ZONES:
        if zone.lower() == zl:
            return zone
    return _ZONE_ALIASES.get(zl) or next((v for k, v in _ZONE_ALIASES.items() if k in zl), z)


def _ev(e: dict) -> dict:
    return {"event_id": e["event_id"], "frame_id": e["frame_id"], "timestamp": e["timestamp"],
            "type": e["event_type"], "category": e["object_category"], "zone": e["camera_zone"],
            "confidence": e["confidence"], "low_confidence": bool(e["low_confidence"]),
            "description": e["description"], "evidence_image": e["evidence_image"]}


class SecurityTools:
    def __init__(self, repo: Repository, memory, settings: Settings):
        self.repo, self.memory, self.s = repo, memory, settings

    def dataset_context(self) -> str:
        fr = self.repo.list_frames()
        if not fr:
            return "No frames have been processed yet."
        days = sorted({f["timestamp"][:10] for f in fr})
        return (f"{len(fr)} frames from {fr[0]['timestamp']} to {fr[-1]['timestamp']} (dates: {', '.join(days)}). "
                f"Zones: {', '.join(CAMERA_ZONES)}.")

    # ------------------------------------------------------------------ tools
    def search_events(self, query: str = "", object_category: Optional[str] = None,
                      camera_zone: Optional[str] = None, event_type: Optional[str] = None,
                      start: Optional[str] = None, end: Optional[str] = None,
                      time_from: Optional[str] = None, time_to: Optional[str] = None,
                      limit: int = 30) -> dict:
        """Search stored security events. Structured filters (SQLite) are authoritative; `query` adds
        semantic (ChromaDB) retrieval. object_category: person, car, truck, bus, bicycle, motorcycle, or
        'vehicle' (= car/truck/bus/motorcycle). camera_zone: Main Gate, Parking Area, Loading Bay, Restricted Zone.
        start/end: ISO datetimes (YYYY-MM-DDTHH:MM:SS). time_from/time_to: time-of-day 'HH:MM' window across all dates.
        event_type: object_observed, frame_observation, ai_scene_concern, telemetry_missing."""
        cats = normalize_category(object_category)
        zone = normalize_zone(camera_zone)
        if cats and not event_type:
            event_type = "object_observed" if cats[0] not in ("scene", "telemetry") else None
        structured = bool(cats or zone or event_type or start or end or time_from)
        rows = self.repo.search_events(object_category=cats, camera_zone=zone, event_type=event_type, start=start,
                                       end=end, tod_from=time_from, tod_to=time_to, limit=None)
        retrieval = "structured_sql"
        if query.strip() and not structured:
            hits = self.memory.query(query, n=max(limit, 8)) if self.memory else []
            rows = self.repo.get_events_by_ids([h["event_id"] for h in hits])
            retrieval = "semantic_chromadb_rehydrated_from_sqlite"
        by_cat: dict[str, int] = {}
        for r in rows:
            by_cat[r["object_category"]] = by_cat.get(r["object_category"], 0) + 1
        return {"retrieval": retrieval, "count": len(rows), "count_by_category": by_cat,
                "frames": sorted({r["frame_id"] for r in rows}), "returned": min(len(rows), limit),
                "records": [_ev(r) for r in rows[:limit]],
                "note": "Counts are per-frame observations, not unique objects."}

    def get_frame_details(self, frame_id: str) -> dict:
        """Full stored record for one frame: metadata, YOLO detections, events, telemetry, Gemini description."""
        f = self.repo.get_frame(frame_id)
        if not f:
            return {"found": False, "message": f"No frame with ID {frame_id}."}
        dets = self.repo.get_detections(frame_id)
        assoc = []
        for d in dets:
            assoc += self.repo.associations_for_detection(d["detection_id"])
        tel = self.repo.telemetry_for_frame(frame_id) or self.repo.nearest_telemetry(
            f["drone_id"], f["timestamp"], self.s.telemetry_match_tolerance_s)
        return {"found": True, "frame_id": frame_id, "timestamp": f["timestamp"], "camera_zone": f["camera_zone"],
                "drone_id": f["drone_id"], "size": f"{f['width']}x{f['height']}", "status": f["processing_status"],
                "gemini_status": f["gemini_status"], "scene_description": f["scene_description"],
                "detections": [{"id": d["detection_id"], "class": d["class_name"], "confidence": d["confidence"],
                                "low_confidence": bool(d["low_confidence"])} for d in dets],
                "events": [_ev(e) for e in self.repo.search_events(frame_id=frame_id, limit=None)],
                "telemetry": ({k: tel[k] for k in ("timestamp", "latitude", "longitude", "altitude_m", "battery_pct", "status")}
                              if tel else None),
                "associations": [{"between": [a["frame_a"], a["frame_b"]], "category": a["category"],
                                  "similarity": a["similarity"], "label": a["confidence_label"]} for a in assoc],
                "annotated_image": f["annotated_path"]}

    def get_vehicle_history(self, vehicle_type: Optional[str] = None) -> dict:
        """All vehicle observations (optionally one type: car/truck/bus/motorcycle) plus appearance-similarity
        links between frames. Similarity is NOT proof that two observations are the same vehicle."""
        cats = normalize_category(vehicle_type) if vehicle_type else list(VEHICLE_CLASSES)
        evs = self.repo.search_events(object_category=cats, event_type="object_observed", limit=None)
        assoc = self.repo.list_associations(cats)
        return {"count": len(evs), "frames": sorted({e["frame_id"] for e in evs}),
                "observations": [_ev(e) for e in evs],
                "appearance_similarity_links": [
                    {"frames": [a["frame_a"], a["frame_b"]], "times": [a["ts_a"], a["ts_b"]],
                     "zones": [a["zone_a"], a["zone_b"]], "category": a["category"],
                     "similarity": a["similarity"], "label": a["confidence_label"]} for a in assoc],
                "caveat": "Similarity is colour/shape based. Identity, entry/exit and repeated visits are NOT established."}

    def get_zone_activity(self, camera_zone: str, start: Optional[str] = None, end: Optional[str] = None) -> dict:
        """Everything recorded in one camera zone (counts per category + chronological events + frames)."""
        zone = normalize_zone(camera_zone)
        evs = self.repo.search_events(camera_zone=zone, start=start, end=end, limit=None)
        obj = [e for e in evs if e["event_type"] == "object_observed"]
        by_cat: dict[str, int] = {}
        for e in obj:
            by_cat[e["object_category"]] = by_cat.get(e["object_category"], 0) + 1
        alerts = [a for a in self.repo.list_alerts() if a["location"] and zone in a["location"]]
        return {"zone": zone, "frames": sorted({e["frame_id"] for e in evs}), "object_observations": len(obj),
                "count_by_category": by_cat, "events": [_ev(e) for e in evs[:40]],
                "related_alerts": [{"alert_id": a["alert_id"], "severity": a["severity"], "rule": a["rule"],
                                    "timestamp": a["timestamp"], "evidence_frames": a["evidence_frames"]} for a in alerts]}

    def get_telemetry_history(self, drone_id: Optional[str] = None, start: Optional[str] = None,
                              end: Optional[str] = None, max_points: int = 20) -> dict:
        """Drone telemetry (battery %, altitude m, status, position) with min/max summary, data-quality flags
        and a down-sampled series."""
        rows = self.repo.telemetry_between(drone_id, start, end)
        if not rows:
            return {"count": 0, "message": "No telemetry stored for that selection."}
        b = [r["battery_pct"] for r in rows if r["battery_pct"] is not None]
        a = [r["altitude_m"] for r in rows if r["altitude_m"] is not None]
        step = max(1, len(rows) // max_points)
        sample = rows[::step]
        if rows[-1] not in sample:
            sample.append(rows[-1])
        bad = [(r["timestamp"], anomalies_for_row(r)) for r in rows if anomalies_for_row(r)]
        return {"count": len(rows), "from": rows[0]["timestamp"], "to": rows[-1]["timestamp"],
                "battery_first": b[0] if b else None, "battery_last": b[-1] if b else None,
                "battery_min": min(b) if b else None, "altitude_min": min(a) if a else None,
                "altitude_max": max(a) if a else None, "last_status": rows[-1]["status"],
                "anomalous_samples": [{"timestamp": t, "issues": i} for t, i in bad[:10]],
                "series": [{"timestamp": r["timestamp"], "battery_pct": r["battery_pct"], "altitude_m": r["altitude_m"],
                            "status": r["status"], "lat": r["latitude"], "lon": r["longitude"]} for r in sample]}

    def get_security_alerts(self, severity: Optional[str] = None, status: Optional[str] = None,
                            limit: int = 30) -> dict:
        """Stored alerts with rule, explanation, evidence frames and recommended HUMAN verification action.
        severity: critical|high|medium|low. status: open|acknowledged|resolved."""
        al = self.repo.list_alerts(severity=severity, status=status, limit=limit)
        return {"count": len(al), "alerts": [{k: a[k] for k in (
            "alert_id", "severity", "event_type", "timestamp", "location", "explanation", "evidence_frames",
            "rule", "recommended_action", "status")} for a in al]}

    def generate_session_summary(self, date: Optional[str] = None) -> dict:
        """Aggregate statistics for the monitoring session (optionally one date YYYY-MM-DD)."""
        return session_summary(self.repo, date)


TOOL_NAMES = ["search_events", "get_frame_details", "get_vehicle_history", "get_zone_activity",
              "get_telemetry_history", "get_security_alerts", "generate_session_summary"]


def build_langchain_tools(tools: SecurityTools) -> list:
    from langchain_core.tools import StructuredTool
    return [StructuredTool.from_function(func=getattr(tools, n), name=n, description=getattr(tools, n).__doc__)
            for n in TOOL_NAMES]
