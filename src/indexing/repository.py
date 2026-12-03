"""SQLite repository: the single source of truth for frames, telemetry, detections,
events, alerts and object associations. All searching/filtering is plain SQL."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from src.utils.timeutils import parse_ts

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL UNIQUE,
    filename TEXT, stored_path TEXT NOT NULL,
    width INTEGER, height INTEGER, size_bytes INTEGER, image_format TEXT,
    timestamp TEXT NOT NULL, drone_id TEXT NOT NULL, camera_zone TEXT NOT NULL,
    metadata_json TEXT, ingested_at TEXT,
    processing_status TEXT DEFAULT 'pending',
    annotated_path TEXT, evidence_dir TEXT,
    scene_description TEXT, gemini_status TEXT, analysis_json TEXT,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS ix_frames_ts ON frames(timestamp);
CREATE INDEX IF NOT EXISTS ix_frames_zone ON frames(camera_zone);

CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id TEXT, drone_id TEXT NOT NULL, timestamp TEXT NOT NULL,
    latitude REAL, longitude REAL, altitude_m REAL, battery_pct REAL,
    status TEXT, speed_mps REAL, signal_ok INTEGER DEFAULT 1, source TEXT,
    UNIQUE(drone_id, timestamp)
);
CREATE INDEX IF NOT EXISTS ix_tel_ts ON telemetry(drone_id, timestamp);

CREATE TABLE IF NOT EXISTS detections (
    detection_id TEXT PRIMARY KEY, frame_id TEXT NOT NULL,
    class_name TEXT NOT NULL, confidence REAL NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    low_confidence INTEGER DEFAULT 0, appearance_json TEXT, model TEXT,
    FOREIGN KEY(frame_id) REFERENCES frames(frame_id)
);
CREATE INDEX IF NOT EXISTS ix_det_frame ON detections(frame_id);
CREATE INDEX IF NOT EXISTS ix_det_class ON detections(class_name);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY, frame_id TEXT NOT NULL, timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL, object_category TEXT, description TEXT,
    camera_zone TEXT, drone_lat REAL, drone_lon REAL, drone_alt REAL,
    confidence REAL, evidence_image TEXT, detection_id TEXT,
    source TEXT, low_confidence INTEGER DEFAULT 0, telemetry_available INTEGER DEFAULT 0,
    notes TEXT,
    FOREIGN KEY(frame_id) REFERENCES frames(frame_id)
);
CREATE INDEX IF NOT EXISTS ix_ev_ts ON events(timestamp);
CREATE INDEX IF NOT EXISTS ix_ev_cat ON events(object_category);
CREATE INDEX IF NOT EXISTS ix_ev_zone ON events(camera_zone);
CREATE INDEX IF NOT EXISTS ix_ev_type ON events(event_type);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY, dedupe_key TEXT NOT NULL UNIQUE,
    severity TEXT NOT NULL, event_type TEXT NOT NULL, timestamp TEXT NOT NULL,
    location TEXT, explanation TEXT, evidence_frames TEXT, rule TEXT NOT NULL,
    recommended_action TEXT, status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT, updated_at TEXT, acknowledged_at TEXT, resolved_at TEXT, note TEXT
);
CREATE INDEX IF NOT EXISTS ix_alert_status ON alerts(status, severity);

CREATE TABLE IF NOT EXISTS associations (
    assoc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_a TEXT NOT NULL, detection_b TEXT NOT NULL,
    frame_a TEXT NOT NULL, frame_b TEXT NOT NULL,
    category TEXT, method TEXT, similarity REAL, confidence_label TEXT, notes TEXT,
    UNIQUE(detection_a, detection_b)
);
CREATE INDEX IF NOT EXISTS ix_assoc_cat ON associations(category);
"""

SEVERITY_ORDER = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}


class Repository:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            c.close()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _rows(cur) -> list[dict]:
        return [dict(r) for r in cur.fetchall()]

    def reset(self) -> None:
        with self.conn() as c:
            for t in ("associations", "alerts", "events", "detections", "telemetry", "frames"):
                c.execute(f"DELETE FROM {t}")

    # ------------------------------------------------------------------ frames
    def insert_frame(self, rec: dict) -> bool:
        cols = ["frame_id", "sha256", "filename", "stored_path", "width", "height", "size_bytes",
                "image_format", "timestamp", "drone_id", "camera_zone", "metadata_json", "ingested_at"]
        try:
            with self.conn() as c:
                c.execute(f"INSERT INTO frames({','.join(cols)}) VALUES({','.join('?'*len(cols))})",
                          [rec.get(k) for k in cols])
            return True
        except sqlite3.IntegrityError:
            return False

    def find_frame_by_hash(self, sha: str) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM frames WHERE sha256=?", (sha,)).fetchone()
        return dict(r) if r else None

    def get_frame(self, frame_id: str) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM frames WHERE frame_id=?", (frame_id,)).fetchone()
        return dict(r) if r else None

    def update_frame(self, frame_id: str, **fields) -> None:
        if not fields:
            return
        sets = ",".join(f"{k}=?" for k in fields)
        with self.conn() as c:
            c.execute(f"UPDATE frames SET {sets} WHERE frame_id=?", [*fields.values(), frame_id])

    def list_frames(self, zone: str | None = None, start: str | None = None, end: str | None = None,
                    status: str | None = None, limit: int | None = None) -> list[dict]:
        q, p = ["1=1"], []
        if zone: q.append("camera_zone=?"); p.append(zone)
        if start: q.append("timestamp>=?"); p.append(start)
        if end: q.append("timestamp<=?"); p.append(end)
        if status: q.append("processing_status=?"); p.append(status)
        sql = f"SELECT * FROM frames WHERE {' AND '.join(q)} ORDER BY timestamp, frame_id"
        if limit: sql += f" LIMIT {int(limit)}"
        with self.conn() as c:
            return self._rows(c.execute(sql, p))

    # --------------------------------------------------------------- telemetry
    def insert_telemetry(self, rec: dict) -> None:
        cols = ["frame_id", "drone_id", "timestamp", "latitude", "longitude", "altitude_m",
                "battery_pct", "status", "speed_mps", "signal_ok", "source"]
        with self.conn() as c:
            c.execute(
                f"INSERT INTO telemetry({','.join(cols)}) VALUES({','.join('?'*len(cols))}) "
                "ON CONFLICT(drone_id,timestamp) DO UPDATE SET frame_id=COALESCE(telemetry.frame_id, excluded.frame_id)",
                [rec.get(k) if k != "signal_ok" else int(bool(rec.get(k, True))) for k in cols])

    def insert_telemetry_many(self, recs: Iterable[dict]) -> int:
        n = 0
        for r in recs:
            self.insert_telemetry(r)
            n += 1
        return n

    def telemetry_between(self, drone_id: str | None = None, start: str | None = None,
                          end: str | None = None, limit: int | None = None) -> list[dict]:
        q, p = ["1=1"], []
        if drone_id: q.append("drone_id=?"); p.append(drone_id)
        if start: q.append("timestamp>=?"); p.append(start)
        if end: q.append("timestamp<=?"); p.append(end)
        sql = f"SELECT * FROM telemetry WHERE {' AND '.join(q)} ORDER BY timestamp"
        if limit: sql += f" LIMIT {int(limit)}"
        with self.conn() as c:
            return self._rows(c.execute(sql, p))

    def telemetry_for_frame(self, frame_id: str) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM telemetry WHERE frame_id=?", (frame_id,)).fetchone()
        return dict(r) if r else None

    def nearest_telemetry(self, drone_id: str, ts: str, tolerance_s: int) -> Optional[dict]:
        t0 = parse_ts(ts)
        from datetime import timedelta
        lo = (t0 - timedelta(seconds=tolerance_s)).strftime("%Y-%m-%dT%H:%M:%S")
        hi = (t0 + timedelta(seconds=tolerance_s)).strftime("%Y-%m-%dT%H:%M:%S")
        rows = self.telemetry_between(drone_id, lo, hi)
        if not rows:
            return None
        return min(rows, key=lambda r: abs((parse_ts(r["timestamp"]) - t0).total_seconds()))

    def drone_ids(self) -> list[str]:
        with self.conn() as c:
            a = {r[0] for r in c.execute("SELECT DISTINCT drone_id FROM telemetry")}
            b = {r[0] for r in c.execute("SELECT DISTINCT drone_id FROM frames")}
        return sorted(a | b)

    # -------------------------------------------------------------- detections
    def replace_detections(self, frame_id: str, dets: Sequence[dict]) -> None:
        cols = ["detection_id", "frame_id", "class_name", "confidence", "x1", "y1", "x2", "y2",
                "low_confidence", "appearance_json", "model"]
        with self.conn() as c:
            c.execute("DELETE FROM detections WHERE frame_id=?", (frame_id,))
            for d in dets:
                c.execute(f"INSERT INTO detections({','.join(cols)}) VALUES({','.join('?'*len(cols))})",
                          [d.get(k) for k in cols])

    def get_detections(self, frame_id: str) -> list[dict]:
        with self.conn() as c:
            return self._rows(c.execute("SELECT * FROM detections WHERE frame_id=? ORDER BY detection_id", (frame_id,)))

    def get_detection(self, detection_id: str) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM detections WHERE detection_id=?", (detection_id,)).fetchone()
        return dict(r) if r else None

    def detections_by_class(self, class_name: str, exclude_frame: str | None = None) -> list[dict]:
        sql = ("SELECT d.*, f.timestamp AS frame_ts FROM detections d JOIN frames f USING(frame_id) "
               "WHERE d.class_name=?")
        p: list[Any] = [class_name]
        if exclude_frame:
            sql += " AND d.frame_id<>?"; p.append(exclude_frame)
        with self.conn() as c:
            return self._rows(c.execute(sql, p))

    # ------------------------------------------------------------------ events
    def replace_events(self, frame_id: str, events: Sequence[dict]) -> None:
        cols = ["event_id", "frame_id", "timestamp", "event_type", "object_category", "description",
                "camera_zone", "drone_lat", "drone_lon", "drone_alt", "confidence", "evidence_image",
                "detection_id", "source", "low_confidence", "telemetry_available", "notes"]
        with self.conn() as c:
            c.execute("DELETE FROM events WHERE frame_id=?", (frame_id,))
            for e in events:
                c.execute(f"INSERT INTO events({','.join(cols)}) VALUES({','.join('?'*len(cols))})",
                          [e.get(k) for k in cols])

    def get_event(self, event_id: str) -> Optional[dict]:
        with self.conn() as c:
            r = c.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone()
        return dict(r) if r else None

    def get_events_by_ids(self, ids: Sequence[str]) -> list[dict]:
        if not ids:
            return []
        with self.conn() as c:
            return self._rows(c.execute(
                f"SELECT * FROM events WHERE event_id IN ({','.join('?'*len(ids))}) ORDER BY timestamp", list(ids)))

    def search_events(self, object_category: str | Sequence[str] | None = None,
                      camera_zone: str | None = None, event_type: str | Sequence[str] | None = None,
                      start: str | None = None, end: str | None = None, frame_id: str | None = None,
                      text: str | None = None, min_confidence: float | None = None,
                      include_low_confidence: bool = True, limit: int | None = 500,
                      newest_first: bool = False, tod_from: str | None = None,
                      tod_to: str | None = None) -> list[dict]:
        q, p = ["1=1"], []

        def _in(col, val):
            vals = [val] if isinstance(val, str) else list(val)
            q.append(f"{col} IN ({','.join('?'*len(vals))})"); p.extend(vals)

        if object_category: _in("object_category", object_category)
        if event_type: _in("event_type", event_type)
        if camera_zone: q.append("camera_zone=?"); p.append(camera_zone)
        if start: q.append("timestamp>=?"); p.append(start)
        if end: q.append("timestamp<=?"); p.append(end)
        if frame_id: q.append("frame_id=?"); p.append(frame_id)
        if text: q.append("(description LIKE ? OR notes LIKE ?)"); p.extend([f"%{text}%"] * 2)
        if min_confidence is not None: q.append("confidence>=?"); p.append(min_confidence)
        if not include_low_confidence: q.append("low_confidence=0")
        if tod_from and tod_to:   # time-of-day window 'HH:MM'; wraps past midnight if from > to
            if tod_from <= tod_to:
                q.append("substr(timestamp,12,5) BETWEEN ? AND ?")
            else:
                q.append("(substr(timestamp,12,5) >= ? OR substr(timestamp,12,5) <= ?)")
            p.extend([tod_from, tod_to])
        order = "DESC" if newest_first else "ASC"
        sql = f"SELECT * FROM events WHERE {' AND '.join(q)} ORDER BY timestamp {order}, event_id"
        if limit: sql += f" LIMIT {int(limit)}"
        with self.conn() as c:
            return self._rows(c.execute(sql, p))

    def all_events(self) -> list[dict]:
        return self.search_events(limit=None)

    # ---------------------------------------------------------- associations
    def replace_associations_for_frame(self, frame_id: str, assocs: Sequence[dict]) -> None:
        cols = ["detection_a", "detection_b", "frame_a", "frame_b", "category", "method",
                "similarity", "confidence_label", "notes"]
        with self.conn() as c:
            c.execute("DELETE FROM associations WHERE frame_a=? OR frame_b=?", (frame_id, frame_id))
            for a in assocs:
                c.execute(f"INSERT OR IGNORE INTO associations({','.join(cols)}) VALUES({','.join('?'*len(cols))})",
                          [a.get(k) for k in cols])

    def list_associations(self, category: str | Sequence[str] | None = None) -> list[dict]:
        sql, p = ("SELECT a.*, fa.timestamp AS ts_a, fb.timestamp AS ts_b, fa.camera_zone AS zone_a, "
                  "fb.camera_zone AS zone_b FROM associations a "
                  "JOIN frames fa ON fa.frame_id=a.frame_a JOIN frames fb ON fb.frame_id=a.frame_b"), []
        if category:
            vals = [category] if isinstance(category, str) else list(category)
            sql += f" WHERE a.category IN ({','.join('?'*len(vals))})"; p = vals
        sql += " ORDER BY fa.timestamp"
        with self.conn() as c:
            return self._rows(c.execute(sql, p))

    def associations_for_detection(self, detection_id: str) -> list[dict]:
        with self.conn() as c:
            return self._rows(c.execute(
                "SELECT * FROM associations WHERE detection_a=? OR detection_b=? ORDER BY similarity DESC",
                (detection_id, detection_id)))

    # ------------------------------------------------------------------ alerts
    def upsert_alert(self, a: dict, now: str) -> str:
        """Insert a new alert, or refresh an OPEN alert with the same dedupe_key.
        Acknowledged/resolved alerts are never modified or re-opened by the engine."""
        with self.conn() as c:
            ex = c.execute("SELECT * FROM alerts WHERE dedupe_key=?", (a["dedupe_key"],)).fetchone()
            if ex is None:
                c.execute("INSERT INTO alerts(alert_id,dedupe_key,severity,event_type,timestamp,location,"
                          "explanation,evidence_frames,rule,recommended_action,status,created_at,updated_at) "
                          "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          [a["alert_id"], a["dedupe_key"], a["severity"], a["event_type"], a["timestamp"],
                           a["location"], a["explanation"], json.dumps(a["evidence_frames"]), a["rule"],
                           a["recommended_action"], "open", now, now])
                return "created"
            if ex["status"] != "open":
                return "unchanged"
            new_ev = json.dumps(a["evidence_frames"])
            if (ex["explanation"], ex["evidence_frames"], ex["severity"]) == (a["explanation"], new_ev, a["severity"]):
                return "unchanged"
            c.execute("UPDATE alerts SET severity=?, explanation=?, evidence_frames=?, timestamp=?, updated_at=? "
                      "WHERE alert_id=?", [a["severity"], a["explanation"], new_ev, a["timestamp"], now, ex["alert_id"]])
            return "updated"

    def list_alerts(self, severity: str | Sequence[str] | None = None, status: str | Sequence[str] | None = None,
                    rule: str | None = None, limit: int | None = None) -> list[dict]:
        q, p = ["1=1"], []
        for col, val in (("severity", severity), ("status", status)):
            if val:
                vals = [val] if isinstance(val, str) else list(val)
                q.append(f"{col} IN ({','.join('?'*len(vals))})"); p.extend(vals)
        if rule: q.append("rule=?"); p.append(rule)
        sql = (f"SELECT * FROM alerts WHERE {' AND '.join(q)} ORDER BY "
               "CASE severity WHEN 'critical' THEN 4 WHEN 'high' THEN 3 WHEN 'medium' THEN 2 WHEN 'low' THEN 1 ELSE 0 END DESC, "
               "timestamp DESC")
        if limit: sql += f" LIMIT {int(limit)}"
        with self.conn() as c:
            rows = self._rows(c.execute(sql, p))
        for r in rows:
            r["evidence_frames"] = json.loads(r["evidence_frames"] or "[]")
        return rows

    def get_alert(self, alert_id: str) -> Optional[dict]:
        rows = [a for a in self.list_alerts() if a["alert_id"] == alert_id]
        return rows[0] if rows else None

    def set_alert_status(self, alert_id: str, status: str, now: str, note: str | None = None) -> bool:
        col = {"acknowledged": "acknowledged_at", "resolved": "resolved_at"}.get(status)
        if status not in ("open", "acknowledged", "resolved"):
            raise ValueError(f"Invalid alert status: {status}")
        with self.conn() as c:
            sets, p = ["status=?", "updated_at=?"], [status, now]
            if col: sets.append(f"{col}=?"); p.append(now)
            if note is not None: sets.append("note=?"); p.append(note)
            cur = c.execute(f"UPDATE alerts SET {','.join(sets)} WHERE alert_id=?", [*p, alert_id])
            return cur.rowcount > 0

    # ------------------------------------------------------------------- stats
    def counts(self) -> dict:
        with self.conn() as c:
            g = lambda sql: c.execute(sql).fetchone()[0]
            return {
                "frames": g("SELECT COUNT(*) FROM frames"),
                "frames_processed": g("SELECT COUNT(*) FROM frames WHERE processing_status='processed'"),
                "detections": g("SELECT COUNT(*) FROM detections"),
                "events": g("SELECT COUNT(*) FROM events"),
                "object_events": g("SELECT COUNT(*) FROM events WHERE event_type='object_observed'"),
                "telemetry": g("SELECT COUNT(*) FROM telemetry"),
                "alerts": g("SELECT COUNT(*) FROM alerts"),
                "alerts_active": g("SELECT COUNT(*) FROM alerts WHERE status<>'resolved'"),
                "alerts_critical_active": g("SELECT COUNT(*) FROM alerts WHERE severity='critical' AND status<>'resolved'"),
                "associations": g("SELECT COUNT(*) FROM associations"),
            }
