"""Session summary, CSV and PDF report generation - all values come from SQLite."""
from __future__ import annotations

import csv
import io
from collections import Counter
from typing import Optional

from config import VEHICLE_CLASSES
from src.indexing.repository import Repository


def session_summary(repo: Repository, date: Optional[str] = None) -> dict:
    """date: 'YYYY-MM-DD' to restrict to one day; None = everything stored."""
    start = f"{date}T00:00:00" if date else None
    end = f"{date}T23:59:59" if date else None
    frames = repo.list_frames(start=start, end=end)
    ev = repo.search_events(start=start, end=end, limit=None)
    obj = [e for e in ev if e["event_type"] == "object_observed"]
    alerts = [a for a in repo.list_alerts() if (not date or a["timestamp"].startswith(date))]
    tel = repo.telemetry_between(start=start, end=end)
    cat = Counter(e["object_category"] for e in obj)
    zone = Counter(e["camera_zone"] for e in obj)
    veh = [e for e in obj if e["object_category"] in VEHICLE_CLASSES]
    batt = [t["battery_pct"] for t in tel if t["battery_pct"] is not None]
    alt = [t["altitude_m"] for t in tel if t["altitude_m"] is not None]
    return {
        "date": date or "all stored data",
        "first_frame": frames[0]["timestamp"] if frames else None,
        "last_frame": frames[-1]["timestamp"] if frames else None,
        "frames_total": len(frames),
        "frames_processed": sum(f["processing_status"] == "processed" for f in frames),
        "frame_ids": [f["frame_id"] for f in frames],
        "object_observations": len(obj),
        "low_confidence_observations": sum(e["low_confidence"] for e in obj),
        "by_category": dict(cat), "by_zone": dict(zone),
        "vehicle_observations": len(veh),
        "vehicle_by_category": dict(Counter(e["object_category"] for e in veh)),
        "vehicle_frames": sorted({e["frame_id"] for e in veh}),
        "events_total": len(ev), "events_by_type": dict(Counter(e["event_type"] for e in ev)),
        "alerts_total": len(alerts),
        "alerts_by_severity": dict(Counter(a["severity"] for a in alerts)),
        "alerts_by_status": dict(Counter(a["status"] for a in alerts)),
        "alerts_by_rule": dict(Counter(a["rule"] for a in alerts)),
        "telemetry_samples": len(tel),
        "battery_min": min(batt) if batt else None, "battery_max": max(batt) if batt else None,
        "altitude_max": max(alt) if alt else None, "altitude_min": min(alt) if alt else None,
        "note": ("Counts are per-frame detections (an object visible in two frames counts twice). "
                 "They are observations, not unique-object counts."),
    }


def to_csv(rows: list[dict], columns: list[str] | None = None) -> bytes:
    if not rows:
        return b""
    cols = columns or list(rows[0].keys())
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (",".join(v) if isinstance(v, list) else v) for k, v in r.items() if k in cols})
    return buf.getvalue().encode("utf-8")


def build_pdf(repo: Repository, date: Optional[str] = None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    s = session_summary(repo, date)
    st = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=st["Heading1"], textColor=colors.HexColor("#0b1b33"))
    h2 = ParagraphStyle("h2", parent=st["Heading2"], textColor=colors.HexColor("#0e7490"))
    body = ParagraphStyle("b", parent=st["BodyText"], fontSize=9, leading=12)

    def table(data, widths=None):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b1b33")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8),
                               ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#94a3b8")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    P = lambda t: Paragraph(str(t), body)
    story = [Paragraph("AeroSentinel AI - Monitoring Session Report", h1),
             P(f"Scope: {s['date']}. First frame: {s['first_frame']}. Last frame: {s['last_frame']}."), Spacer(1, 6),
             Paragraph("Session overview", h2),
             table([["Metric", "Value"], ["Frames (processed/total)", f"{s['frames_processed']}/{s['frames_total']}"],
                    ["Object observations", s["object_observations"]],
                    ["Low-confidence observations", s["low_confidence_observations"]],
                    ["Vehicle observations", f"{s['vehicle_observations']} {s['vehicle_by_category']}"],
                    ["Events", s["events_total"]], ["Alerts", s["alerts_total"]],
                    ["Battery min / max (%)", f"{s['battery_min']} / {s['battery_max']}"],
                    ["Altitude min / max (m)", f"{s['altitude_min']} / {s['altitude_max']}"]], [70 * mm, 100 * mm]),
             Spacer(1, 6), P(s["note"]), Spacer(1, 8), Paragraph("Observations by category and zone", h2),
             table([["Category", "Count"]] + [[k, v] for k, v in sorted(s["by_category"].items())] or [["-", "-"]]),
             Spacer(1, 4), table([["Zone", "Count"]] + [[k, v] for k, v in sorted(s["by_zone"].items())]),
             Spacer(1, 8), Paragraph("Alerts", h2)]
    alerts = repo.list_alerts()
    if alerts:
        rows = [["ID", "Severity", "Rule", "Time", "Status", "Frames"]] + [
            [a["alert_id"], a["severity"], a["rule"], a["timestamp"], a["status"], P(", ".join(a["evidence_frames"]))]
            for a in alerts]
        story.append(table(rows, [22 * mm, 18 * mm, 40 * mm, 32 * mm, 20 * mm, 50 * mm]))
        story += [Spacer(1, 6), Paragraph("Alert explanations", h2)]
        for a in alerts:
            story.append(P(f"<b>{a['alert_id']}</b> [{a['severity']}] {a['explanation']} <i>Recommended: {a['recommended_action']}</i>"))
            story.append(Spacer(1, 3))
    else:
        story.append(P("No alerts recorded."))
    story += [Spacer(1, 8), P("<i>All AI outputs are advisory and must be verified by a human. "
                              "The system does not control drones or contact authorities.</i>")]
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm,
                      bottomMargin=15 * mm, title="AeroSentinel AI Session Report").build(story)
    return buf.getvalue()
