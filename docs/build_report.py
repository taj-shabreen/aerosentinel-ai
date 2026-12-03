"""Builds docs/technical_report.pdf. Measured numbers are read from the live SQLite DB (after `python main.py demo`)
and from docs/test_results.txt (pytest -v output). Nothing numeric is hard-coded."""
import json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether

from config import get_settings
from src.alerts.rules import RULE_CATALOG
from src.indexing.repository import Repository
from src.utils.evaluation import evaluate

s = get_settings()
repo = Repository(s.db_path)
counts = repo.counts()
ev = evaluate(repo, s.scenarios_dir / "warehouse_demo_ground_truth.json")
alerts = repo.list_alerts()
tr = (ROOT / "docs" / "test_results.txt").read_text()
passed, failed = len(re.findall(r"PASSED", tr)), len(re.findall(r"FAILED|ERROR", tr))
per_file = Counter(m.group(1) for line in tr.splitlines() if "PASSED" in line
                   for m in [re.match(r"tests/(test_\w+)\.py::", line)] if m)
assert sum(per_file.values()) == passed, (sum(per_file.values()), passed)   # per-module counts must add up

st = getSampleStyleSheet()
NAVY, CYAN = colors.HexColor("#0b1b33"), colors.HexColor("#0e7490")
H1 = ParagraphStyle("H1", parent=st["Heading1"], textColor=NAVY, fontSize=17, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=st["Heading2"], textColor=CYAN, fontSize=12, spaceBefore=8, spaceAfter=4)
B = ParagraphStyle("B", parent=st["BodyText"], fontSize=9.2, leading=12.8, spaceAfter=4)
SM = ParagraphStyle("SM", parent=B, fontSize=7.8, leading=10)
BUL = ParagraphStyle("BUL", parent=B, leftIndent=12, bulletIndent=2, spaceAfter=2)
P = lambda t, s_=B: Paragraph(t, s_)
bul = lambda items: [Paragraph(i, BUL, bulletText="-") for i in items]


def table(rows, widths, head=True, font=7.8):
    rows = [[Paragraph(str(c), SM) if not isinstance(c, Paragraph) else c for c in r] for r in rows]
    t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
    sty = [("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#94a3b8")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if head:
        sty += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0"))]
    t.setStyle(TableStyle(sty))
    return t


W = 180 * mm
S = []
S += [Paragraph("AeroSentinel AI", ParagraphStyle("T", parent=H1, fontSize=26, textColor=NAVY, spaceAfter=0)),
      Paragraph("Intelligent Drone Security Analyst - Technical Report", ParagraphStyle("T2", parent=H2, fontSize=14)),
      P("FlytBase AI Engineer assignment. Image-based prototype: each image is a simulated drone camera frame. "
        "This report distinguishes <b>implemented and verified</b> functionality from <b>untested</b> and <b>future</b> work."),
      Spacer(1, 4)]

S += [Paragraph("1. Problem statement", H1),
      P("A docked drone patrols a fixed property. The assignment asks for a prototype that (1) processes simulated telemetry and frames, "
        "(2) identifies objects/events and logs them with context, (3) raises rule-based alerts, and (4) indexes frames so they can be queried by time or object. "
        "Per the project scope, AeroSentinel uses discrete images instead of video, with simulated telemetry; there is no live drone integration."),
      P("<b>Value to property owners:</b> automated, evidence-backed monitoring that surfaces events needing human attention (restricted-zone presence, "
        "possible loitering, night activity, repeated vehicle appearances, drone health problems) and lets a security manager ask questions about what was observed, "
        "with every answer traceable to frame IDs and timestamps.")]

S += [Paragraph("2. Feature specification", H1),
      Paragraph("Key requirements", H2)]
S += bul(["<b>R1 Grounded perception:</b> detect person/car/truck/bus/bicycle/motorcycle with YOLO; add contextual understanding with Gemini; never invent objects; report uncertainty.",
          "<b>R2 Queryable index:</b> every frame searchable by frame ID, timestamp, object category, camera zone and event type (SQLite), with semantic recall (ChromaDB).",
          "<b>R3 Defensible alerts:</b> deterministic rules with severity, explanation, evidence frames, triggered rule and recommended <i>human</i> action; no duplicates; acknowledge/resolve workflow.",
          "<b>R4 Safe assistant:</b> an agent that answers only from stored records via read-only tools, cites frame IDs and timestamps, and cannot take real-world action.",
          "<b>R5 Honest operation:</b> handle invalid images, API failures, missing keys, low-confidence detections and missing telemetry visibly."])

S += [KeepTogether([Paragraph("3. Architecture", H1), Image(str(ROOT / "docs" / "architecture.png"), width=W, height=W * 0.545)]),
      P("<b>Flow.</b> Ingestion validates a frame (format, size, decodability, zone, timestamp), hashes it (SHA-256 de-duplication) and assigns a frame ID "
        "<font face='Courier'>FRM-YYYYMMDD-HHMMSS-XXXXXX</font>. YOLO produces detections; Gemini independently produces a structured scene description. Python cross-checks the two, "
        "joins the nearest telemetry sample (tolerance 45 s) and writes events, detections and associations to SQLite, the semantic text to ChromaDB, and an evidence package "
        "(original, annotated image, detections.json, description.json) to disk. The rule engine evaluates stored data into alerts; the agent tools read SQLite/ChromaDB; Streamlit renders everything."),
      P("<b>Why this split.</b> Detection and interpretation have different failure modes. Keeping Gemini blind to YOLO output means disagreement is informative: the extractor records "
        "'Gemini-only (unverified)' objects instead of silently trusting either model, and Gemini cannot create object events.")]

S += [Paragraph("4. Model and tool selection", H1),
      table([["Choice", "Why", "Trade-off"],
             ["Ultralytics YOLOv8n (pretrained COCO)", "Fast on CPU, pretrained on all six target classes, bounding boxes + confidence, no training data needed.", "Smallest YOLOv8 variant: misses small/dark/partial objects. Larger weights are a config change."],
             ["Gemini Vision (configurable model, default gemini-2.5-flash)", "Strong multimodal understanding; JSON-mode output; configurable via GEMINI_VISION_MODEL.", "Needs network + key; non-deterministic; verified here only with stubs (see Section 9)."],
             ["Appearance association (HSV histogram + shape)", "Still images have no temporal continuity, so tracker IDs do not apply. Similarity is cheap, explainable and labelled as such.", "Cannot distinguish similar-coloured vehicles; never an identity claim."],
             ["SQLite", "Zero-ops, transactional, SQL filters for exact queries.", "Single-writer; not for multi-site scale."],
             ["ChromaDB (hash embeddings by default)", "Local semantic recall; hash embeddings work offline and deterministically.", "Hash embeddings are lexical; 'chroma_default' (MiniLM) improves semantics but downloads a model."],
             ["LangChain tool calling (no LangGraph)", "Bounded loop (max 6 steps) is simple, explainable and testable with a scripted model.", "No graph features (branching/persistence). LangGraph left for future work."]],
            [42 * mm, 74 * mm, 64 * mm])]

S += [Paragraph("5. Data handling", H1)]
S += bul(["<b>Ingestion checks:</b> extension (jpg/jpeg/png), size limit (10 MB default), Pillow verify + OpenCV decode, real format must be JPEG/PNG, minimum 64 px side, known camera zone, parseable timestamp. Rejections return user-safe messages.",
          "<b>De-duplication:</b> SHA-256 of file content; identical content returns the existing frame ID.",
          "<b>Telemetry:</b> drone ID, timestamp, lat/lon, altitude, battery, status, speed, signal flag. Validation raises on non-numeric/invalid values; <i>anomalies</i> (out-of-range, missing) are reported but stored. A deterministic simulator generates patrols with altitude spikes and link-loss gaps.",
          "<b>Ground truth separation:</b> labels live in <font face='Courier'>data/scenarios/*_ground_truth.json</font>, read only by the evaluator; a test asserts the pipeline source never references ground truth.",
          "<b>Secrets:</b> API key only from environment / .env (git-ignored); marked <font face='Courier'>repr=False</font> so it never prints.",
          "<b>Demo data:</b> eight frames derived (flip, brightness, crop, contrast) from two generic Ultralytics sample photos, plus 81 simulated telemetry samples. These are <b>not aerial warehouse images</b>."])

S += [Paragraph("6. Agent design", H1),
      P("The agent is a tool-using analyst, not a chat wrapper. Seven read-only tools return JSON that always carries frame IDs and timestamps: "
        "<font face='Courier'>search_events, get_frame_details, get_vehicle_history, get_zone_activity, get_telemetry_history, get_security_alerts, generate_session_summary</font>."),
      P("<b>Mode 1 - Gemini + LangChain:</b> the model chooses tools; a bounded loop executes them and feeds results back. The system prompt requires grounding, frame/timestamp citations, "
        "no identity/entry/exit/repeat claims without support, and advisory-only behaviour. Tool errors and unknown tool names are contained and returned to the model. "
        "<b>Mode 2 - offline router:</b> if no key is set or the LLM call fails, a deterministic keyword router calls the same tools and formats stored records. It is clearly labelled in the UI and answers are tagged with the mode that really produced them."),
      P("<b>Safety:</b> no tool can control a drone, contact anyone or modify alerts; a test asserts tool names contain no action verbs. Structured JSON logging is written to <font face='Courier'>data/logs</font>.")]

S += [Paragraph("7. Security rules", H1),
      table([["Rule", "Logic (deterministic Python over SQLite)", "Severity"],
             ["restricted_zone_activity", "Person/vehicle (conf >= 0.40) in Restricted Zone, one alert per frame.", "high; critical at night"],
             ["potential_loitering", ">= 3 distinct frames with person detections in one zone, span >= 120 s, consecutive gap <= 900 s. Never from a single image.", "medium; high at night / restricted"],
             ["repeated_vehicle_observation", "Vehicle detections linked by 'possible_match' appearance similarity (>= 0.80) in >= 2 frames >= 300 s apart. Worded as similarity, not identity.", "low; medium if restricted"],
             ["night_activity", "Person/vehicle outside Restricted Zone between 22:00 and 05:00.", "medium"],
             ["low_battery", "Battery <= 30% (warning) / <= 15% (critical), grouped into runs.", "medium / critical"],
             ["unsafe_altitude", "Airborne status with altitude > 120 m or < 5 m. Docked/landed samples ignored.", "high"],
             ["telemetry_loss", "Gap > 180 s after a sample taken while airborne; or a frame with no matching telemetry not already covered by a gap.", "high / low"]],
            [42 * mm, 105 * mm, 33 * mm]),
      P("All thresholds are fields of <font face='Courier'>config.Settings</font>. Alert IDs derive from a stable dedupe key; an open alert is refreshed when evidence grows, "
        "acknowledged/resolved alerts are never modified or re-opened by the engine.")]

S += [Paragraph("8. Testing and results (measured)", H1),
      P(f"<b>Automated tests:</b> {passed} passed, {failed} failed (log: <font face='Courier'>docs/test_results.txt</font>)."),
      table([["Test module", "Tests passed", "Covers"]] + [[k + ".py", v, c] for k, v, c in [
          ("test_ingestion", per_file["test_ingestion"], "formats, sizes, corrupt files, zones, duplicates, metadata, telemetry"),
          ("test_telemetry", per_file["test_telemetry"], "validation, anomalies, simulator gaps/spikes, nearest-match"),
          ("test_vision", per_file["test_vision"], "annotation, JSON normalisation, missing key, API failure/retry, reconcile"),
          ("test_events_association", per_file["test_events_association"], "event fields, low-confidence, Gemini-only handling, association"),
          ("test_indexing_memory", per_file["test_indexing_memory"], "SQL search dimensions, time windows, ChromaDB retrieval/reset"),
          ("test_rules", per_file["test_rules"], "each rule, edge cases, dedupe, lifecycle"),
          ("test_agent", per_file["test_agent"], "tools, 7 required questions, LLM loop (scripted), fallback, bounds"),
          ("test_service_integration", per_file["test_service_integration"], "pipeline, evidence, failures, idempotency, reports, REAL YOLO"),
          ("test_dashboard", per_file["test_dashboard"], "all 7 pages via AppTest on real-pipeline data; ack/resolve; empty states")]],
            [48 * mm, 22 * mm, 110 * mm]),
      Paragraph("Real-pipeline demo run (YOLOv8n, no Gemini key)", H2),
      P(f"Database after <font face='Courier'>python main.py demo --fresh</font>: {counts['frames']} frames, {counts['detections']} detections, {counts['events']} events, "
        f"{counts['telemetry']} telemetry samples, {counts['associations']} associations, {counts['alerts']} alerts.")]
rows = [["Frame (file)", "Expected (ground truth)", "YOLO detected", "Match"]]
for r in ev["per_frame"]:
    rows.append([r["file"], json.dumps(r["expected"]), json.dumps(r["predicted_all"]), "yes" if r["exact_match"] else "NO"])
S += [table(rows, [60 * mm, 45 * mm, 55 * mm, 20 * mm]), Spacer(1, 4),
      P(f"Exact per-frame class-count match: {ev['frames_exact_count_match']}/{ev['frames_evaluated']}; object precision {ev['object_precision']}, recall {ev['object_recall']}. "
        f"Expected rules {len(ev['expected_rules'])}; triggered rules {len(ev['triggered_rules'])}; missing {ev['rules_missing'] or 'none'}; unexpected {ev['rules_unexpected'] or 'none'}."),
      P("<b>Interpretation caveat:</b> the eight frames are variants of two photographs, and the expected rules follow from how the scenario was designed. "
        "These results show the pipeline runs end to end and the rules fire where intended; they are <b>not</b> evidence of detector accuracy on real aerial footage."),
      Paragraph("Alerts produced", H2),
      table([["ID", "Severity", "Rule", "Time", "Evidence frames"]] + [[a["alert_id"], a["severity"], a["rule"], a["timestamp"], len(a["evidence_frames"])] for a in alerts],
            [28 * mm, 20 * mm, 55 * mm, 40 * mm, 37 * mm])]
loit = next((a for a in alerts if a["rule"] == "potential_loitering"), None)
if loit:
    S += [Spacer(1, 3), P(f"<b>Example alert text ({loit['alert_id']}):</b> {loit['explanation']} <i>Recommended: {loit['recommended_action']}</i>")]
ann = next(iter(sorted((s.evidence_dir).glob("*140000*/annotated.jpg"))), None)
if ann:
    S += [Spacer(1, 4), KeepTogether([Image(str(ann), width=60 * mm, height=60 * mm * 1080 / 810),
                                      P("Figure: annotated evidence for the 14:00 Parking Area frame (real YOLO output; the dashboard shows original and annotated side by side).", SM)])]
S += [Paragraph("Defects found and fixed during verification", H2)]
S += bul(["Telemetry-gap rule flagged the normal docked interval between two patrol sessions as 'telemetry loss' (false positive). Fixed: gaps count only when the drone was last seen airborne; sessions end with a docked sample.",
          "When the Gemini agent failed and the offline router answered, the answer was still labelled as the Gemini mode. Fixed and covered by a test.",
          "Ingestion could raise an unhandled error on garbage input once an optional Pillow HEIF plugin probe was triggered. Fixed by guarding the validator broadly.",
          "Scenario file paths broke when the data directory was outside the project. Fixed (paths relative to the data dir)."])

S += [Paragraph("9. Limitations", H1)]
S += bul(["<b>Gemini and LangChain-Gemini were not exercised against the live API</b> in the build environment (no outbound access to Google). They are covered by stubs/mocks and a scripted chat model; verify with your key. Model names may need updating in .env.",
          "Demo imagery is not aerial and not warehouse footage; accuracy numbers above are not generalisable. No low-light/aerial benchmark was run.",
          "The dashboard was tested programmatically (AppTest) and by booting the server (health check), but was not visually inspected in a browser or on mobile.",
          "Appearance similarity is crude; it cannot separate similar-coloured vehicles, and person associations are weaker still. No tracking, re-identification, plate reading or entry/exit inference.",
          "Counts are per-frame observations, not unique objects. Hash embeddings are lexical. YOLOv8n may miss small/dark/partial objects (one partially visible person scored only 0.26 and is flagged low-confidence).",
          "No authentication, authorisation, audit trail beyond logs, or multi-user write coordination. LangGraph is not used."])

S += [Paragraph("10. Future improvements (not implemented)", H1)]
S += bul(["Evaluate on real aerial/CCTV frames; fine-tune or swap in a larger detector; add detection of vehicle attributes (type/colour) with a VLM, verified against YOLO.",
          "Real video ingestion with tracking (e.g. ByteTrack) and re-identification so loitering and repeated-entry logic can use true tracks; video summarisation.",
          "LangGraph for explicit multi-step workflows (triage, verify, summarise) with persistence; stronger embeddings (MiniLM / Gemini embeddings).",
          "Geofenced zones from drone coordinates, scheduled-access whitelists to cut false alerts, authentication/roles, notifications to humans (sent by humans' systems, not the agent), PostgreSQL for multi-site scale."])

S += [Paragraph("11. AI-assisted development disclosure", H1),
      P("This project was designed, written and tested with <b>Claude (Anthropic)</b> acting as an AI pair-programmer, working through an instruction brief given by the project owner (stack, scope, safety rules). "
        "Claude generated the architecture, all source code, the test suite, the dashboard and this report; it also ran the tests, found the defects listed in Section 8 and fixed them. "
        "Runtime AI components are YOLOv8n (pretrained, unmodified) and, when a key is supplied, Gemini for vision and agent reasoning. Safety-critical logic (rules, alert lifecycle, grounding) is deterministic Python, not model output."),
      P("<b>Owner action required:</b> the project owner should review the code, run it with their own Gemini key, record the demo with voiceover, and edit this section to describe their own contribution accurately. "
        "Submitting AI-generated work as unaided personal work would misrepresent it, and the assignment explicitly asks candidates to document how AI tools were used.")]


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#64748b"))
    c.drawString(15 * mm, 8 * mm, "AeroSentinel AI - Technical Report"); c.drawRightString(195 * mm, 8 * mm, f"Page {d.page}")
    c.restoreState()


out = ROOT / "docs" / "technical_report.pdf"
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=16 * mm,
                  title="AeroSentinel AI - Technical Report").build(S, onFirstPage=footer, onLaterPages=footer)
print("wrote", out)
