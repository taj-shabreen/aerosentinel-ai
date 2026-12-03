import json
from datetime import datetime, timedelta
import pandas as pd
import streamlit as st
from config import CAMERA_ZONES
from dashboard import theme
from dashboard.state import img
from src.telemetry.models import TelemetryRecord, TelemetryValidationError, VALID_STATUSES


def render(svc):
    theme.page_header("Image Analysis", "Each uploaded image is one simulated drone camera frame: assign time, zone and telemetry, then process.")
    if not svc.settings.has_gemini_key:
        theme.note("<b>Gemini key not set.</b> YOLO detection, evidence, events and rules still run; contextual scene "
                   "descriptions are skipped. Set <code>GEMINI_API_KEY</code> in <code>.env</code> to enable them.")
    up_tab, review_tab = st.tabs(["Upload & process", "Review processed frames"])
    with up_tab:
        files = st.file_uploader("Drone camera frames (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        c1, c2, c3 = st.columns(3)
        d = c1.date_input("Date of first frame", datetime(2026, 12, 2))
        t = c2.time_input("Time of first frame", datetime(2026, 12, 2, 14, 0).time(), step=60)
        step = c3.number_input("Minutes between frames", 1, 240, 5)
        drone = st.text_input("Drone ID", "DRN-01")
        mode = st.radio("Telemetry", ["Match from stored telemetry stream (nearest sample)", "Enter manually per frame"],
                        horizontal=True)
        if files:
            start = datetime.combine(d, t)
            base = pd.DataFrame([{
                "file": f.name, "timestamp": (start + timedelta(minutes=i * step)).strftime("%Y-%m-%dT%H:%M:%S"),
                "camera_zone": CAMERA_ZONES[i % len(CAMERA_ZONES)], "battery_pct": 80.0, "altitude_m": 30.0,
                "latitude": 12.9, "longitude": 77.6, "status": "patrolling"} for i, f in enumerate(files)])
            cfg = {"file": st.column_config.TextColumn(disabled=True),
                   "camera_zone": st.column_config.SelectboxColumn(options=list(CAMERA_ZONES), required=True),
                   "status": st.column_config.SelectboxColumn(options=list(VALID_STATUSES))}
            manual = mode.startswith("Enter")
            cols = list(base.columns) if manual else ["file", "timestamp", "camera_zone"]
            edited = st.data_editor(base[cols], column_config=cfg, hide_index=True, width="stretch", key="frame_editor")
            if st.button("Process frames", type="primary"):
                _process(svc, files, edited, drone, manual)
    with review_tab:
        _review(svc)


def _process(svc, files, edited, drone, manual):
    results, ids = [], []
    bar = st.progress(0.0, text="Ingesting...")
    with st.spinner("Detecting objects and analysing frames..."):
        for i, (f, (_, row)) in enumerate(zip(files, edited.iterrows())):
            tel = None
            if manual:
                try:
                    tel = TelemetryRecord(drone, row["timestamp"], row["latitude"], row["longitude"], row["altitude_m"],
                                          row["battery_pct"], row["status"], source="manual")
                except TelemetryValidationError as e:
                    results.append({"file": f.name, "result": f"rejected: telemetry invalid ({e})"})
                    continue
            r = svc.ingestor.ingest_bytes(f.getvalue(), f.name, row["timestamp"], row["camera_zone"], drone, tel)
            results.append({"file": f.name, "result": f"{r.status}: {r.message}", "frame_id": r.frame_id})
            if r.ok:
                ids.append(r.frame_id)
            bar.progress((i + 1) / len(files), text=f"Ingested {i + 1}/{len(files)}")
        for j, fid in enumerate(ids, 1):
            out = svc.process_frame(fid)
            results_row = next(x for x in results if x.get("frame_id") == fid)
            results_row["processing"] = out["status"] + (f" - {out['error']}" if out.get("error") else "")
            results_row["gemini"] = out.get("gemini_status")
            bar.progress(j / max(len(ids), 1), text=f"Processed {j}/{len(ids)}")
        stats = svc.run_rules() if ids else None
    bar.empty()
    st.dataframe(pd.DataFrame(results), width="stretch", hide_index=True)
    bad = [r for r in results if r["result"].startswith(("rejected", "duplicate"))]
    if bad:
        theme.note(f"{len(bad)} file(s) were not added (invalid, too large, or duplicates) - see table.", "")
    if stats is not None:
        theme.note(f"Rules re-evaluated: {stats['created']} new, {stats['updated']} updated alerts.", "info")
    if ids:
        st.session_state["review_frame"] = ids[-1]


def _review(svc):
    frames = [f for f in svc.repo.list_frames() if f["processing_status"] in ("processed", "failed")]
    if not frames:
        st.caption("No processed frames yet.")
        return
    labels = {f["frame_id"]: f"{f['timestamp']}  |  {f['camera_zone']}  |  {f['frame_id']}" for f in frames}
    ids = list(labels)
    default = ids.index(st.session_state["review_frame"]) if st.session_state.get("review_frame") in ids else 0
    fid = st.selectbox("Frame", ids, index=default, format_func=labels.get)
    f = svc.repo.get_frame(fid)
    if f["processing_status"] == "failed":
        theme.note(f"Processing failed: {theme.esc(f['error_message'])}", "bad")
        return
    a, b = st.columns(2)
    with a:
        st.markdown("**Original**"); img(f["stored_path"])
    with b:
        st.markdown("**Annotated (YOLO)**"); img(f["annotated_path"])
    dets = svc.repo.get_detections(fid)
    t1, t2, t3, t4 = st.tabs(["YOLO detections", "Gemini description", "Extracted events", "Telemetry"])
    with t1:
        if dets:
            df = pd.DataFrame(dets)[["detection_id", "class_name", "confidence", "x1", "y1", "x2", "y2", "low_confidence"]].round(2)
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.caption("No target objects detected.")
    with t2:
        st.caption(f"Status: {f['gemini_status']}")
        an = json.loads(f["analysis_json"] or "{}")
        if f["gemini_status"] == "ok":
            st.write(an.get("scene_description") or "-")
            c1, c2 = st.columns(2)
            c1.markdown("**Objects**"); c1.write(an.get("objects") or "-")
            c1.markdown("**Activities**"); c1.write(an.get("activities") or "-")
            c2.markdown("**Potential concerns (unverified)**"); c2.write(an.get("potential_security_concerns") or "-")
            c2.markdown("**Visual uncertainties**"); c2.write(an.get("visual_uncertainties") or "-")
        else:
            theme.note(f"No Gemini description for this frame: {theme.esc(f['error_message'] or f['gemini_status'])}")
    with t3:
        ev = svc.repo.search_events(frame_id=fid, limit=None)
        st.dataframe(pd.DataFrame(ev)[["event_id", "event_type", "object_category", "confidence", "camera_zone",
                                       "drone_lat", "drone_lon", "drone_alt", "description"]], width="stretch", hide_index=True)
    with t4:
        tel = svc.repo.telemetry_for_frame(fid) or svc.repo.nearest_telemetry(
            f["drone_id"], f["timestamp"], svc.settings.telemetry_match_tolerance_s)
        if tel:
            st.dataframe(pd.DataFrame([tel]).drop(columns=["id"]), width="stretch", hide_index=True)
        else:
            theme.note("No telemetry matched this frame; position and battery are unknown.")
