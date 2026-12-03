from datetime import date, time
import pandas as pd
import streamlit as st
from config import CAMERA_ZONES, TARGET_CLASSES
from dashboard import theme
from dashboard.state import img

EVENT_TYPES = ["object_observed", "frame_observation", "ai_scene_concern", "telemetry_missing"]


def render(svc):
    theme.page_header("Event Intelligence", "Search the structured event history (SQLite) and semantic memory (ChromaDB).")
    frames = svc.repo.list_frames()
    if not frames:
        st.caption("No data yet - load the sample scenario from the sidebar.")
        return
    lo, hi = date.fromisoformat(frames[0]["timestamp"][:10]), date.fromisoformat(frames[-1]["timestamp"][:10])
    tab_s, tab_a, tab_h = st.tabs(["Search events", "Object associations", "Observation history"])
    with tab_s:
        f1, f2, f3 = st.columns(3)
        rng = f1.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
        tod = f2.slider("Time of day", time(0, 0), time(23, 59), (time(0, 0), time(23, 59)), step=None, format="HH:mm")
        text = f3.text_input("Free text / semantic query", placeholder="e.g. truck near loading bay")
        g1, g2, g3 = st.columns(3)
        cats = g1.multiselect("Object", list(TARGET_CLASSES) + ["scene", "telemetry"])
        zones = g2.multiselect("Location", list(CAMERA_ZONES))
        types = g3.multiselect("Event category", EVENT_TYPES, default=["object_observed"])
        hide_low = st.checkbox("Hide low-confidence detections", False)
        start = f"{rng[0]}T00:00:00" if isinstance(rng, tuple) and len(rng) >= 1 else None
        end = f"{rng[-1]}T23:59:59" if isinstance(rng, tuple) and len(rng) >= 1 else None
        full_day = tod == (time(0, 0), time(23, 59))
        rows = []
        for z in (zones or [None]):
            rows += svc.repo.search_events(object_category=cats or None, camera_zone=z, event_type=types or None,
                                           start=start, end=end, include_low_confidence=not hide_low, limit=None,
                                           tod_from=None if full_day else tod[0].strftime("%H:%M"),
                                           tod_to=None if full_day else tod[1].strftime("%H:%M"))
        sem_note = ""
        if text.strip():
            hits = svc.memory.query(text, n=15)
            ids = {h["event_id"] for h in hits}
            sem = [r for r in rows if r["event_id"] in ids]
            lit = [r for r in rows if text.lower() in (r["description"] or "").lower()]
            rows = list({r["event_id"]: r for r in sem + lit}.values())
            sem_note = f" (text match + top semantic hits, backend: {svc.memory.backend})"
        rows.sort(key=lambda r: r["timestamp"])
        st.markdown(f"**{len(rows)} event(s)**{sem_note}")
        if not rows:
            theme.note("No events match the current filters.")
            return
        df = pd.DataFrame(rows)
        st.dataframe(df[["timestamp", "frame_id", "event_type", "object_category", "camera_zone", "confidence", "low_confidence", "description"]],
                     width="stretch", hide_index=True)
        pick = st.selectbox("Open event evidence", [r["event_id"] for r in rows],
                            format_func=lambda i: next(f"{r['timestamp']} | {r['object_category']} | {r['frame_id']}" for r in rows if r["event_id"] == i))
        ev = svc.repo.get_event(pick)
        a, b = st.columns([3, 2])
        with a:
            img(ev["evidence_image"], f"{ev['frame_id']} - annotated evidence")
        with b:
            st.markdown(f"**{theme.esc(ev['event_type'])}** - {theme.esc(ev['object_category'])} in {theme.esc(ev['camera_zone'])}")
            st.write(ev["description"])
            st.caption(f"Drone position: {ev['drone_lat']}, {ev['drone_lon']} @ {ev['drone_alt']} m" if ev["drone_lat"] else "Drone position unknown (no telemetry)")
            if ev["notes"]:
                st.caption(ev["notes"])
            if ev["detection_id"]:
                st.markdown("**Object association (appearance similarity, not identity)**")
                al = svc.repo.associations_for_detection(ev["detection_id"])
                if al:
                    st.dataframe(pd.DataFrame(al)[["frame_a", "frame_b", "category", "similarity", "confidence_label", "method"]],
                                 width="stretch", hide_index=True)
                else:
                    st.caption("No similar detections in other frames.")
    with tab_a:
        theme.note("Associations are computed from colour-histogram and shape similarity between same-class detections in "
                   "<b>different</b> frames. <b>possible_match</b> and <b>weak_similarity</b> are NOT identity claims.", "info")
        al = svc.repo.list_associations()
        if al:
            df = pd.DataFrame(al)[["category", "frame_a", "ts_a", "zone_a", "frame_b", "ts_b", "zone_b", "similarity", "confidence_label"]]
            lab = st.multiselect("Confidence label", ["possible_match", "weak_similarity"], default=["possible_match"])
            cat = st.multiselect("Category", sorted(df["category"].unique()))
            if lab: df = df[df["confidence_label"].isin(lab)]
            if cat: df = df[df["category"].isin(cat)]
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.caption("No associations stored.")
    with tab_h:
        obj = pd.DataFrame(svc.repo.search_events(event_type="object_observed", limit=None))
        if obj.empty:
            st.caption("No object observations.")
        else:
            piv = obj.groupby(["camera_zone", "object_category"]).size().unstack(fill_value=0)
            st.markdown("**Observations per zone and category**")
            st.dataframe(piv, width="stretch")
            st.markdown("**Frames per zone**")
            st.dataframe(pd.DataFrame(frames).groupby("camera_zone").size().rename("frames"), width="stretch")
