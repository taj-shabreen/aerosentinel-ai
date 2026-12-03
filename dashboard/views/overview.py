import altair as alt
import pandas as pd
import streamlit as st
from dashboard import theme
from dashboard.state import load_sample


def render(svc):
    theme.page_header("Operations Overview", "Live view of stored frames, detections, events and alerts (all values read from SQLite).")
    c = svc.repo.counts()
    if c["frames"] == 0:
        theme.note("No data yet. Load the bundled warehouse scenario or upload images under <b>Image Analysis</b>.", "info")
        if st.button("Load sample scenario", type="primary"):
            with st.spinner("Running YOLO on sample frames..."):
                load_sample(svc)
            st.rerun()
        return
    tel = svc.repo.telemetry_between()
    last = tel[-1] if tel else None
    crit = c["alerts_critical_active"]
    theme.kpi_row([
        ("Frames processed", f"{c['frames_processed']}/{c['frames']}", "ingested / processed", "accent"),
        ("Objects detected", c["object_events"], f"{c['detections']} stored detections", "accent"),
        ("Events", c["events"], "all event types", "accent"),
        ("Active alerts", c["alerts_active"], "open + acknowledged", "warn" if c["alerts_active"] else "ok"),
        ("Critical alerts", crit, "unresolved", "crit" if crit else "ok"),
        ("Drone status", (last["status"] if last else "n/a").replace("_", " "),
         f"battery {last['battery_pct']:.0f}%" if last and last["battery_pct"] is not None else "no telemetry",
         "ok" if last and last["status"] in ("docked", "landed") else "accent"),
    ])
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Activity timeline")
        obj = pd.DataFrame(svc.repo.search_events(event_type="object_observed", limit=None))
        if obj.empty:
            st.caption("No object observations yet.")
        else:
            obj["timestamp"] = pd.to_datetime(obj["timestamp"])
            g = obj.groupby(["frame_id", "timestamp", "object_category", "camera_zone"]).size().reset_index(name="count")
            ch = alt.Chart(g).mark_bar(size=14).encode(
                x=alt.X("timestamp:T", title=None), y=alt.Y("count:Q", title="Observations"),
                color=alt.Color("object_category:N", title="Category",
                                scale=alt.Scale(range=["#22d3ee", "#34d399", "#fbbf24", "#f87171", "#a78bfa", "#fb923c"])),
                tooltip=["frame_id", "timestamp:T", "object_category", "camera_zone", "count"]).properties(height=280)
            st.altair_chart(ch, width="stretch")
    with right:
        st.subheader("Observations by zone")
        z = pd.DataFrame(svc.repo.search_events(event_type="object_observed", limit=None))
        if not z.empty:
            zc = z.groupby("camera_zone").size().reset_index(name="n")
            st.altair_chart(alt.Chart(zc).mark_bar(color="#22d3ee").encode(
                y=alt.Y("camera_zone:N", sort="-x", title=None), x=alt.X("n:Q", title="Observations")).properties(height=280),
                width="stretch")
    st.subheader("Recent security events")
    ev = svc.repo.search_events(event_type="object_observed", limit=12, newest_first=True)
    st.dataframe(pd.DataFrame(ev)[["timestamp", "frame_id", "object_category", "camera_zone", "confidence", "description"]]
                 if ev else pd.DataFrame(), width="stretch", hide_index=True)
    st.subheader("Highest-priority open alerts")
    top = svc.repo.list_alerts(status=["open", "acknowledged"], limit=3)
    if not top:
        theme.note("No unresolved alerts.", "ok")
    for a in top:
        st.markdown(theme.alert_card(a), unsafe_allow_html=True)
