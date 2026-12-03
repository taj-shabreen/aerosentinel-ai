import streamlit as st
from dashboard import theme
from dashboard.state import img
from src.alerts.rules import RULE_CATALOG


def render(svc):
    theme.page_header("Security Alerts", "Deterministic rules over stored evidence. Alerts recommend human verification; the system never acts.")
    c1, c2 = st.columns([4, 1])
    with c2:
        if st.button("Re-run rules", width="stretch"):
            with st.spinner("Evaluating rules..."):
                s = svc.run_rules()
            st.toast(f"{s['created']} new, {s['updated']} updated")
            st.rerun()
    with c1:
        sev = st.multiselect("Severity", ["critical", "high", "medium", "low"], default=["critical", "high", "medium", "low"])
        stat = st.multiselect("Status", ["open", "acknowledged", "resolved"], default=["open", "acknowledged"])
    with st.expander("Rule catalogue and thresholds"):
        s = svc.settings
        for k, v in RULE_CATALOG.items():
            st.markdown(f"- **{k}** - {v}")
        st.caption(f"Night {s.night_start_hour}:00-{s.night_end_hour}:00 | battery warn/critical {s.battery_warning_pct:.0f}/{s.battery_critical_pct:.0f}% | "
                   f"altitude {s.altitude_min_m:.0f}-{s.altitude_max_m:.0f} m | telemetry gap {s.telemetry_gap_s}s | loitering >= "
                   f"{s.loiter_min_observations} frames over >= {s.loiter_min_span_s}s | repeat gap {s.repeat_min_gap_s}s")
    alerts = svc.repo.list_alerts(severity=sev or None, status=stat or None)
    if not alerts:
        theme.note("No alerts match the filters." if svc.repo.counts()["alerts"] else
                   "No alerts yet. Process frames, then rules run automatically (or press Re-run rules).", "ok")
        return
    st.markdown(f"**{len(alerts)} alert(s)**")
    for a in alerts:
        st.markdown(theme.alert_card(a), unsafe_allow_html=True)
        with st.expander(f"Details, evidence and actions - {a['alert_id']}"):
            st.markdown(f"**Triggered rule:** `{a['rule']}` - {RULE_CATALOG.get(a['rule'], '')}")
            st.markdown(f"**Recommended human verification:** {a['recommended_action']}")
            if a["note"]:
                st.caption(f"Note: {a['note']}")
            frames = [svc.repo.get_frame(f) for f in a["evidence_frames"][:4]]
            cols = st.columns(max(1, len([f for f in frames if f])))
            for col, f in zip(cols, [f for f in frames if f]):
                with col:
                    img(f["annotated_path"] or f["stored_path"], f"{f['frame_id']} @ {f['timestamp'][11:19]}")
            note = st.text_input("Operator note", key=f"note_{a['alert_id']}", placeholder="optional")
            b1, b2, b3 = st.columns(3)
            if b1.button("Acknowledge", key=f"ack_{a['alert_id']}", disabled=a["status"] != "open"):
                svc.alerts.acknowledge(a["alert_id"], note or None); st.rerun()
            if b2.button("Resolve", key=f"res_{a['alert_id']}", disabled=a["status"] == "resolved", type="primary"):
                svc.alerts.resolve(a["alert_id"], note or None); st.rerun()
            if b3.button("Re-open", key=f"open_{a['alert_id']}", disabled=a["status"] == "open"):
                svc.alerts.reopen(a["alert_id"]); st.rerun()
