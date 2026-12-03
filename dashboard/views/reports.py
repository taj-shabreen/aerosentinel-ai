import pandas as pd
import streamlit as st
from dashboard import theme
from src.reports.summary import build_pdf, session_summary, to_csv


def render(svc):
    theme.page_header("Reports", "Session summary and exports - generated from stored records only.")
    frames = svc.repo.list_frames()
    if not frames:
        st.caption("No data yet - load the sample scenario from the sidebar.")
        return
    days = sorted({f["timestamp"][:10] for f in frames})
    sel = st.selectbox("Scope", ["All stored data"] + days)
    date = None if sel == "All stored data" else sel
    s = session_summary(svc.repo, date)
    theme.kpi_row([("Frames", s["frames_total"], f"{s['frames_processed']} processed", "accent"),
                   ("Object observations", s["object_observations"], f"{s['low_confidence_observations']} low-confidence", "accent"),
                   ("Vehicle observations", s["vehicle_observations"], str(s["vehicle_by_category"]), "accent"),
                   ("Alerts", s["alerts_total"], str(s["alerts_by_severity"]), "warn" if s["alerts_total"] else "ok"),
                   ("Battery min", f"{s['battery_min']}%" if s["battery_min"] is not None else "n/a", "telemetry", "accent")])
    st.caption(s["note"])
    a, b, c = st.columns(3)
    for col, title, d in ((a, "Observations by category", s["by_category"]), (b, "Observations by zone", s["by_zone"]),
                          (c, "Alerts by rule", s["alerts_by_rule"])):
        with col:
            st.subheader(title)
            if d:
                st.bar_chart(pd.Series(d), color="#22d3ee")
            else:
                st.caption("none")
    st.subheader("Alert statistics")
    d1, d2 = st.columns(2)
    d1.dataframe(pd.DataFrame(list(s["alerts_by_severity"].items()), columns=["severity", "alerts"]), hide_index=True, width="stretch")
    d2.dataframe(pd.DataFrame(list(s["alerts_by_status"].items()), columns=["status", "alerts"]), hide_index=True, width="stretch")
    st.subheader("Downloads")
    ev = svc.repo.search_events(start=f"{date}T00:00:00" if date else None, end=f"{date}T23:59:59" if date else None, limit=None)
    al = svc.repo.list_alerts()
    tel = svc.repo.telemetry_between(start=f"{date}T00:00:00" if date else None, end=f"{date}T23:59:59" if date else None)
    x1, x2, x3, x4 = st.columns(4)
    x1.download_button("Events (CSV)", to_csv(ev), "events.csv", "text/csv", disabled=not ev, width="stretch")
    x2.download_button("Alerts (CSV)", to_csv(al), "alerts.csv", "text/csv", disabled=not al, width="stretch")
    x3.download_button("Telemetry (CSV)", to_csv(tel), "telemetry.csv", "text/csv", disabled=not tel, width="stretch")
    with st.spinner("Building PDF..."):
        pdf = build_pdf(svc.repo, date)
    x4.download_button("Session report (PDF)", pdf, "aerosentinel_session_report.pdf", "application/pdf", type="primary", width="stretch")
