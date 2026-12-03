"""AeroSentinel AI - Streamlit entry point:  streamlit run dashboard/app.py"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="AeroSentinel AI", page_icon=":material/radar:", layout="wide",
                   initial_sidebar_state="expanded")

from dashboard import theme  # noqa: E402
from dashboard.state import get_service, load_sample  # noqa: E402
from dashboard.views import alerts, analysis, assistant, events, overview, reports, telemetry  # noqa: E402

theme.inject_css()
svc = get_service()

PAGES = [
    st.Page(lambda: overview.render(svc), title="Overview", icon=":material/dashboard:", url_path="overview", default=True),
    st.Page(lambda: analysis.render(svc), title="Image Analysis", icon=":material/image_search:", url_path="analysis"),
    st.Page(lambda: events.render(svc), title="Event Intelligence", icon=":material/travel_explore:", url_path="events"),
    st.Page(lambda: alerts.render(svc), title="Security Alerts", icon=":material/notification_important:", url_path="alerts"),
    st.Page(lambda: assistant.render(svc), title="AI Security Assistant", icon=":material/smart_toy:", url_path="assistant"),
    st.Page(lambda: telemetry.render(svc), title="Telemetry Monitor", icon=":material/flight:", url_path="telemetry"),
    st.Page(lambda: reports.render(svc), title="Reports", icon=":material/description:", url_path="reports"),
]

with st.sidebar:
    st.markdown("<div class='brand'><div class='name'>Aero<span>Sentinel</span> AI</div>"
                "<div class='tag'>Drone security analyst</div></div>", unsafe_allow_html=True)
nav = st.navigation(PAGES)
with st.sidebar:
    s = svc.settings
    ok, bad, warn = "#34d399", "#f87171", "#fbbf24"
    rows = [("Gemini vision", "key set" if s.has_gemini_key else "no key", ok if s.has_gemini_key else warn),
            ("Agent mode", svc.settings.gemini_agent_model if s.has_gemini_key else "offline rules", ok if s.has_gemini_key else warn),
            ("Embeddings", s.embedding_backend, ok), ("Database", "SQLite", ok)]
    st.markdown("".join(f"<div class='status-row'><span><span class='dot' style='background:{c}'></span>{theme.esc(k)}</span>"
                        f"<b>{theme.esc(v)}</b></div>" for k, v, c in rows), unsafe_allow_html=True)
    st.divider()
    with st.expander("Data tools"):
        if st.button("Load sample scenario", width="stretch"):
            with st.spinner("Running sample scenario..."):
                res = load_sample(svc)
            st.success(f"Sample ingested ({sum(r['status']=='ingested' for r in res['ingest'])} new frames).")
            st.rerun()
        confirm = st.checkbox("I understand this deletes all stored data")
        if st.button("Reset all data", width="stretch", disabled=not confirm):
            svc.reset_all()
            st.session_state.clear()
            st.rerun()
nav.run()
