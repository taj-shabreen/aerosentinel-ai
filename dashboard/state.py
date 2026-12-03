from __future__ import annotations
import streamlit as st
from src.agent.agent import SecurityAgent
from src.agent.tools import SecurityTools
from src.service import AeroSentinelService


@st.cache_resource(show_spinner="Starting AeroSentinel services...")
def get_service() -> AeroSentinelService:
    return AeroSentinelService()


def get_agent(svc: AeroSentinelService) -> SecurityAgent:
    key = "_agent"
    if key not in st.session_state:
        st.session_state[key] = SecurityAgent(SecurityTools(svc.repo, svc.memory, svc.settings), svc.settings)
    return st.session_state[key]


def load_sample(svc: AeroSentinelService, fresh: bool = False) -> dict:
    from src.ingestion.scenario_builder import build_demo_scenario
    from src.ingestion.scenario_runner import run_scenario
    if fresh:
        svc.reset_all()
    build_demo_scenario(svc.settings)
    bar = st.progress(0.0, text="Processing sample frames with YOLO...")
    res = run_scenario(svc, svc.settings.scenarios_dir / "warehouse_demo.json",
                       progress=lambda i, n, f: bar.progress(i / n, text=f"Processed {i}/{n}: {f}"))
    bar.empty()
    st.session_state.pop("_agent", None)
    return res


def img(path, caption=None):
    from pathlib import Path
    if path and Path(path).exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.markdown("<div class='note bad'>Image file not found on disk.</div>", unsafe_allow_html=True)
