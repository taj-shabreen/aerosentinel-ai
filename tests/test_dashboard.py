"""UI tests with Streamlit AppTest against a DB produced by the REAL pipeline (real YOLO, no Gemini key)."""
import os
from pathlib import Path
import pytest

pytest.importorskip("ultralytics")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "yolov8n.pt").exists(), reason="YOLO weights missing")


def _script(view_name):
    import os, sys, importlib
    sys.path.insert(0, os.environ["AERO_ROOT"])
    from dashboard.state import get_service
    importlib.import_module(f"dashboard.views.{view_name}").render(get_service())


@pytest.fixture(scope="module")
def populated(tmp_path_factory):
    d = tmp_path_factory.mktemp("dash") / "data"
    d.mkdir()
    old = {k: os.environ.get(k) for k in ("AEROSENTINEL_DATA_DIR", "AERO_ROOT", "GEMINI_API_KEY", "YOLO_WEIGHTS")}
    os.environ.update(AEROSENTINEL_DATA_DIR=str(d), AERO_ROOT=str(ROOT), GEMINI_API_KEY="",
                      YOLO_WEIGHTS=str(ROOT / "models" / "yolov8n.pt"))
    import streamlit as st
    st.cache_resource.clear()
    from config import get_settings
    from src.service import AeroSentinelService
    from src.ingestion.scenario_builder import build_demo_scenario
    from src.ingestion.scenario_runner import run_scenario
    s = get_settings()
    build_demo_scenario(s)
    svc = AeroSentinelService(s)
    run_scenario(svc, s.scenarios_dir / "warehouse_demo.json")
    yield svc
    for k, v in old.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    st.cache_resource.clear()


def run(view, populated):
    import streamlit as st
    st.cache_resource.clear()
    at = AppTest.from_function(_script, args=(view,), default_timeout=60)
    return at.run()


def no_errors(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_database_is_real_pipeline_output(populated):
    c = populated.repo.counts()
    assert c["frames"] == 8 and c["frames_processed"] == 8 and c["detections"] > 0 and c["alerts"] >= 7


def test_overview_page(populated):
    at = run("overview", populated); no_errors(at)
    html = " ".join(m.value for m in at.markdown)
    assert "Frames processed" in html and "8/8" in html and "Critical alerts" in html


def test_analysis_page_renders_review_of_real_frame(populated):
    at = run("analysis", populated); no_errors(at)
    assert any("Gemini key not set" in m.value for m in at.markdown)       # missing-key message is shown, not a crash
    assert at.selectbox                                                    # frame selector populated from DB


def test_event_intelligence_filters(populated):
    at = run("events", populated); no_errors(at)
    labels = {m.label: m for m in at.multiselect}
    labels["Object"].select("bus").run()
    no_errors(at)
    assert any("event(s)" in m.value for m in at.markdown)


def test_alerts_page_acknowledge_and_resolve(populated):
    at = run("alerts", populated); no_errors(at)
    first_open = populated.repo.list_alerts(status="open")[0]["alert_id"]
    next(b for b in at.button if b.key == f"ack_{first_open}").click().run()
    assert populated.repo.get_alert(first_open)["status"] == "acknowledged"
    at = run("alerts", populated)
    next(b for b in at.button if b.key == f"res_{first_open}").click().run()
    assert populated.repo.get_alert(first_open)["status"] == "resolved"


def test_assistant_answers_from_database(populated):
    at = run("assistant", populated); no_errors(at)
    assert any("offline deterministic router" in m.value for m in at.markdown)
    next(b for b in at.button if b.key == "ex1").click().run()           # "Show all truck observations."
    no_errors(at)
    txt = " ".join(m.value for m in at.chat_message[-1].markdown) if at.chat_message else ""
    assert "No truck observations" in txt                                    # demo set has no truck: must not invent one


def test_assistant_vehicle_count_matches_db(populated):
    at = run("assistant", populated)
    next(b for b in at.button if b.key == "ex0").click().run(); no_errors(at)
    n = len(populated.repo.search_events(object_category=["car", "truck", "bus", "motorcycle"], event_type="object_observed"))
    assert f"{n} vehicle observation" in " ".join(m.value for m in at.chat_message[-1].markdown)


def test_telemetry_page(populated):
    at = run("telemetry", populated); no_errors(at)
    html = " ".join(m.value for m in at.markdown)
    assert "Battery" in html and "Samples" in html
    assert at.dataframe   # warnings / history tables rendered


def test_reports_page(populated):
    at = run("reports", populated); no_errors(at)
    assert any("Frames" in m.value for m in at.markdown)


def test_empty_database_states(tmp_path, monkeypatch):
    monkeypatch.setenv("AEROSENTINEL_DATA_DIR", str(tmp_path / "empty")); monkeypatch.setenv("AERO_ROOT", str(ROOT))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    import streamlit as st
    st.cache_resource.clear()
    for view in ("overview", "events", "alerts", "assistant", "telemetry", "reports", "analysis"):
        st.cache_resource.clear()
        at = AppTest.from_function(_script, args=(view,), default_timeout=60).run()
        assert not at.exception, (view, [e.value for e in at.exception])
    st.cache_resource.clear()


def test_full_app_boots(populated):
    import streamlit as st
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]
