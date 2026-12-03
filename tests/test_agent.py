import json
import pytest
from langchain_core.messages import AIMessage
from src.agent.agent import SecurityAgent
from src.agent.tools import SecurityTools, TOOL_NAMES, build_langchain_tools, normalize_category, normalize_zone
from src.alerts.manager import AlertManager
from src.memory.vector_memory import VectorMemory


@pytest.fixture
def world(repo, settings, seed_frame):
    mem = VectorMemory(settings, collection="agent_test")
    f = {
        "gate1": seed_frame("2026-12-02T00:01:00", "Main Gate", [("person", 0.9)]),
        "gate2": seed_frame("2026-12-02T00:03:00", "Main Gate", [("person", 0.8)]),
        "gate3": seed_frame("2026-12-02T00:05:00", "Main Gate", [("person", 0.85)]),
        "truck": seed_frame("2026-12-02T12:00:00", "Loading Bay", [("truck", 0.92)]),
        "car": seed_frame("2026-12-02T13:00:00", "Parking Area", [("car", 0.7), ("car", 0.3)]),
        "restr": seed_frame("2026-12-02T14:00:00", "Restricted Zone", [("person", 0.9)]),
    }
    mem.upsert_events(repo.all_events())
    AlertManager(repo, settings).run_rules()
    return SecurityTools(repo, mem, settings), f


def test_search_events_by_category_zone_and_vehicle_alias(world):
    t, f = world
    assert [r["frame_id"] for r in t.search_events(object_category="truck")["records"]] == [f["truck"]]
    assert t.search_events(object_category="vehicles")["count"] == 3
    r = t.search_events(object_category="people", camera_zone="gate")
    assert r["count"] == 3 and all(x["zone"] == "Main Gate" for x in r["records"])
    assert t.search_events(object_category="bus")["count"] == 0


def test_every_record_has_frame_id_and_timestamp(world):
    t, _ = world
    for r in t.search_events()["records"]:
        assert r["frame_id"].startswith("FRM-") and r["timestamp"].startswith("2026-")


def test_semantic_query_falls_back_to_memory_and_rehydrates(world):
    t, f = world
    r = t.search_events(query="truck loading bay")
    assert r["retrieval"].startswith("semantic") and any(x["frame_id"] == f["truck"] for x in r["records"])


def test_time_window_tool(world):
    t, f = world
    r = t.search_events(time_from="22:00", time_to="05:00")
    assert {x["frame_id"] for x in r["records"]} == {f["gate1"], f["gate2"], f["gate3"]}


def test_get_frame_details_found_and_missing(world):
    t, f = world
    d = t.get_frame_details(f["car"])
    assert d["found"] and len(d["detections"]) == 2 and any(x["low_confidence"] for x in d["detections"])
    assert t.get_frame_details("FRM-NOPE") == {"found": False, "message": "No frame with ID FRM-NOPE."}


def test_zone_activity_and_alert_listing(world):
    t, f = world
    z = t.get_zone_activity("restricted")
    assert z["zone"] == "Restricted Zone" and z["frames"] == [f["restr"]] and z["related_alerts"]
    al = t.get_security_alerts(severity="high")
    assert al["count"] >= 1 and all(a["recommended_action"] and a["evidence_frames"] for a in al["alerts"])


def test_telemetry_tool_reports_missing_and_data(world, repo):
    t, _ = world
    assert t.get_telemetry_history()["count"] == 0
    repo.insert_telemetry({"drone_id": "DRN-01", "timestamp": "2026-12-02T10:00:00", "latitude": 1, "longitude": 1,
                           "altitude_m": 30, "battery_pct": 70, "status": "patrolling", "speed_mps": 1, "signal_ok": 1})
    assert t.get_telemetry_history()["battery_last"] == 70


def test_session_summary_numbers_match_database(world, repo):
    t, _ = world
    s = t.generate_session_summary()
    assert s["frames_total"] == 6 and s["object_observations"] == 7 and s["vehicle_observations"] == 3
    assert s["by_category"]["person"] == 4


def test_tools_are_read_only_and_registered(world):
    t, _ = world
    lc = build_langchain_tools(t)
    assert [x.name for x in lc] == TOOL_NAMES
    assert not any(w in n for n in TOOL_NAMES for w in ("control", "dispatch", "call", "send", "acknowledge", "resolve", "delete"))


def test_normalizers():
    assert normalize_category("Vehicles") == ["car", "truck", "bus", "motorcycle"]
    assert normalize_zone("the main gate area") == "Main Gate" and normalize_zone(None) is None


# ----------------------------------------------------------------- offline mode
@pytest.mark.parametrize("q,needle", [
    ("How many vehicles were detected today?", "3 vehicle observation"),
    ("Show all truck observations.", "1 truck"),
    ("What happened near the main gate?", "Main Gate"),
    ("Was anyone observed in the restricted zone?", "Restricted Zone"),
    ("Show potential suspicious activities.", "alert"),
    ("What was the drone battery level?", "No telemetry"),
    ("Summarize today's monitoring session.", "Session summary"),
])
def test_offline_agent_answers_from_database(world, settings, q, needle):
    t, f = world
    a = SecurityAgent(t, settings).ask(q)
    assert a.mode == "offline_rules" and needle.lower() in a.answer.lower() and a.tool_calls


def test_offline_answers_cite_frame_ids(world, settings):
    t, f = world
    a = SecurityAgent(t, settings).ask("Show all truck observations")
    assert f["truck"] in a.answer and "2026-12-02T12:00:00" in a.answer


def test_no_fabrication_when_nothing_found(world, settings):
    t, _ = world
    assert SecurityAgent(t, settings).ask("show bus observations").answer.startswith("No bus")


def test_empty_database_message(repo, settings):
    t = SecurityTools(repo, None, settings)
    assert "No frames" in SecurityAgent(t, settings).ask("anything?").answer


# --------------------------------------------------------------------- LLM mode
class ScriptedChat:
    """Test double for the chat model: replays scripted AIMessages (supports bind_tools)."""
    def __init__(self, script):
        self.script, self.seen = list(script), []

    def bind_tools(self, tools):
        return self

    def invoke(self, msgs):
        self.seen.append(list(msgs))
        return self.script.pop(0)


def test_llm_tool_calling_loop_executes_real_tools(world, settings):
    t, f = world
    chat = ScriptedChat([
        AIMessage(content="", tool_calls=[{"name": "search_events", "args": {"object_category": "truck"}, "id": "c1"}]),
        AIMessage(content=f"One truck at {f['truck']}."),
    ])
    a = SecurityAgent(t, settings, llm=chat).ask("any trucks?")
    assert a.mode == "gemini_langchain" and f["truck"] in a.answer
    assert a.tool_calls[0]["tool"] == "search_events" and a.tool_calls[0]["result_count"] == 1
    tool_msg = chat.seen[1][-1]                                   # the ToolMessage fed back to the model
    assert f["truck"] in tool_msg.content and json.loads(tool_msg.content)["count"] == 1


def test_llm_unknown_tool_and_tool_error_are_contained(world, settings):
    t, _ = world
    chat = ScriptedChat([
        AIMessage(content="", tool_calls=[{"name": "launch_drone", "args": {}, "id": "c1"},
                                          {"name": "get_frame_details", "args": {"wrong": 1}, "id": "c2"}]),
        AIMessage(content="I cannot do that; I only read records."),
    ])
    a = SecurityAgent(t, settings, llm=chat).ask("launch the drone")
    assert "cannot" in a.answer
    assert "Unknown tool" in chat.seen[1][-2].content and "error" in chat.seen[1][-1].content.lower()


def test_llm_failure_falls_back_to_offline_with_notice(world, settings):
    t, f = world

    class Down:
        def bind_tools(self, tools): return self
        def invoke(self, msgs): raise TimeoutError("api down")
    a = SecurityAgent(t, settings, llm=Down()).ask("Show all truck observations")
    assert a.mode == "offline_rules" and f["truck"] in a.answer and "unavailable" in a.error


def test_llm_loop_is_bounded(world, settings):
    t, _ = world
    loop = AIMessage(content="", tool_calls=[{"name": "get_security_alerts", "args": {}, "id": "x"}])
    a = SecurityAgent(t, settings, llm=ScriptedChat([loop] * 20)).ask("loop")
    assert "tool-call limit" in a.answer


def test_conversation_history_is_sent_for_followups(world, settings):
    t, _ = world
    chat = ScriptedChat([AIMessage(content="ok")])
    SecurityAgent(t, settings, llm=chat).ask("and the second one?", history=[
        {"role": "user", "content": "show trucks"}, {"role": "assistant", "content": "one truck"}])
    contents = [m.content for m in chat.seen[0]]
    assert "show trucks" in contents and "one truck" in contents and contents[-1] == "and the second one?"
    assert "read-only" not in contents[0] and "cannot control drones" in contents[0]
