import pytest
from src.memory.vector_memory import VectorMemory, hash_embed


def test_search_by_every_index_dimension(repo, seed_frame):
    a = seed_frame("2026-12-02T00:10:00", "Main Gate", [("person", 0.9), ("person", 0.8)])
    b = seed_frame("2026-12-02T14:00:00", "Parking Area", [("truck", 0.95)])
    c = seed_frame("2026-12-02T14:30:00", "Restricted Zone", [("person", 0.7), ("car", 0.6)])
    assert {e["frame_id"] for e in repo.search_events(object_category="truck")} == {b}
    assert {e["frame_id"] for e in repo.search_events(camera_zone="Main Gate")} == {a}
    assert {e["frame_id"] for e in repo.search_events(object_category=["car", "truck"])} == {b, c}
    assert len(repo.search_events(event_type="object_observed")) == 5
    assert {e["frame_id"] for e in repo.search_events(frame_id=c)} == {c}
    assert {e["frame_id"] for e in repo.search_events(start="2026-12-02T14:00:00", end="2026-12-02T14:10:00")} == {b}
    assert repo.search_events(object_category="person", camera_zone="Parking Area") == []


def test_time_of_day_window_including_midnight_wrap(repo, seed_frame):
    n = seed_frame("2026-12-02T23:30:00"); m = seed_frame("2026-12-03T00:20:00"); d = seed_frame("2026-12-02T12:00:00")
    assert {e["frame_id"] for e in repo.search_events(tod_from="22:00", tod_to="05:00")} == {n, m}
    assert {e["frame_id"] for e in repo.search_events(tod_from="11:00", tod_to="13:00")} == {d}


def test_confidence_filters(repo, seed_frame):
    seed_frame("2026-12-02T10:00:00", objs=[("person", 0.9), ("person", 0.2)])
    assert len(repo.search_events(include_low_confidence=False)) == 1
    assert len(repo.search_events(min_confidence=0.5)) == 1


def test_hash_embedding_is_deterministic_and_normalised():
    v = hash_embed("truck at the main gate")
    assert v == hash_embed("truck at the main gate") and abs(sum(x * x for x in v) - 1) < 1e-4


@pytest.fixture
def memory(settings):
    return VectorMemory(settings, collection="test_events")


def test_semantic_memory_retrieves_relevant_event(memory, repo, seed_frame):
    seed_frame("2026-12-02T10:00:00", "Parking Area", [("truck", 0.9)])
    seed_frame("2026-12-02T11:00:00", "Main Gate", [("person", 0.9)])
    evs = repo.all_events()
    assert memory.upsert_events(evs) == 2 and memory.count() == 2
    hit = memory.query("truck in parking area", n=1)[0]
    assert repo.get_event(hit["event_id"])["object_category"] == "truck"      # re-hydrated from SQLite
    assert memory.query("person at gate", n=1)[0]["event_id"] == evs[1]["event_id"]


def test_memory_upsert_is_idempotent_and_reset_clears(memory, repo, seed_frame):
    seed_frame("2026-12-02T10:00:00")
    memory.upsert_events(repo.all_events()); memory.upsert_events(repo.all_events())
    assert memory.count() == 1
    memory.reset()
    assert memory.count() == 0 and memory.query("person") == []


def test_alert_dedupe_and_counts(repo):
    a = {"alert_id": "ALR-1", "dedupe_key": "k", "severity": "high", "event_type": "x", "timestamp": "2026-12-02T10:00:00",
         "location": "Main Gate", "explanation": "e", "evidence_frames": ["F1"], "rule": "r", "recommended_action": "act"}
    assert repo.upsert_alert(a, "now") == "created"
    assert repo.upsert_alert(a, "now") == "unchanged"
    assert repo.counts()["alerts"] == 1
