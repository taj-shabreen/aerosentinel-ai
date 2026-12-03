import cv2, numpy as np, pytest
from src.vision import gemini_analyzer as ga
from src.vision.models import Detection
from src.vision.yolo_detector import annotate_image


def _det(cls="person", conf=0.9, low=False):
    return Detection("F-D01", "F", cls, conf, 20, 20, 100, 100, low_confidence=low)


def test_annotation_draws_boxes_and_saves_separately(tmp_path):
    src = tmp_path / "in.jpg"
    cv2.imwrite(str(src), np.full((200, 200, 3), 128, np.uint8))
    out = annotate_image(src, [_det()], tmp_path / "ev" / "annotated.jpg")
    a, b = cv2.imread(str(src)), cv2.imread(str(out))
    assert out.exists() and (a != b).any() and a.shape == b.shape
    assert (cv2.imread(str(src)) == 128).all()          # original untouched


def test_normalize_analysis_coerces_bad_shapes():
    n = ga.normalize_analysis({"scene_description": " x ", "objects": "car", "activities": [{"label": "walking"}, 5],
                               "potential_security_concerns": None})
    assert n["objects"] == ["car"] and n["activities"] == ["walking", "5"] and n["potential_security_concerns"] == []
    assert set(n) == {"scene_description", "objects", "activities", "camera_zone", "potential_security_concerns",
                      "visual_uncertainties"}
    assert ga.normalize_analysis("garbage")["objects"] == []


def test_parse_json_handles_markdown_fences_and_noise():
    assert ga.parse_json_response('```json\n{"a": 1}\n```') == {"a": 1}
    assert ga.parse_json_response('Here you go: {"a": 2} thanks') == {"a": 2}
    with pytest.raises(Exception):
        ga.parse_json_response("no json at all")


def test_missing_api_key_is_reported_not_crashing(settings):
    r = ga.GeminiVisionProvider(settings).analyze(b"x", "image/jpeg", "Main Gate", "2026-12-02T10:00:00")
    assert r.status == "unavailable_no_key" and not r.ok and r.data["objects"] == []


def test_api_failure_returns_api_error_after_retries(settings, monkeypatch):
    s = settings.with_overrides(gemini_api_key="fake")
    p = ga.GeminiVisionProvider(s, retries=1, backoff_s=0)
    calls = {"n": 0}

    class Boom:
        class models:
            @staticmethod
            def generate_content(**kw):
                calls["n"] += 1
                raise ConnectionError("network down")
    p._client = Boom()
    r = p.analyze(b"\xff\xd8", "image/jpeg", "Main Gate", "2026-12-02T10:00:00")
    assert r.status == "api_error" and "network down" in r.error and calls["n"] == 2


def test_successful_and_invalid_responses(settings):
    s = settings.with_overrides(gemini_api_key="fake")
    p = ga.GeminiVisionProvider(s, retries=0)

    def client(text):
        class R: pass
        r = R(); r.text = text

        class C:
            class models:
                @staticmethod
                def generate_content(**kw): return r
        return C()
    p._client = client('{"scene_description": "ok", "objects": ["person"]}')
    assert p.analyze(b"x", "image/jpeg", "Main Gate", "t").ok
    p._client = client("not json")
    assert p.analyze(b"x", "image/jpeg", "Main Gate", "t").status == "invalid_response"
    p._client = client("")
    assert p.analyze(b"x", "image/jpeg", "Main Gate", "t").status == "api_error"


def test_reconcile_flags_gemini_only_objects():
    a = {"objects": ["a person", "a red truck"], "scene_description": "A person near a fence."}
    r = ga.reconcile({"person", "bus"}, a)
    assert r == {"confirmed_by_both": ["person"], "gemini_only_unverified": ["truck"], "yolo_only": ["bus"]}
