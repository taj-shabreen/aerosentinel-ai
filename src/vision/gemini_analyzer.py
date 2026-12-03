"""Gemini Vision (responsibility: contextual scene understanding in structured JSON).

The provider is pluggable (VisionProvider protocol) so the model is configurable and tests
can inject a stub. Gemini is NOT given YOLO output, so the two signals stay independent and
Python can cross-check them (see reconcile())."""
from __future__ import annotations

import json
import re
import time
from typing import Protocol

from config import TARGET_CLASSES, Settings
from src.utils.logging_setup import get_logger, log
from src.vision.models import EMPTY_ANALYSIS, GeminiAnalysis

logger = get_logger("gemini")

PROMPT = """You are the visual-understanding component of a drone security system.
Analyse ONLY what is actually visible in the attached image from a drone camera.
Camera zone label supplied by the operator: "{zone}". Frame time (simulated): {timestamp}.

Return a single JSON object with EXACTLY these keys:
{{
  "scene_description": "1-3 factual sentences describing the visible scene",
  "objects": ["visible object/entity, e.g. 'person', 'blue bus', 'fence'"],
  "activities": ["observable activities; empty list if none can be determined from a still image"],
  "camera_zone": "echo the operator zone label, or 'unknown' if the scene clearly contradicts it",
  "potential_security_concerns": ["only concerns directly supported by visible evidence"],
  "visual_uncertainties": ["anything unclear: blur, darkness, occlusion, tiny/partial objects, ambiguity"]
}}

Strict rules:
- NEVER invent objects, people, vehicles, plates or activities that are not clearly visible.
- A single still image cannot show loitering, entry/exit, or repeated visits; do not claim them.
- Do not identify individuals. Do not guess identity, intent or license plates.
- If the image is dark, blurry or unclear, say so in visual_uncertainties.
- Output JSON only, no markdown."""


class VisionProvider(Protocol):
    name: str
    def analyze(self, image_bytes: bytes, mime_type: str, zone: str, timestamp: str) -> GeminiAnalysis: ...


def normalize_analysis(raw: dict) -> dict:
    """Coerce arbitrary model output into the required schema (never raises on shape)."""
    out = {k: (v.copy() if isinstance(v, list) else v) for k, v in EMPTY_ANALYSIS.items()}
    if not isinstance(raw, dict):
        return out
    out["scene_description"] = str(raw.get("scene_description", "") or "").strip()
    out["camera_zone"] = str(raw.get("camera_zone", "") or "").strip()
    for k in ("objects", "activities", "potential_security_concerns", "visual_uncertainties"):
        v = raw.get(k, [])
        if isinstance(v, str):
            v = [v]
        items = []
        for x in (v if isinstance(v, list) else []):
            if isinstance(x, dict):
                x = x.get("label") or x.get("name") or x.get("description") or json.dumps(x)
            x = str(x).strip()
            if x:
                items.append(x)
        out[k] = items
    return out


def parse_json_response(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


class GeminiVisionProvider:
    def __init__(self, settings: Settings, retries: int = 2, backoff_s: float = 1.5):
        self.settings, self.retries, self.backoff_s = settings, retries, backoff_s
        self.name = settings.gemini_vision_model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def analyze(self, image_bytes: bytes, mime_type: str, zone: str, timestamp: str) -> GeminiAnalysis:
        if not self.settings.has_gemini_key:
            return GeminiAnalysis("unavailable_no_key", dict(EMPTY_ANALYSIS),
                                  "GEMINI_API_KEY is not set; contextual analysis skipped.", self.name)
        last_err = None
        for attempt in range(self.retries + 1):
            try:
                from google.genai import types
                resp = self._get_client().models.generate_content(
                    model=self.name,
                    contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                              PROMPT.format(zone=zone, timestamp=timestamp)],
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0))
                text = getattr(resp, "text", None)
                if not text:
                    raise ValueError("empty response (possibly blocked by safety filters)")
                try:
                    data = normalize_analysis(parse_json_response(text))
                except (json.JSONDecodeError, ValueError) as e:
                    return GeminiAnalysis("invalid_response", dict(EMPTY_ANALYSIS), f"Unparseable JSON: {e}", self.name)
                return GeminiAnalysis("ok", data, None, self.name)
            except Exception as e:  # network, quota, auth ...
                last_err = f"{type(e).__name__}: {e}"
                log(logger, 30, "gemini call failed", attempt=attempt + 1, error=last_err[:300])
                if attempt < self.retries:
                    time.sleep(self.backoff_s * (attempt + 1))
        return GeminiAnalysis("api_error", dict(EMPTY_ANALYSIS), last_err, self.name)


class DisabledVisionProvider:
    """Used when the user explicitly disables Gemini (e.g. offline / YOLO-only runs)."""
    name = "disabled"

    def analyze(self, image_bytes, mime_type, zone, timestamp) -> GeminiAnalysis:
        return GeminiAnalysis("disabled", dict(EMPTY_ANALYSIS), "Gemini analysis disabled.", self.name)


_SYNONYMS = {
    "person": ("person", "people", "man", "men", "woman", "women", "pedestrian", "individual", "worker", "guard", "figure"),
    "car": ("car", "sedan", "suv", "hatchback", "van", "taxi"),
    "truck": ("truck", "lorry", "pickup", "pick-up", "trailer"),
    "bus": ("bus", "minibus", "coach"),
    "bicycle": ("bicycle", "bike", "cyclist"),
    "motorcycle": ("motorcycle", "motorbike", "scooter", "moped"),
}


def gemini_classes(analysis: dict) -> set[str]:
    text = " ".join(analysis.get("objects", []) + [analysis.get("scene_description", "")]).lower()
    found = set()
    for cls, words in _SYNONYMS.items():
        if any(re.search(rf"\b{re.escape(w)}s?\b", text) for w in words):
            found.add(cls)
    return found


def reconcile(yolo_classes: set[str], analysis: dict) -> dict:
    """Python-side cross-check between independent YOLO and Gemini signals."""
    g = gemini_classes(analysis)
    return {"confirmed_by_both": sorted(g & yolo_classes),
            "gemini_only_unverified": sorted(g - yolo_classes),
            "yolo_only": sorted(yolo_classes - g)}
