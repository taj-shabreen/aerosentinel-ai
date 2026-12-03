from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Detection:
    detection_id: str
    frame_id: str
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    low_confidence: bool = False
    appearance: list = field(default_factory=list)
    model: str = ""

    @property
    def bbox(self) -> tuple:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bbox"] = [round(v, 1) for v in self.bbox]
        return d


@dataclass
class GeminiAnalysis:
    """Result of contextual image understanding. `status` is always explicit."""
    status: str                  # ok | unavailable_no_key | api_error | invalid_response | disabled
    data: dict = field(default_factory=dict)
    error: Optional[str] = None
    model: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


EMPTY_ANALYSIS = {"scene_description": "", "objects": [], "activities": [], "camera_zone": "",
                  "potential_security_concerns": [], "visual_uncertainties": []}
