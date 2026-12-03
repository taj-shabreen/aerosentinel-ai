"""Central configuration. Secrets come ONLY from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

CAMERA_ZONES = ("Main Gate", "Parking Area", "Loading Bay", "Restricted Zone")
TARGET_CLASSES = ("person", "car", "truck", "bus", "bicycle", "motorcycle")
# "Vehicle" in reports/agent answers = motorised road vehicles (bicycles are counted separately).
VEHICLE_CLASSES = ("car", "truck", "bus", "motorcycle")
FLYING_STATUSES = ("takeoff", "patrolling", "hovering", "transit", "returning_to_dock")

# Fictional warehouse site; zone anchor points for simulated telemetry.
SITE_ORIGIN = (12.9000, 77.6000)
ZONE_COORDS = {
    "Main Gate": (12.90000, 77.60000),
    "Parking Area": (12.90030, 77.60040),
    "Loading Bay": (12.90060, 77.60090),
    "Restricted Zone": (12.90090, 77.60140),
}


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return float(default)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("AEROSENTINEL_DATA_DIR", ROOT_DIR / "data")))
    # --- secrets (never printed; repr=False) ---
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""), repr=False)
    gemini_vision_model: str = field(default_factory=lambda: os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash"))
    gemini_agent_model: str = field(default_factory=lambda: os.getenv("GEMINI_AGENT_MODEL", "gemini-2.5-flash"))
    # --- vision ---
    yolo_weights: str = field(default_factory=lambda: os.getenv("YOLO_WEIGHTS", str(ROOT_DIR / "models" / "yolov8n.pt")))
    yolo_conf: float = field(default_factory=lambda: _f("YOLO_CONF", 0.25))
    low_conf_threshold: float = 0.40       # below this a detection is flagged low-confidence
    rule_min_confidence: float = 0.40      # rules ignore detections below this
    # --- ingestion ---
    max_image_mb: float = 10.0
    min_image_px: int = 64
    allowed_extensions: tuple = (".jpg", ".jpeg", ".png")
    zones: tuple = CAMERA_ZONES
    telemetry_match_tolerance_s: int = 45
    # --- memory ---
    embedding_backend: str = field(default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "hash"))
    # --- rule thresholds (all configurable) ---
    night_start_hour: int = 22
    night_end_hour: int = 5
    battery_warning_pct: float = 30.0
    battery_critical_pct: float = 15.0
    altitude_max_m: float = 120.0
    altitude_min_m: float = 5.0
    telemetry_gap_s: int = 180
    loiter_min_observations: int = 3
    loiter_min_span_s: int = 120
    loiter_max_gap_s: int = 900
    repeat_min_gap_s: int = 300
    association_min_similarity: float = 0.60
    association_possible_match: float = 0.80

    # ---- derived paths ----
    @property
    def db_path(self) -> Path: return self.data_dir / "aerosentinel.db"
    @property
    def images_dir(self) -> Path: return self.data_dir / "images"
    @property
    def evidence_dir(self) -> Path: return self.data_dir / "evidence"
    @property
    def chroma_dir(self) -> Path: return self.data_dir / "chroma"
    @property
    def scenarios_dir(self) -> Path: return self.data_dir / "scenarios"
    @property
    def logs_dir(self) -> Path: return self.data_dir / "logs"
    @property
    def has_gemini_key(self) -> bool: return bool(self.gemini_api_key.strip())

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.images_dir, self.evidence_dir, self.chroma_dir,
                  self.scenarios_dir, self.logs_dir, self.data_dir / "telemetry"):
            p.mkdir(parents=True, exist_ok=True)

    def with_overrides(self, **kw) -> "Settings":
        return replace(self, **kw)


def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
