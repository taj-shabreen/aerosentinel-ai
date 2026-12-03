"""Builds the DEMO warehouse scenario.

Honest note: the demo images are derived (flip / brightness / crop / contrast) from two public
Ultralytics sample photos (bus.jpg, zidane.jpg). They are NOT aerial warehouse imagery; they let the
pipeline run end-to-end with real pixels and real YOLO output. Replace them with real frames for any
serious evaluation. Ground-truth labels are written to a SEPARATE file and are never fed to the pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from config import ROOT_DIR, Settings
from src.telemetry.models import simulate_patrol

SRC = ROOT_DIR / "data" / "sample_sources"


def _variant(img, kind: str):
    if kind == "orig": return img
    if kind == "flip": return cv2.flip(img, 1)
    if kind == "dark50": return cv2.convertScaleAbs(img, alpha=0.5, beta=0)
    if kind == "dark80": return cv2.convertScaleAbs(img, alpha=0.8, beta=0)
    if kind == "contrast": return cv2.convertScaleAbs(img, alpha=1.3, beta=-20)
    if kind == "crop": h, w = img.shape[:2]; return img[0:h, int(w * 0.12):int(w * 0.90)]
    raise ValueError(kind)


FRAMES = [  # (id, source, variant, timestamp, zone, drone, ground_truth_counts, note)
    ("N1", "zidane.jpg", "orig", "2026-12-02T00:00:00", "Main Gate", "DRN-01", {"person": 2}, "two people, night patrol"),
    ("N2", "zidane.jpg", "flip", "2026-12-02T00:02:00", "Main Gate", "DRN-01", {"person": 2}, "same content mirrored"),
    ("N3", "zidane.jpg", "dark50", "2026-12-02T00:04:00", "Main Gate", "DRN-01", {"person": 2}, "darkened to 50% brightness"),
    ("D1", "bus.jpg", "orig", "2026-12-02T14:00:00", "Parking Area", "DRN-01", {"bus": 1, "person": 4}, "1 bus; 2 people clear + 2 partially visible at edges"),
    ("D2", "bus.jpg", "flip", "2026-12-02T14:12:00", "Loading Bay", "DRN-01", {"bus": 1, "person": 4}, "mirrored"),
    ("D3", "zidane.jpg", "crop", "2026-12-02T14:25:00", "Restricted Zone", "DRN-01", {"person": 2}, "cropped; telemetry link intentionally lost"),
    ("D4", "bus.jpg", "dark80", "2026-12-02T14:32:00", "Parking Area", "DRN-01", {"bus": 1, "person": 4}, "80% brightness"),
    ("D5", "zidane.jpg", "contrast", "2026-12-02T14:40:00", "Main Gate", "DRN-01", {"person": 2}, "contrast adjusted"),
]


def build_demo_scenario(settings: Settings, out_name: str = "warehouse_demo") -> dict:
    frames_dir = settings.data_dir / "demo_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames, gt_frames = [], {}
    for fid, src, var, ts, zone, drone, counts, note in FRAMES:
        img = cv2.imread(str(SRC / src))
        if img is None:
            raise FileNotFoundError(f"Missing sample source image: {SRC / src}")
        out = frames_dir / f"{fid}_{zone.replace(' ', '').lower()}_{ts[11:16].replace(':', '')}.jpg"
        cv2.imwrite(str(out), _variant(img, var), [cv2.IMWRITE_JPEG_QUALITY, 92])
        rel = str(out.relative_to(settings.data_dir))   # relative to the data directory
        frames.append({"file": rel, "timestamp": ts, "camera_zone": zone, "drone_id": drone,
                       "source": f"{src} [{var}]"})
        gt_frames[out.name] = {"expected_counts": counts, "expected_telemetry": fid != "D3", "note": note}

    night = simulate_patrol("DRN-01", "2026-12-02T00:00:00", 360, 30, [(0, "Main Gate")], 91, 88, seed=11)
    day = simulate_patrol("DRN-01", "2026-12-02T14:00:00", 2400, 30,
                          [(0, "Parking Area"), (600, "Loading Bay"), (1200, "Restricted Zone"),
                           (1800, "Parking Area"), (2280, "Main Gate")],
                          58, 11, altitude_spikes=[(600, 660, 135.0)], gaps=[(1320, 1740)], seed=13)
    tel_path = settings.data_dir / "telemetry" / f"{out_name}.json"
    tel_path.parent.mkdir(parents=True, exist_ok=True)
    tel_path.write_text(json.dumps([r.to_dict() for r in night + day], indent=1))

    scenario = {"name": "Warehouse demo scenario", "date": "2026-12-02",
                "zones": ["Main Gate", "Parking Area", "Loading Bay", "Restricted Zone"],
                "telemetry_file": str(tel_path.relative_to(settings.data_dir)),
                "frames": frames,
                "disclaimer": "Images are derived from generic sample photos, not aerial warehouse footage."}
    gt = {"scenario": out_name, "frames": gt_frames,
          "expected_alert_rules": ["restricted_zone_activity", "potential_loitering", "night_activity",
                                   "repeated_vehicle_observation", "low_battery", "unsafe_altitude", "telemetry_loss"],
          "notes": "Expected rules follow from the scenario design (see docs/technical_report.pdf); "
                   "this file is used ONLY by evaluation, never by the pipeline."}
    (settings.scenarios_dir / f"{out_name}.json").write_text(json.dumps(scenario, indent=2))
    (settings.scenarios_dir / f"{out_name}_ground_truth.json").write_text(json.dumps(gt, indent=2))
    return scenario
