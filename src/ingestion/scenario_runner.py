"""Loads a scenario file and pushes it through the real pipeline. Ground truth is never read here."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

from config import ROOT_DIR
from src.service import AeroSentinelService
from src.telemetry.models import TelemetryRecord


def _resolve(p: str, base: Path) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    for b in (base, ROOT_DIR, base.parent):
        if (b / q).exists():
            return b / q
    return ROOT_DIR / q


def run_scenario(service: AeroSentinelService, scenario_path: str | Path, process: bool = True,
                 progress: Optional[Callable] = None) -> dict:
    sp = Path(scenario_path)
    sc = json.loads(sp.read_text())
    base = sp.parent
    tel_recs = json.loads(_resolve(sc["telemetry_file"], base).read_text()) if sc.get("telemetry_file") else []
    n_tel = service.repo.insert_telemetry_many(TelemetryRecord(**r).to_dict() for r in tel_recs)
    results = []
    for f in sc["frames"]:
        res = service.ingestor.ingest_path(_resolve(f["file"], base), f["timestamp"], f["camera_zone"], f["drone_id"])
        results.append({"file": f["file"], "status": res.status, "frame_id": res.frame_id, "message": res.message})
    processed = service.process_pending(progress=progress) if process else []
    alerts = service.run_rules() if process else {}
    return {"telemetry_records": n_tel, "ingest": results, "processed": processed, "alerts": alerts}
