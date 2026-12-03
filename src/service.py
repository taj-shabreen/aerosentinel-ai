"""AeroSentinelService: orchestrates ingestion -> perception -> events -> memory -> rules.

Responsibilities are kept separate:
  YOLO   -> objects + boxes            (src/vision/yolo_detector.py)
  Gemini -> contextual understanding   (src/vision/gemini_analyzer.py)
  Python -> validation, cross-check, event/alert logic (this package)"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import cv2

from config import Settings, get_settings
from src.alerts.manager import AlertManager
from src.event_processing.association import appearance_descriptor, associate_frame
from src.event_processing.extractor import build_events
from src.indexing.repository import Repository
from src.ingestion.ingest import FrameIngestor
from src.utils.logging_setup import get_logger, log, setup_logging
from src.vision.gemini_analyzer import GeminiVisionProvider, reconcile
from src.vision.models import GeminiAnalysis
from src.vision.yolo_detector import YoloDetector, annotate_image

logger = get_logger("service")


class AeroSentinelService:
    def __init__(self, settings: Optional[Settings] = None, detector=None, vision=None, memory=None):
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        setup_logging(self.settings.logs_dir)
        self.repo = Repository(self.settings.db_path)
        self.ingestor = FrameIngestor(self.repo, self.settings)
        self.detector = detector or YoloDetector(self.settings)
        self.vision = vision or GeminiVisionProvider(self.settings)
        self._memory = memory
        self.alerts = AlertManager(self.repo, self.settings)

    # ------------------------------------------------------------- memory
    @property
    def memory(self):
        if self._memory is None:
            from src.memory.vector_memory import VectorMemory
            self._memory = VectorMemory(self.settings)
        return self._memory

    # --------------------------------------------------------- perception
    def process_frame(self, frame_id: str) -> dict:
        frame = self.repo.get_frame(frame_id)
        if not frame:
            return {"frame_id": frame_id, "status": "failed", "error": "Frame not found."}
        try:
            return self._process(frame)
        except Exception as e:   # one bad frame must never crash a batch
            log(logger, 40, "frame processing failed", frame_id=frame_id, error=str(e))
            self.repo.update_frame(frame_id, processing_status="failed", error_message=f"{type(e).__name__}: {e}")
            return {"frame_id": frame_id, "status": "failed", "error": f"{type(e).__name__}: {e}"}

    def _process(self, frame: dict) -> dict:
        fid, img_path = frame["frame_id"], Path(frame["stored_path"])
        # 1) YOLO: objects only
        dets = self.detector.detect(img_path, fid)
        image = cv2.imread(str(img_path))
        for d in dets:
            d.appearance = appearance_descriptor(image, d.bbox)
        # 2) Evidence package: original, annotated, detections.json
        ev_dir = self.settings.evidence_dir / fid
        ev_dir.mkdir(parents=True, exist_ok=True)
        original = ev_dir / f"original{img_path.suffix}"
        shutil.copyfile(img_path, original)
        annotated = annotate_image(img_path, dets, ev_dir / "annotated.jpg")
        (ev_dir / "detections.json").write_text(json.dumps(
            {"frame_id": fid, "model": getattr(self.detector, "model_name", "yolo"),
             "detections": [{k: v for k, v in d.to_dict().items() if k != "appearance"} for d in dets]}, indent=2))
        # 3) Gemini: contextual understanding (independent of YOLO output)
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
        analysis: GeminiAnalysis = self.vision.analyze(img_path.read_bytes(), mime, frame["camera_zone"], frame["timestamp"])
        rec = reconcile({d.class_name for d in dets if not d.low_confidence}, analysis.data) if analysis.ok else None
        (ev_dir / "description.json").write_text(json.dumps(
            {"frame_id": fid, "gemini_status": analysis.status, "model": analysis.model, "error": analysis.error,
             "analysis": analysis.data, "yolo_vs_gemini": rec}, indent=2))
        # 4) Telemetry resolution (exact link, else nearest within tolerance)
        tel = (self.repo.telemetry_for_frame(fid) or
               self.repo.nearest_telemetry(frame["drone_id"], frame["timestamp"], self.settings.telemetry_match_tolerance_s))
        # 5) Persist + events
        self.repo.replace_detections(fid, [{
            "detection_id": d.detection_id, "frame_id": fid, "class_name": d.class_name, "confidence": d.confidence,
            "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2, "low_confidence": int(d.low_confidence),
            "appearance_json": json.dumps(d.appearance), "model": d.model} for d in dets])
        events = build_events(frame, dets, analysis, tel, str(annotated))
        self.repo.replace_events(fid, events)
        self.repo.update_frame(fid, processing_status="processed", annotated_path=str(annotated),
                               evidence_dir=str(ev_dir), scene_description=analysis.data.get("scene_description") or None,
                               gemini_status=analysis.status, analysis_json=json.dumps(analysis.data),
                               error_message=analysis.error if not analysis.ok else None)
        # 6) Associations + semantic memory
        self.repo.replace_associations_for_frame(fid, associate_frame(self.repo, self.repo.get_frame(fid), self.settings))
        try:
            self.memory.upsert_events(events)
        except Exception as e:
            log(logger, 40, "vector memory upsert failed", frame_id=fid, error=str(e))
        log(logger, 20, "frame processed", frame_id=fid, detections=len(dets), events=len(events),
            gemini=analysis.status, telemetry=bool(tel))
        return {"frame_id": fid, "status": "processed", "detections": len(dets), "events": len(events),
                "gemini_status": analysis.status, "gemini_error": analysis.error, "telemetry_matched": bool(tel)}

    def process_pending(self, retry_failed: bool = True, progress=None) -> list[dict]:
        todo = [f for f in self.repo.list_frames() if f["processing_status"] == "pending" or
                (retry_failed and f["processing_status"] == "failed")]
        results = []
        for i, f in enumerate(todo, 1):
            results.append(self.process_frame(f["frame_id"]))
            if progress:
                progress(i, len(todo), f["frame_id"])
        return results

    def run_rules(self) -> dict:
        return self.alerts.run_rules()

    # ------------------------------------------------------------ housekeeping
    def reset_all(self) -> None:
        self.repo.reset()
        for d in (self.settings.images_dir, self.settings.evidence_dir):
            for p in d.iterdir():
                if p.name == ".gitkeep":
                    continue
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        try:
            self.memory.reset()
        except Exception as e:
            log(logger, 30, "vector reset failed", error=str(e))
