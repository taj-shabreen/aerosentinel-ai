"""YOLO object detection (responsibility: WHAT objects are present and WHERE).
It never produces scene interpretation - that is Gemini's job."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2

from config import TARGET_CLASSES, Settings
from src.utils.logging_setup import get_logger, log
from src.vision.models import Detection

logger = get_logger("yolo")

CLASS_COLORS_BGR = {  # annotation colours (BGR)
    "person": (255, 200, 0), "car": (80, 200, 80), "truck": (0, 170, 255), "bus": (0, 120, 255),
    "bicycle": (200, 120, 255), "motorcycle": (255, 100, 160)}
LOW_CONF_COLOR = (0, 190, 255)


class DetectorUnavailable(RuntimeError):
    """YOLO could not be loaded (missing package or weights and no network)."""


class YoloDetector:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self.model_name = Path(settings.yolo_weights).name

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLO
        except Exception as e:  # ImportError or torch problems
            raise DetectorUnavailable(f"ultralytics/torch not available: {e}") from e
        weights = self.settings.yolo_weights
        try:
            self._model = YOLO(weights)  # downloads yolov8n.pt automatically if only a name is given
        except Exception as e:
            raise DetectorUnavailable(f"Could not load YOLO weights '{weights}': {e}") from e
        log(logger, 20, "YOLO model loaded", weights=weights)
        return self._model

    def detect(self, image_path: str | Path, frame_id: str) -> list[Detection]:
        model = self._load()
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot read image for detection: {image_path}")
        res = model.predict(img, conf=self.settings.yolo_conf, verbose=False)[0]
        out: list[Detection] = []
        names = res.names
        for box in res.boxes:
            cls = names[int(box.cls)]
            if cls not in TARGET_CLASSES:
                continue  # ignore COCO classes outside the security target set
            conf = float(box.conf)
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            out.append(Detection(
                detection_id="", frame_id=frame_id, class_name=cls, confidence=round(conf, 4),
                x1=x1, y1=y1, x2=x2, y2=y2,
                low_confidence=conf < self.settings.low_conf_threshold, model=self.model_name))
        out.sort(key=lambda d: (-d.confidence, d.x1))
        for i, d in enumerate(out, 1):
            d.detection_id = f"{frame_id}-D{i:02d}"
        return out


def annotate_image(image_path: str | Path, detections: list[Detection], out_path: str | Path) -> Path:
    """Draw boxes + labels. Low-confidence detections are drawn in amber with a '?' suffix."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image for annotation: {image_path}")
    h, w = img.shape[:2]
    thick = max(2, round(min(h, w) / 300))
    scale = max(0.5, min(h, w) / 1000)
    for d in detections:
        color = LOW_CONF_COLOR if d.low_confidence else CLASS_COLORS_BGR.get(d.class_name, (255, 255, 255))
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(img, p1, p2, color, thick)
        label = f"{d.class_name} {d.confidence:.2f}{'?' if d.low_confidence else ''}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick - 1))
        y0 = max(th + base, p1[1])
        cv2.rectangle(img, (p1[0], y0 - th - base), (p1[0] + tw + 6, y0), color, -1)
        cv2.putText(img, label, (p1[0] + 3, y0 - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20),
                    max(1, thick - 1), cv2.LINE_AA)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), img):
        raise IOError(f"Failed to write annotated image: {out}")
    return out
