"""Image ingestion: validation, unique frame IDs, metadata, de-duplication, storage."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from config import Settings
from src.indexing.repository import Repository
from src.telemetry.models import TelemetryRecord
from src.utils.logging_setup import get_logger, log
from src.utils.timeutils import iso, parse_ts

logger = get_logger("ingestion")


class IngestionError(Exception):
    """Raised for rejected inputs; message is safe to show to users."""


@dataclass
class IngestResult:
    status: str                    # ingested | duplicate | rejected
    frame_id: Optional[str]
    message: str
    filename: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ingested"


def validate_image_bytes(data: bytes, filename: str, settings: Settings) -> dict:
    """Validate and return metadata. Raises IngestionError on any problem."""
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise IngestionError(f"Unsupported file type '{ext or 'none'}'. Allowed: {', '.join(settings.allowed_extensions)}")
    if not data:
        raise IngestionError("File is empty.")
    if len(data) > settings.max_image_mb * 1024 * 1024:
        raise IngestionError(f"File is {len(data)/1048576:.1f} MB; limit is {settings.max_image_mb:g} MB.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            fmt, (w, h), mode = im.format, im.size, im.mode
            exif_dt = None
            try:
                exif_dt = (im.getexif() or {}).get(306)
            except Exception:  # pragma: no cover - EXIF is optional
                pass
    except Exception as e:  # incl. plugin probing errors (e.g. missing optional HEIF plugin) on garbage input
        raise IngestionError(f"Not a valid image file ({type(e).__name__}).") from e
    if fmt not in ("JPEG", "PNG"):
        raise IngestionError(f"Image content is {fmt}, only JPEG/PNG are supported.")
    if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
        raise IngestionError("Image could not be decoded by OpenCV (corrupt data).")
    if min(w, h) < settings.min_image_px:
        raise IngestionError(f"Image too small ({w}x{h}); minimum side is {settings.min_image_px}px.")
    return {"width": w, "height": h, "format": fmt, "mode": mode, "size_bytes": len(data),
            "exif_datetime": exif_dt, "extension": ".png" if fmt == "PNG" else ".jpg"}


def make_frame_id(timestamp: str, sha256: str) -> str:
    return f"FRM-{parse_ts(timestamp):%Y%m%d-%H%M%S}-{sha256[:6].upper()}"


class FrameIngestor:
    def __init__(self, repo: Repository, settings: Settings):
        self.repo, self.settings = repo, settings

    def ingest_bytes(self, data: bytes, filename: str, timestamp: Union[str, datetime],
                     camera_zone: str, drone_id: str = "DRN-01",
                     telemetry: Optional[TelemetryRecord] = None) -> IngestResult:
        try:
            if camera_zone not in self.settings.zones:
                raise IngestionError(f"Unknown camera zone '{camera_zone}'. Valid: {', '.join(self.settings.zones)}")
            try:
                ts = iso(timestamp)
            except ValueError as e:
                raise IngestionError(str(e)) from e
            if not drone_id or not drone_id.strip():
                raise IngestionError("drone_id is required.")
            meta = validate_image_bytes(data, filename, self.settings)
            sha = hashlib.sha256(data).hexdigest()
            existing = self.repo.find_frame_by_hash(sha)
            if existing:
                log(logger, 20, "duplicate frame skipped", filename=filename, existing=existing["frame_id"])
                return IngestResult("duplicate", existing["frame_id"],
                                    f"Duplicate of {existing['frame_id']} (identical image content).", filename)
            frame_id = make_frame_id(ts, sha)
            stored = self.settings.images_dir / f"{frame_id}{meta['extension']}"
            self.settings.images_dir.mkdir(parents=True, exist_ok=True)
            stored.write_bytes(data)
            rec = {"frame_id": frame_id, "sha256": sha, "filename": filename, "stored_path": str(stored),
                   "width": meta["width"], "height": meta["height"], "size_bytes": meta["size_bytes"],
                   "image_format": meta["format"], "timestamp": ts, "drone_id": drone_id.strip(),
                   "camera_zone": camera_zone, "metadata_json": json.dumps(meta),
                   "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            if not self.repo.insert_frame(rec):   # race / same id: treat as duplicate
                stored.unlink(missing_ok=True)
                return IngestResult("duplicate", frame_id, "Duplicate frame record.", filename)
            if telemetry is not None:
                telemetry.frame_id = frame_id
                self.repo.insert_telemetry(telemetry.to_dict())
            log(logger, 20, "frame ingested", frame_id=frame_id, zone=camera_zone, ts=ts)
            return IngestResult("ingested", frame_id, "Frame ingested.", filename)
        except IngestionError as e:
            log(logger, 30, "ingestion rejected", filename=filename, reason=str(e))
            return IngestResult("rejected", None, str(e), filename)

    def ingest_path(self, path: Union[str, Path], timestamp, camera_zone: str, drone_id: str = "DRN-01",
                    telemetry: Optional[TelemetryRecord] = None) -> IngestResult:
        p = Path(path)
        try:
            data = p.read_bytes()
        except OSError as e:
            return IngestResult("rejected", None, f"Cannot read file: {e}", p.name)
        return self.ingest_bytes(data, p.name, timestamp, camera_zone, drone_id, telemetry)
