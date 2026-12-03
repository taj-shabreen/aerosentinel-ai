import json
import pytest
from src.ingestion.ingest import FrameIngestor, validate_image_bytes, IngestionError, make_frame_id
from src.telemetry.models import TelemetryRecord


@pytest.fixture
def ing(repo, settings):
    return FrameIngestor(repo, settings)


def test_valid_jpg_and_png_ingested_with_metadata(ing, repo, img_bytes):
    r1 = ing.ingest_bytes(img_bytes(1), "a.jpg", "2026-12-02T10:00:00", "Main Gate")
    r2 = ing.ingest_bytes(img_bytes(2, fmt=".png"), "b.png", "2026-12-02T10:01:00", "Loading Bay")
    assert r1.ok and r2.ok and r1.frame_id != r2.frame_id
    f = repo.get_frame(r1.frame_id)
    assert (f["width"], f["height"]) == (160, 120) and f["image_format"] == "JPEG"
    assert json.loads(f["metadata_json"])["size_bytes"] > 0
    assert repo.get_frame(r2.frame_id)["image_format"] == "PNG"


def test_frame_id_is_deterministic_and_timestamped():
    assert make_frame_id("2026-12-02T14:25:00", "abcdef123") == "FRM-20261202-142500-ABCDEF"


@pytest.mark.parametrize("name,data,msg", [
    ("x.gif", b"GIF89a", "Unsupported"),
    ("x.jpg", b"", "empty"),
    ("x.jpg", b"this is not an image", "valid image"),
    ("x.png", b"\x89PNG\r\n\x1a\n" + b"junk" * 10, "valid image"),
])
def test_invalid_files_rejected(ing, name, data, msg):
    r = ing.ingest_bytes(data, name, "2026-12-02T10:00:00", "Main Gate")
    assert r.status == "rejected" and msg.lower() in r.message.lower()


def test_oversize_and_tiny_rejected(ing, settings, img_bytes):
    big = settings.with_overrides(max_image_mb=0.001)
    assert "limit" in FrameIngestor(ing.repo, big).ingest_bytes(img_bytes(3), "a.jpg", "2026-12-02T10:00:00", "Main Gate").message
    r = ing.ingest_bytes(img_bytes(4, size=(32, 32)), "a.jpg", "2026-12-02T10:00:00", "Main Gate")
    assert r.status == "rejected" and "small" in r.message


def test_png_content_with_jpg_name_is_stored_as_png(ing, img_bytes):
    r = ing.ingest_bytes(img_bytes(5, fmt=".png"), "disguised.jpg", "2026-12-02T10:00:00", "Main Gate")
    assert r.ok  # content is a valid PNG; accepted and stored with the correct extension
    assert ing.repo.get_frame(r.frame_id)["stored_path"].endswith(".png")


def test_unknown_zone_and_bad_timestamp_rejected(ing, img_bytes):
    assert "zone" in ing.ingest_bytes(img_bytes(6), "a.jpg", "2026-12-02T10:00:00", "Roof").message.lower()
    assert ing.ingest_bytes(img_bytes(7), "a.jpg", "not-a-time", "Main Gate").status == "rejected"


def test_duplicate_content_not_stored_twice(ing, repo, img_bytes):
    data = img_bytes(8)
    a = ing.ingest_bytes(data, "a.jpg", "2026-12-02T10:00:00", "Main Gate")
    b = ing.ingest_bytes(data, "copy.jpg", "2026-12-02T10:05:00", "Parking Area")
    assert a.ok and b.status == "duplicate" and b.frame_id == a.frame_id
    assert len(repo.list_frames()) == 1


def test_telemetry_attached_to_frame(ing, repo, img_bytes):
    t = TelemetryRecord("DRN-01", "2026-12-02T10:00:00", 12.9, 77.6, 30, 80, "patrolling")
    r = ing.ingest_bytes(img_bytes(9), "a.jpg", "2026-12-02T10:00:00", "Main Gate", "DRN-01", t)
    assert repo.telemetry_for_frame(r.frame_id)["battery_pct"] == 80


def test_validate_returns_dimensions(settings, img_bytes):
    m = validate_image_bytes(img_bytes(10, size=(200, 100)), "a.jpg", settings)
    assert (m["width"], m["height"]) == (200, 100)
