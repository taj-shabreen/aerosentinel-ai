"""Compares REAL pipeline output with separately stored ground truth. Reports measured numbers only."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from config import TARGET_CLASSES
from src.indexing.repository import Repository


def evaluate(repo: Repository, ground_truth_path: str | Path) -> dict:
    gt = json.loads(Path(ground_truth_path).read_text())
    rows, exact, abs_err, tp, fp, fn = [], 0, 0, 0, 0, 0
    for f in repo.list_frames():
        name = Path(f["filename"]).name
        g = gt["frames"].get(name)
        if not g:
            continue
        dets = [d for d in repo.get_detections(f["frame_id"])]
        pred_all = Counter(d["class_name"] for d in dets)
        pred_conf = Counter(d["class_name"] for d in dets if not d["low_confidence"])
        exp = Counter(g["expected_counts"])
        match = all(pred_all.get(c, 0) == exp.get(c, 0) for c in TARGET_CLASSES)
        exact += match
        for c in TARGET_CLASSES:
            abs_err += abs(pred_all.get(c, 0) - exp.get(c, 0))
            tp += min(pred_all.get(c, 0), exp.get(c, 0))
            fp += max(0, pred_all.get(c, 0) - exp.get(c, 0))
            fn += max(0, exp.get(c, 0) - pred_all.get(c, 0))
        rows.append({"frame_id": f["frame_id"], "file": name, "expected": dict(exp), "predicted_all": dict(pred_all),
                     "predicted_confident": dict(pred_conf), "exact_match": match,
                     "telemetry_expected": g.get("expected_telemetry"),
                     "telemetry_matched": bool(repo.telemetry_for_frame(f["frame_id"]) or
                                               not any(e["event_type"] == "telemetry_missing"
                                                       for e in repo.search_events(frame_id=f["frame_id"]))),
                     "note": g.get("note")})
    n = len(rows)
    exp_rules = set(gt.get("expected_alert_rules", []))
    got_rules = {a["rule"] for a in repo.list_alerts()}
    return {
        "frames_evaluated": n, "frames_exact_count_match": exact,
        "exact_match_rate": round(exact / n, 3) if n else None,
        "object_precision": round(tp / (tp + fp), 3) if (tp + fp) else None,
        "object_recall": round(tp / (tp + fn), 3) if (tp + fn) else None,
        "mean_abs_count_error_per_frame": round(abs_err / n, 3) if n else None,
        "expected_rules": sorted(exp_rules), "triggered_rules": sorted(got_rules),
        "rules_missing": sorted(exp_rules - got_rules), "rules_unexpected": sorted(got_rules - exp_rules),
        "per_frame": rows,
        "caveat": "Small demo set (derived from 2 stock photos); numbers illustrate the pipeline, not model quality.",
    }
