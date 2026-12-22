#!/usr/bin/env python3
"""End-to-end Hard-Case & Anti-False-Positive Evaluation Harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config
from src.core.db import PhotoDatabase
from src.core.vector_store import VectorStore
from src.providers.registry import ModelRegistry
from src.worker.pipeline import PhotoPipeline


def run_evaluation(fixtures_dir: Path, manifest_path: Path, work_dir: Path) -> dict[str, Any]:
    cfg = load_config()
    # Isolate evaluation DB/vectors into work_dir so production DB isn't polluted
    cfg.models["runtime"]["db_path"] = str(work_dir / "eval.db")
    cfg.models["runtime"]["lancedb_dir"] = str(work_dir / "lancedb")
    cfg.models["runtime"]["work_cache_dir"] = str(work_dir / "cache_work")
    cfg.models["runtime"]["thumbs_dir"] = str(work_dir / "thumbs")
    cfg.ensure_dirs()

    db = PhotoDatabase(cfg.resolve_path(cfg.runtime["db_path"]))
    vs = VectorStore(cfg.resolve_path(cfg.runtime["lancedb_dir"]))
    reg = ModelRegistry(cfg)
    pipeline = PhotoPipeline(cfg, db, vs, reg)

    scan_res = pipeline.run_scan_and_classify(fixtures_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    all_photos = db.list_all_photos_metadata()
    by_filename: dict[str, dict[str, Any]] = {}
    for p in all_photos:
        full = db.get_photo(p["photo_id"])
        if not full:
            continue
        for f in full["files"]:
            by_filename[Path(f["file_path"]).name] = full

    case_reports: list[dict[str, Any]] = []
    passed_cases = 0

    for item in manifest["cases"]:
        fname = item["filename"]
        must_have = set(item.get("must_have", []))
        must_not_have = set(item.get("must_not_have", []))
        photo = by_filename.get(fname)
        if not photo:
            case_reports.append(
                {"filename": fname, "passed": False, "error": "not_indexed"}
            )
            continue

        pred_tags = {t["tag"] for t in photo["tags"] if t["state"] == "active"}
        missing_req = sorted(must_have - pred_tags)
        forbidden_hit = sorted(must_not_have & pred_tags)
        ok = (len(missing_req) == 0) and (len(forbidden_hit) == 0)
        if ok:
            passed_cases += 1

        signals = db.get_signals_for_photo(photo["photo_id"])
        face_cands = signals.get("face_gate1", {}).get("payload", {}).get("candidates", [])

        case_reports.append(
            {
                "filename": fname,
                "description": item.get("description", ""),
                "passed": ok,
                "predicted_tags": [
                    {"tag": t["tag"], "conf": t["confidence"], "source": t["source"]}
                    for t in photo["tags"]
                    if t["state"] == "active"
                ],
                "must_have": sorted(must_have),
                "must_not_have": sorted(must_not_have),
                "missing_required": missing_req,
                "false_positive_forbidden": forbidden_hit,
                "raw_scrfd_detections": len(face_cands),
                "gate1_passed": sum(1 for c in face_cands if c.get("passed_gate1")),
            }
        )

    total = len(manifest["cases"])
    report = {
        "total_cases": total,
        "passed_cases": passed_cases,
        "pass_rate": round(passed_cases / max(1, total), 4),
        "pipeline_summary": scan_res,
        "cases": case_reports,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=PROJECT_ROOT / "tests" / "fixtures" / "hard_cases",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "tests" / "fixtures" / "hard_cases" / "manifest.json",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval_run",
    )
    args = parser.parse_args()

    if not args.manifest.exists():
        print(f"Manifest not found: {args.manifest}", file=sys.stderr)
        return 1

    rep = run_evaluation(args.fixtures_dir, args.manifest, args.work_dir)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(
        f"\n=== Hard-Case Evaluation Summary: {rep['passed_cases']}/{rep['total_cases']} "
        f"({rep['pass_rate'] * 100:.1f}%) PASSED ==="
    )
    return 0 if rep["passed_cases"] == rep["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
