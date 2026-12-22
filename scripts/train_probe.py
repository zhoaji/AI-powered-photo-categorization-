#!/usr/bin/env python3
"""Train personal Linear Probe calibration heads in <2 seconds from user tag overrides."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.calibration import LinearProbeCalibrator
from src.core.config import load_config
from src.core.db import PhotoDatabase
from src.core.vector_store import VectorStore


def main() -> int:
    cfg = load_config()
    db = PhotoDatabase(cfg.resolve_path(cfg.runtime["db_path"]))
    vs = VectorStore(cfg.resolve_path(cfg.runtime["lancedb_dir"]))
    cal = LinearProbeCalibrator(cfg.resolve_path(cfg.runtime["models_dir"]))

    emb_id = cfg.active_models["embedding"]
    overrides = db.export_user_golden_set()
    emb_map = vs.get_all_embeddings(emb_id)

    res = cal.train_from_overrides(emb_id, overrides, emb_map)
    print("=== Personal Linear Probe Calibration Training Result ===")
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
