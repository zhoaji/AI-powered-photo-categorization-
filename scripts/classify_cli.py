#!/usr/bin/env python3
"""Convenient CLI entrypoint to scan & classify a NAS photo directory or query classified tags."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config
from src.core.db import PhotoDatabase
from src.core.vector_store import VectorStore
from src.providers.registry import ModelRegistry
from src.worker.pipeline import PhotoPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Local NAS Photo Classifier CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="Scan & classify a NAS photo folder")
    p_scan.add_argument("folder", type=Path, help="Path to photo directory")

    p_list = sub.add_parser("list", help="List classified photos by tags")
    p_list.add_argument("--tags", type=str, default=None, help="Comma-separated tags, e.g. 旅游照片,合照")
    p_list.add_argument("--match", choices=["all", "any"], default="all")

    p_search = sub.add_parser("search", help="Natural language semantic search")
    p_search.add_argument("query", type=str, help="Search text")

    sub.add_parser("refuse", help="Re-run Fusion Engine in sub-second time after editing taxonomy.yaml")

    p_reidx = sub.add_parser("reindex", help="Shadow re-index with a new embedding model from models.yaml")
    p_reidx.add_argument("model_id", type=str, help="e.g. siglip2_so400m_fp16")
    p_reidx.add_argument("--activate", action="store_true", help="Switch active model upon completion")

    args = parser.parse_args()
    cfg = load_config()
    db = PhotoDatabase(cfg.resolve_path(cfg.runtime["db_path"]))
    vs = VectorStore(cfg.resolve_path(cfg.runtime["lancedb_dir"]))
    reg = ModelRegistry(cfg)
    pipeline = PhotoPipeline(cfg, db, vs, reg)

    if args.cmd == "scan":
        summary = pipeline.run_scan_and_classify(args.folder)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("\nCategory Counts:", json.dumps(db.get_tag_statistics(), ensure_ascii=False))
    elif args.cmd == "list":
        tags = [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags else None
        res = db.query_photos(tags=tags, match=args.match)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "search":
        emb_id = cfg.active_models["embedding"]
        emb = reg.get_embedding_provider(emb_id)
        q_vec = emb.embed_texts([args.query])[0]
        hits = vs.search(emb_id, q_vec, top_k=15)
        for h in hits:
            p = db.get_photo(h["photo_id"])
            files = [f["file_path"] for f in (p["files"] if p else []) if not f["is_missing"]]
            tags = [t["tag"] for t in (p["tags"] if p else []) if t["state"] == "active"]
            print(f"[{h['similarity']:.4f}] {files[0] if files else h['photo_id']} -> {tags}")
    elif args.cmd == "refuse":
        print(json.dumps(pipeline.refuse_all(), ensure_ascii=False, indent=2))
    elif args.cmd == "reindex":
        print(
            json.dumps(
                pipeline.shadow_reindex(args.model_id, activate_on_complete=args.activate),
                ensure_ascii=False,
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
