"""Versioned vector storage layer backed by LanceDB (isolated per model_id)."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _sanitize_table_name(model_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", model_id)
    return f"embeddings_{clean}"


class VectorStore:
    """Stores L2-normalized image embeddings per model_id, enabling shadow re-indexing & A/B swap."""

    def __init__(self, lancedb_dir: str | Path) -> None:
        import lancedb

        self.lancedb_dir = Path(lancedb_dir)
        self.lancedb_dir.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.lancedb_dir))

    def _table_names(self) -> set[str]:
        if hasattr(self.db, "list_tables"):
            res = self.db.list_tables()
            tables = getattr(res, "tables", res)
            return set(tables)
        return set(self.db.table_names())

    def upsert_embeddings(
        self, model_id: str, items: list[tuple[str, np.ndarray]]
    ) -> None:
        """Batch upsert (photo_id, vector) pairs for a specific model_id."""
        if not items:
            return
        table_name = _sanitize_table_name(model_id)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        records = [
            {
                "photo_id": pid,
                "vector": np.asarray(vec, dtype=np.float32).tolist(),
                "model_id": model_id,
                "updated_at": now,
            }
            for pid, vec in items
        ]

        if table_name not in self._table_names():
            self.db.create_table(table_name, data=records)
            return

        tbl = self.db.open_table(table_name)
        pids = [pid for pid, _ in items]
        escaped = ", ".join(f"'{p}'" for p in pids)
        tbl.delete(f"photo_id IN ({escaped})")
        tbl.add(records)

    def get_embedding(self, model_id: str, photo_id: str) -> np.ndarray | None:
        table_name = _sanitize_table_name(model_id)
        if table_name not in self._table_names():
            return None
        tbl = self.db.open_table(table_name)
        rows = tbl.search().where(f"photo_id = '{photo_id}'", prefilter=True).limit(1).to_list()
        if not rows:
            return None
        return np.asarray(rows[0]["vector"], dtype=np.float32)

    def get_all_embeddings(self, model_id: str) -> dict[str, np.ndarray]:
        table_name = _sanitize_table_name(model_id)
        if table_name not in self._table_names():
            return {}
        tbl = self.db.open_table(table_name)
        rows = tbl.to_arrow().to_pylist()
        return {
            r["photo_id"]: np.asarray(r["vector"], dtype=np.float32)
            for r in rows
        }

    def search(
        self, model_id: str, query_vec: np.ndarray, top_k: int = 30
    ) -> list[dict[str, Any]]:
        """Semantic search by cosine similarity against stored normalized embeddings."""
        table_name = _sanitize_table_name(model_id)
        if table_name not in self._table_names():
            return []
        tbl = self.db.open_table(table_name)
        q = np.asarray(query_vec, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-8)
        rows = tbl.search(q.tolist()).metric("cosine").limit(top_k).to_list()
        results = []
        for r in rows:
            # LanceDB cosine distance = 1 - cosine_similarity
            dist = float(r.get("_distance", 1.0))
            results.append(
                {
                    "photo_id": r["photo_id"],
                    "similarity": round(1.0 - dist, 4),
                    "model_id": model_id,
                }
            )
        return results

    def count(self, model_id: str) -> int:
        table_name = _sanitize_table_name(model_id)
        if table_name not in self._table_names():
            return 0
        tbl = self.db.open_table(table_name)
        return int(tbl.count_rows())
