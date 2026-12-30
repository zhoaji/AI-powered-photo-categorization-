"""Versioned vector storage layer backed by LanceDB with O(1) memory index & batched disk commits."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re
import threading
from typing import Any, Iterator

import numpy as np


def _sanitize_table_name(model_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", model_id)
    return f"embeddings_{clean}"


class VectorStore:
    """
    Stores L2-normalized image embeddings per model_id, enabling shadow re-indexing & A/B swap.
    Maintains a thread-safe write-through in-memory index and optional batch write coalescing
    so scan pipelines don't create 2 fragmented Lance commits per photo across all CPU cores.
    """

    def __init__(self, lancedb_dir: str | Path) -> None:
        import lancedb

        self.lancedb_dir = Path(lancedb_dir)
        self.lancedb_dir.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.lancedb_dir))
        self._lock = threading.RLock()
        self._mem_cache: dict[str, dict[str, np.ndarray]] = {}
        self._durable_ids: dict[str, set[str]] = {}
        self._pending_upserts: dict[str, dict[str, np.ndarray]] = {}
        self._batch_depth = 0

    @property
    def is_batching(self) -> bool:
        with self._lock:
            return self._batch_depth > 0

    def _table_names(self) -> set[str]:
        if hasattr(self.db, "list_tables"):
            res = self.db.list_tables()
            tables = getattr(res, "tables", res)
            return set(tables)
        return set(self.db.table_names())

    def _ensure_model_cache(self, model_id: str) -> dict[str, np.ndarray]:
        with self._lock:
            cached = self._mem_cache.get(model_id)
            if cached is not None:
                return cached
            table_name = _sanitize_table_name(model_id)
            loaded: dict[str, np.ndarray] = {}
            if table_name in self._table_names():
                tbl = self.db.open_table(table_name)
                for r in tbl.to_arrow().to_pylist():
                    loaded[str(r["photo_id"])] = np.asarray(r["vector"], dtype=np.float32)
            self._mem_cache[model_id] = loaded
            self._durable_ids[model_id] = set(loaded.keys())
            return loaded

    def get_durable_ids(self, model_id: str) -> set[str]:
        """Return photo_ids whose vectors are durably committed to LanceDB on disk."""
        with self._lock:
            self._ensure_model_cache(model_id)
            return set(self._durable_ids.get(model_id, set()))

    def _flush_model_locked(self, model_id: str) -> None:
        pending = self._pending_upserts.get(model_id)
        if not pending:
            return
        cache = self._ensure_model_cache(model_id)
        items = list(pending.items())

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

        existing_tables = self._table_names()
        durable = self._durable_ids.setdefault(model_id, set())
        if table_name not in existing_tables:
            self.db.create_table(table_name, data=records)
            for pid, vec in items:
                durable.add(pid)
                cache[pid] = np.asarray(vec, dtype=np.float32)
                pending.pop(pid, None)
            return

        tbl = self.db.open_table(table_name)
        # Only delete photo_ids that already exist on disk to avoid unnecessary delete scans on brand-new photos
        existing_on_disk = [pid for pid, _ in items if pid in durable]
        for start in range(0, len(existing_on_disk), 200):
            chunk_pids = existing_on_disk[start : start + 200]
            escaped = ", ".join(f"'{p}'" for p in chunk_pids)
            tbl.delete(f"photo_id IN ({escaped})")
        tbl.add(records)
        for pid, vec in items:
            durable.add(pid)
            cache[pid] = np.asarray(vec, dtype=np.float32)
            pending.pop(pid, None)

    def flush(self) -> None:
        """Flush all coalesced embedding writes to LanceDB in one clean batch per model_id."""
        with self._lock:
            for mid in list(self._pending_upserts.keys()):
                self._flush_model_locked(mid)

    @contextmanager
    def batch_writes(self) -> Iterator[None]:
        """Coalesce single-photo upsert_embeddings calls into bulk LanceDB commits."""
        with self._lock:
            self._batch_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._batch_depth = max(0, self._batch_depth - 1)
                if self._batch_depth == 0:
                    self.flush()

    def upsert_embeddings(
        self, model_id: str, items: list[tuple[str, np.ndarray]]
    ) -> None:
        """Batch upsert (photo_id, vector) pairs for a specific model_id."""
        if not items:
            return
        with self._lock:
            cache = self._ensure_model_cache(model_id)
            pend = self._pending_upserts.setdefault(model_id, {})
            for pid, vec in items:
                arr = np.asarray(vec, dtype=np.float32)
                cache[pid] = arr
                pend[pid] = arr

            if self._batch_depth == 0 or len(pend) >= 16:
                self._flush_model_locked(model_id)

    def get_embedding(self, model_id: str, photo_id: str) -> np.ndarray | None:
        with self._lock:
            cache = self._ensure_model_cache(model_id)
            vec = cache.get(photo_id)
            return vec.copy() if vec is not None else None

    def get_all_embeddings(self, model_id: str) -> dict[str, np.ndarray]:
        with self._lock:
            cache = self._ensure_model_cache(model_id)
            return dict(cache)

    def search(
        self, model_id: str, query_vec: np.ndarray, top_k: int = 30
    ) -> list[dict[str, Any]]:
        """Fast cosine similarity search against normalized embeddings (flushes pending writes if needed)."""
        with self._lock:
            self._flush_model_locked(model_id)
            cache = self._ensure_model_cache(model_id)
            if not cache:
                return []
            pids = list(cache.keys())
            mat = np.stack([cache[p] for p in pids], axis=0)

        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-8:
            q = q / q_norm
        m_norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat_normed = mat / np.maximum(m_norms, 1e-8)
        sims = mat_normed @ q
        k = min(int(top_k), len(pids))
        if k <= 0:
            return []
        top_idx = np.argsort(sims)[::-1][:k]
        return [
            {
                "photo_id": pids[int(i)],
                "similarity": round(float(sims[int(i)]), 4),
                "model_id": model_id,
            }
            for i in top_idx
        ]

    def count(self, model_id: str) -> int:
        with self._lock:
            cache = self._ensure_model_cache(model_id)
            return len(cache)
