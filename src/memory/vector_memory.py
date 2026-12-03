"""ChromaDB semantic memory over event descriptions.

SQLite remains the source of truth: every vector hit is re-hydrated from SQLite by event_id,
and the agent's structured filters never depend on vector search alone.

Embedding backends:
  hash            - deterministic hashed bag-of-words (offline, no model download, lexical-semantic only)
  chroma_default  - Chroma's default MiniLM embedding (better semantics, downloads a model on first use)"""
from __future__ import annotations

import hashlib
import re
from typing import Optional, Sequence

import numpy as np

from config import Settings
from src.utils.logging_setup import get_logger, log

logger = get_logger("memory")
DIM = 256
_STOP = {"the", "a", "an", "in", "at", "of", "and", "to", "is", "was", "on", "for", "with", "by"}
_ALIASES = {"people": "person", "persons": "person", "man": "person", "woman": "person", "pedestrian": "person",
            "vehicles": "vehicle", "lorry": "truck", "trucks": "truck", "cars": "car", "buses": "bus",
            "gate": "gate", "entrance": "gate"}


def hash_embed(text: str) -> list[float]:
    vec = np.zeros(DIM, dtype=np.float32)
    toks = [_ALIASES.get(t, t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]
    for t in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]:
        h = int(hashlib.md5(t.encode()).hexdigest(), 16)
        vec[h % DIM] += 1.0 if (h >> 8) % 2 == 0 else -1.0
    n = np.linalg.norm(vec)
    return (vec / n).tolist() if n else vec.tolist()


class VectorMemory:
    def __init__(self, settings: Settings, collection: str = "aerosentinel_events"):
        import chromadb
        self.settings = settings
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(settings.chroma_dir), settings=chromadb.config.Settings(anonymized_telemetry=False))
        self.use_hash = settings.embedding_backend != "chroma_default"
        self.collection_name = collection
        self.col = self.client.get_or_create_collection(
            collection, embedding_function=None if self.use_hash else _default_ef(),
            metadata={"hnsw:space": "cosine"})

    @property
    def backend(self) -> str:
        return "hash" if self.use_hash else "chroma_default"

    def count(self) -> int:
        return self.col.count()

    def reset(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.col = self.client.get_or_create_collection(
            self.collection_name, embedding_function=None if self.use_hash else _default_ef(),
            metadata={"hnsw:space": "cosine"})

    def upsert_events(self, events: Sequence[dict]) -> int:
        evs = [e for e in events if e.get("description")]
        if not evs:
            return 0
        docs = [self._doc(e) for e in evs]
        kw = dict(ids=[e["event_id"] for e in evs], documents=docs,
                  metadatas=[{"frame_id": e["frame_id"], "timestamp": e["timestamp"],
                              "zone": e.get("camera_zone") or "", "category": e.get("object_category") or "",
                              "event_type": e["event_type"]} for e in evs])
        if self.use_hash:
            kw["embeddings"] = [hash_embed(d) for d in docs]
        self.col.upsert(**kw)
        return len(evs)

    @staticmethod
    def _doc(e: dict) -> str:
        return (f"{e.get('object_category','')} {e['event_type']} in {e.get('camera_zone','')} "
                f"at {e['timestamp']}: {e['description']}")

    def query(self, text: str, n: int = 8, where: Optional[dict] = None) -> list[dict]:
        if self.col.count() == 0 or not text.strip():
            return []
        kw = dict(n_results=min(n, self.col.count()), where=where or None)
        if self.use_hash:
            kw["query_embeddings"] = [hash_embed(text)]
        else:
            kw["query_texts"] = [text]
        try:
            r = self.col.query(**kw)
        except Exception as e:
            log(logger, 40, "chroma query failed", error=str(e))
            return []
        return [{"event_id": i, "distance": round(float(d), 4), "document": doc}
                for i, d, doc in zip(r["ids"][0], r["distances"][0], r["documents"][0])]


def _default_ef():
    from chromadb.utils import embedding_functions
    return embedding_functions.DefaultEmbeddingFunction()
