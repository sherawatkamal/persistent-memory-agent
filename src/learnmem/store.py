"""Persistent memories in Mem0, scoped by user, with complete removal of deleted text.

Every method takes the user id of the authenticated caller. Reads filter by it, and records read
by id are checked against it, so one user's memories cannot be reached through another account.

Mem0 keeps a history table with the old and new text of every change, including deletions. A
deleted or corrected value would survive there, so this store removes those rows after each
change and keeps its own audit log without content.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from learnmem.config import Settings

STANDING = frozenset({"preference", "goal"})


class NotFound(KeyError):
    """No memory with this id belongs to the caller. Also raised for other users' ids."""


class LimitReached(ValueError):
    """The user already has the maximum number of memories."""


class MemoryRecord(BaseModel):
    id: str
    category: str
    key: str
    text: str
    created_at: str | None = None
    updated_at: str | None = None
    score: float | None = None


class HashingEmbedder:
    """Deterministic word-hashing vectors for tests and CI. Not semantic: shared words only."""

    dims = 384

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        vector = [0.0] * self.dims
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            stem = word[:5]
            digest = hashlib.sha256(stem.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dims] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_batch(self, texts: list[str], memory_action: str = "add") -> list[list[float]]:
        return [self.embed(t, memory_action) for t in texts]


class MemoryStore:
    def __init__(self, settings: Settings, clock: Callable[[], float] = time.time) -> None:
        from mem0 import Memory  # imported late: the package sets Mem0's environment first

        self.settings, self.clock = settings, clock
        root = settings.data_dir
        root.mkdir(parents=True, exist_ok=True)
        self.history_db = root / "mem0_history.db"
        local = settings.embedder == "minilm"
        embedder: dict[str, Any] = (
            {"provider": "huggingface",
             "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"}}
            if local  # the "openai" embedder is replaced below and never called
            else {"provider": "openai", "config": {"api_key": "unused", "embedding_dims": 384}}
        )  # fmt: skip
        self.memory = Memory.from_config(
            {
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "path": str(root / "qdrant"),
                        "collection_name": "memories",
                        "embedding_model_dims": 384,
                        "on_disk": True,
                    },
                },
                "embedder": embedder,
                # Mem0 requires an LLM configuration; this project never lets Mem0 call it.
                "llm": {
                    "provider": "openai",
                    "config": {"api_key": "unused", "openai_base_url": "http://127.0.0.1:9/v1"},
                },
                "history_db_path": str(self.history_db),
            }
        )
        if not local:
            self.memory.embedding_model = HashingEmbedder()
        self._refuse_entity_extraction()
        self.lock = threading.RLock()
        self.audit: list[tuple[float, str, str, str]] = []
        self._harden_vector_storage()
        self.cache: dict[tuple[str, str], tuple[float, list[MemoryRecord]]] = {}

    # Reads

    def all(self, user_id: str) -> list[MemoryRecord]:
        with self.lock:
            rows = self.memory.get_all(filters={"user_id": user_id}, top_k=1000)["results"]
        records = [self._record(r) for r in rows if self._owned(r, user_id)]
        return sorted(records, key=lambda r: (r.category, r.key))

    def search(self, user_id: str, query: str) -> list[MemoryRecord]:
        """Relevant memories above the similarity threshold. Results are cached per user."""
        cache_key = (user_id, " ".join(query.lower().split()))
        with self.lock:
            hit = self.cache.get(cache_key)
            if hit and self.clock() - hit[0] < self.settings.cache_ttl_s:
                return hit[1]
            rows = self.memory.search(
                query,
                filters={"user_id": user_id},
                top_k=self.settings.top_k,
                threshold=self.settings.min_score,
            )["results"]
            records = [self._record(r) for r in rows if self._owned(r, user_id)]
            self.cache[cache_key] = (self.clock(), records)
            return records

    def context(self, user_id: str, query: str) -> list[MemoryRecord]:
        """What the tutor sees: the standing profile, then memories similar to the message.

        Preferences and goals shape almost every answer but are rarely similar to a question
        ("I prefer videos" scores 0.27 against "How should I learn SQL joins?"), so the most
        recent few are always included. Other categories must pass the similarity threshold.
        """
        standing = [r for r in self.all(user_id) if r.category in STANDING]
        standing.sort(key=lambda r: r.updated_at or "", reverse=True)
        chosen = standing[: self.settings.max_standing]
        ids = {r.id for r in chosen}
        similar = [r for r in self.search(user_id, query) if r.category not in STANDING]
        return chosen + [r for r in similar if r.id not in ids]

    def get(self, user_id: str, memory_id: str) -> MemoryRecord:
        with self.lock:
            row = self.memory.get(memory_id) if _is_uuid(memory_id) else None
        if not row or not self._owned(row, user_id):
            raise NotFound(memory_id)
        return self._record(row)

    def by_key(self, user_id: str, key: str) -> MemoryRecord | None:
        return next((r for r in self.all(user_id) if r.key == key), None)

    # Writes

    def remember(
        self, user_id: str, category: str, key: str, text: str
    ) -> tuple[str, MemoryRecord]:
        """Store a memory, or correct the existing one with the same key."""
        with self.lock:
            existing = self.by_key(user_id, key)
            if existing:
                return "corrected", self.correct(user_id, existing.id, text, category)
            if len(self.all(user_id)) >= self.settings.max_memories_per_user:
                raise LimitReached(f"limit of {self.settings.max_memories_per_user} memories")
            result = self.memory.add(
                [{"role": "user", "content": text}],
                user_id=user_id,
                metadata={"category": category, "key": key},
                infer=False,
            )["results"][0]
            self._changed(user_id, "created", result["id"])
            return "created", self.get(user_id, result["id"])

    def correct(
        self, user_id: str, memory_id: str, text: str, category: str | None = None
    ) -> MemoryRecord:
        with self.lock:
            current = self.get(user_id, memory_id)
            metadata = {"category": category or current.category, "key": current.key}
            self.memory.update(memory_id, text=text, metadata=metadata)
            self._changed(user_id, "corrected", memory_id)
            return self.get(user_id, memory_id)

    def delete(self, user_id: str, memory_id: str) -> None:
        with self.lock:
            self.get(user_id, memory_id)
            self.memory.delete(memory_id)
            self._changed(user_id, "deleted", memory_id)

    def delete_all(self, user_id: str) -> int:
        with self.lock:
            records = self.all(user_id)
            for record in records:
                self.delete(user_id, record.id)
            return len(records)

    def _changed(self, user_id: str, event: str, memory_id: str) -> None:
        """Remove superseded text from Mem0's history and drop the user's cached searches."""
        with sqlite3.connect(self.history_db) as db:
            if event == "created":
                db.execute(
                    "DELETE FROM history WHERE memory_id = ? AND event != 'ADD'", (memory_id,)
                )
            else:
                db.execute("DELETE FROM history WHERE memory_id = ?", (memory_id,))
            db.execute("DELETE FROM messages")
        with sqlite3.connect(self.history_db) as db:
            db.execute("VACUUM")
        self._harden_vector_storage()
        for cache_key in [k for k in self.cache if k[0] == user_id]:
            del self.cache[cache_key]
        self.audit.append((self.clock(), user_id, event, memory_id))

    @staticmethod
    def _refuse_entity_extraction() -> None:
        """Mem0 links entities (words of a memory) in a second collection when spaCy is
        installed, and cleans it up only in the process that created them. Deletion could then
        leave fragments behind, so this configuration is refused."""
        import importlib.util

        if importlib.util.find_spec("spacy") is not None:
            raise RuntimeError("spaCy is installed: Mem0 entity linking would keep fragments of "
                               "deleted memories. Remove spaCy from this environment.")  # fmt: skip

    def _harden_vector_storage(self) -> None:
        """Make SQLite zero deleted rows in Qdrant's local files.

        Qdrant's embedded mode keeps points in SQLite, which leaves deleted bytes in free pages.
        This reaches into Qdrant's private objects, so it fails loudly if they ever change.
        """
        try:
            collections = self.memory.vector_store.client._client.collections
            connections = [c.storage.storage for c in collections.values() if c.storage]
        except AttributeError as exc:
            raise RuntimeError("cannot enable secure deletion in this Qdrant version") from exc
        if not connections:
            raise RuntimeError("Qdrant is not persisting to disk")
        for connection in connections:
            connection.execute("PRAGMA secure_delete = ON")

    # Verification

    def residue(self, user_id: str, memory_id: str | None, text: str) -> dict[str, Any]:
        """Where a removed value can still be found. Every entry should be False or empty.

        Pass ``memory_id`` after a deletion, and None after a correction.
        """
        needle = text.encode()
        files = [p for p in self.settings.data_dir.rglob("*") if p.is_file()]
        with self.lock:
            vector = (
                bool(memory_id) and self.memory.vector_store.get(vector_id=memory_id) is not None
            )
            search = any(text in r.text for r in self.memory_search_uncached(user_id, text))
            listed = any(text in r.text for r in self.all(user_id))
            cached = any(text in r.text for _, rs in self.cache.values() for r in rs)
            with sqlite3.connect(self.history_db) as db:
                history = bool(
                    db.execute(
                        "SELECT 1 FROM history WHERE memory_id = ? OR old_memory LIKE ? "
                        "OR new_memory LIKE ?",
                        (memory_id or "", f"%{text}%", f"%{text}%"),
                    ).fetchone()
                )
        return {
            "vector_store": vector,
            "search": search,
            "listing": listed,
            "cache": cached,
            "history_table": history,
            "raw_files": sorted(
                str(p.relative_to(self.settings.data_dir))
                for p in files
                if needle in p.read_bytes()
            ),
        }

    def memory_search_uncached(self, user_id: str, query: str) -> list[MemoryRecord]:
        rows = self.memory.search(query, filters={"user_id": user_id}, top_k=50, threshold=0.0)
        return [self._record(r) for r in rows["results"] if self._owned(r, user_id)]

    def close(self) -> None:
        self.memory.close()

    @staticmethod
    def _owned(row: dict[str, Any], user_id: str) -> bool:
        return row.get("user_id") == user_id

    @staticmethod
    def _record(row: dict[str, Any]) -> MemoryRecord:
        metadata = row.get("metadata") or {}
        return MemoryRecord(
            id=row["id"],
            category=metadata.get("category", "unknown"),
            key=metadata.get("key", "unknown"),
            text=row["memory"],
            created_at=row.get("created_at"),
            updated_at=row.get("updated_at"),
            score=row.get("score"),
        )


def _is_uuid(value: str) -> bool:
    return (
        re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", value)
        is not None
    )
