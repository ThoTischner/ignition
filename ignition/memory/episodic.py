"""Episodic memory — long-term experience storage backed by ChromaDB."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import chromadb
import structlog

log = structlog.get_logger()

# Similarity threshold for deduplication (cosine distance).
# Below this distance, a new memory is considered a duplicate.
_DEDUP_DISTANCE_THRESHOLD = 0.08


class EpisodicMemory:
    """ChromaDB-backed episodic memory for storing and recalling experiences."""

    def __init__(self, persist_path: Path | None = None) -> None:
        if persist_path:
            persist_path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_path))
        else:
            self._client = chromadb.Client()

        self._collection = self._client.get_or_create_collection(
            name="episodic_memory",
            metadata={"hnsw:space": "cosine"},
        )

    def store(
        self,
        content: str,
        emotion: str = "neutral",
        valence: float = 0.0,
        arousal: float = 0.3,
        importance: float = 0.5,
        tags: list[str] | None = None,
    ) -> str | None:
        """Store an experience. Returns the memory ID, or None if deduplicated."""
        if not content or not content.strip():
            return None

        # Deduplication: check if a very similar memory already exists
        if self._collection.count() > 0:
            try:
                results = self._collection.query(
                    query_texts=[content],
                    n_results=1,
                )
                if (
                    results["distances"]
                    and results["distances"][0]
                    and results["distances"][0][0] < _DEDUP_DISTANCE_THRESHOLD
                ):
                    log.debug(
                        "episodic.dedup_skipped",
                        distance=round(results["distances"][0][0], 4),
                        existing=results["documents"][0][0][:60] if results["documents"][0] else "",
                    )
                    return None
            except Exception:
                pass  # On query failure, store anyway

        memory_id = str(uuid4())
        metadata = {
            "emotion": emotion,
            "valence": valence,
            "arousal": arousal,
            "importance": importance,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tags": ",".join(tags) if tags else "",
        }

        self._collection.add(
            ids=[memory_id],
            documents=[content],
            metadatas=[metadata],
        )

        log.debug("episodic.stored", memory_id=memory_id, emotion=emotion)
        return memory_id

    def recall(
        self,
        query: str,
        n_results: int = 5,
        current_valence: float | None = None,
        fetch_multiplier: int = 3,
    ) -> list[dict]:
        """Recall memories using weighted scoring across multiple factors.

        Score = semantic * 0.50 + importance * 0.25 + recency * 0.15 + emotional_match * 0.10

        Fetches n_results * fetch_multiplier candidates and returns the top n_results.
        """
        if self._collection.count() == 0:
            return []

        fetch_n = min(n_results * fetch_multiplier, self._collection.count())
        results = self._collection.query(
            query_texts=[query],
            n_results=fetch_n,
        )

        if not results["documents"] or not results["documents"][0]:
            return []

        now = datetime.now(timezone.utc)
        scored: list[dict] = []

        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            dist = results["distances"][0][i] if results["distances"] else 0.0

            # Semantic similarity (dominant factor)
            semantic = max(0.0, 1.0 - dist)

            # Importance (stored metadata)
            importance = float(meta.get("importance", 0.5))

            # Recency — slow decay, never forgets
            age_hours = 0.0
            ts = meta.get("timestamp")
            if ts:
                try:
                    mem_time = datetime.fromisoformat(ts)
                    age_hours = (now - mem_time).total_seconds() / 3600.0
                except (ValueError, TypeError):
                    pass
            recency = 1.0 / (1.0 + age_hours * 0.01)

            # Emotional match — mood-congruent recall
            emotional_match = 0.5  # neutral default
            if current_valence is not None:
                mem_valence = float(meta.get("valence", 0.0))
                emotional_match = 1.0 - abs(current_valence - mem_valence) / 2.0

            # Combined score
            score = (
                semantic * 0.50
                + importance * 0.25
                + recency * 0.15
                + emotional_match * 0.10
            )

            scored.append({
                "content": doc,
                "relevance": score,
                "semantic_relevance": semantic,
                **meta,
            })

        # Sort by combined score, return top N
        scored.sort(key=lambda m: m["relevance"], reverse=True)
        return scored[:n_results]

    @property
    def count(self) -> int:
        total = self._collection.count()
        # Don't count the seed marker
        if total > 0:
            try:
                existing = self._collection.get(ids=[self._SEED_MARKER_ID])
                if existing["ids"]:
                    return total - 1
            except Exception:
                pass
        return total

    _SEED_MARKER_ID = "__seed_marker__"

    def seed_memories(self, memories: list[dict]) -> None:
        """Bulk-load synthetic memories from soul seed. Only runs once ever."""
        if not memories:
            return

        # Check for explicit seed marker — survives even if runtime memories exist
        try:
            existing = self._collection.get(ids=[self._SEED_MARKER_ID])
            if existing["ids"]:
                log.info("episodic.already_seeded", existing=self._collection.count())
                return
        except Exception:
            pass  # Marker doesn't exist yet — proceed with seeding

        ids = [str(uuid4()) for _ in memories]
        documents = [m["content"] for m in memories]
        metadatas = [
            {
                "emotion": m.get("emotion", "neutral"),
                "valence": m.get("valence", 0.0),
                "arousal": m.get("arousal", 0.3),
                "importance": m.get("importance", 0.5),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "tags": ",".join(m.get("tags", [])),
                "synthetic": True,
            }
            for m in memories
        ]

        self._collection.add(ids=ids, documents=documents, metadatas=metadatas)

        # Write seed marker so we never re-seed
        self._collection.add(
            ids=[self._SEED_MARKER_ID],
            documents=["[seed marker — do not delete]"],
            metadatas=[{"synthetic": True, "marker": True, "timestamp": datetime.now(timezone.utc).isoformat()}],
        )
        log.info("episodic.seeded", count=len(memories))
