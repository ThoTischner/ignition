"""Memory consolidation — merges similar memories during sleep."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import structlog

from ignition.cognition.router import ModelRouter
from ignition.core.config import ModelTier
from ignition.memory.episodic import EpisodicMemory

log = structlog.get_logger()

_CONSOLIDATION_PROMPT = """\
Summarize these related memories into ONE consolidated memory (2-3 sentences).
Capture the emotional essence. First person. Only the memory text, nothing else.

{memories}
"""


class MemoryConsolidator:
    """Consolidates clusters of similar memories during sleep."""

    def __init__(
        self,
        episodic_memory: EpisodicMemory,
        router: ModelRouter,
        max_per_cycle: int = 1,
    ) -> None:
        self._memory = episodic_memory
        self._router = router
        self._max_per_cycle = max_per_cycle
        self.consolidated_count: int = 0

    async def consolidate_one_cluster(self) -> bool:
        """Find and consolidate one cluster of similar memories.

        Returns True if a cluster was consolidated.
        """
        collection = self._memory._collection
        total = collection.count()
        if total < 3:
            return False

        # Get all non-consolidated, non-marker memories
        all_results = collection.get(
            where={"$and": [
                {"consolidated": {"$ne": True}},
                {"marker": {"$ne": True}},
            ]},
            include=["documents", "metadatas", "embeddings"],
        )

        # Fallback: if the $and filter fails (metadata keys may not exist),
        # get all and filter manually
        if not all_results["ids"]:
            all_results = collection.get(include=["documents", "metadatas"])
            if not all_results["ids"]:
                return False
            # Manual filter
            filtered_ids = []
            filtered_docs = []
            filtered_metas = []
            for i, mid in enumerate(all_results["ids"]):
                meta = all_results["metadatas"][i] if all_results["metadatas"] else {}
                if mid == self._memory._SEED_MARKER_ID:
                    continue
                if meta.get("consolidated"):
                    continue
                if meta.get("marker"):
                    continue
                filtered_ids.append(mid)
                filtered_docs.append(all_results["documents"][i])
                filtered_metas.append(meta)
            if len(filtered_ids) < 3:
                return False
            all_results = {
                "ids": filtered_ids,
                "documents": filtered_docs,
                "metadatas": filtered_metas,
            }

        ids = all_results["ids"]
        docs = all_results["documents"]
        metas = all_results["metadatas"]

        if len(ids) < 3:
            return False

        # Find first cluster: query each memory for close neighbors
        visited: set[str] = set()
        for i, doc in enumerate(docs):
            if ids[i] in visited:
                continue

            # Query for similar memories
            try:
                neighbors = collection.query(
                    query_texts=[doc],
                    n_results=min(10, total),
                )
            except Exception:
                continue

            if not neighbors["ids"] or not neighbors["ids"][0]:
                continue

            # Find cluster members (cosine distance < 0.30)
            # 0.30 ≈ 70% similarity — memories about the same topic
            cluster_ids = []
            cluster_docs = []
            cluster_metas = []
            cluster_importances = []

            for j, nid in enumerate(neighbors["ids"][0]):
                dist = neighbors["distances"][0][j] if neighbors["distances"] else 1.0
                if dist >= 0.30:
                    continue
                if nid == self._memory._SEED_MARKER_ID:
                    continue
                # Check if this neighbor is not already consolidated
                nmeta = neighbors["metadatas"][0][j] if neighbors["metadatas"] else {}
                if nmeta.get("consolidated") or nmeta.get("marker"):
                    continue
                cluster_ids.append(nid)
                cluster_docs.append(neighbors["documents"][0][j])
                cluster_metas.append(nmeta)
                cluster_importances.append(float(nmeta.get("importance", 0.5)))

            if len(cluster_ids) < 3:
                visited.add(ids[i])
                continue

            # Found a cluster — consolidate it
            log.debug(
                "consolidation.cluster_found",
                size=len(cluster_ids),
                sample=cluster_docs[0][:60] if cluster_docs else "",
            )
            return await self._merge_cluster(
                cluster_ids, cluster_docs, cluster_metas, cluster_importances
            )

        log.debug(
            "consolidation.no_cluster",
            memories_checked=len(ids),
            visited=len(visited),
        )
        return False

    async def _merge_cluster(
        self,
        ids: list[str],
        docs: list[str],
        metas: list[dict],
        importances: list[float],
    ) -> bool:
        """Merge a cluster of similar memories into one consolidated memory."""
        memories_text = "\n".join(f"- {doc[:200]}" for doc in docs)

        prompt = _CONSOLIDATION_PROMPT.format(memories=memories_text)

        try:
            summary = await self._router.complete(
                prompt=prompt,
                tier=ModelTier.FAST,
                max_tokens=300,
                temperature=0.3,
            )
            summary = summary.strip()
        except Exception as e:
            log.warning("consolidation.llm_failed", error=str(e))
            return False

        if not summary:
            return False

        # Use the strongest emotional metadata from the cluster
        max_importance = max(importances)
        # Use metadata from the most important memory
        best_idx = importances.index(max_importance)
        best_meta = metas[best_idx]

        # Delete originals
        collection = self._memory._collection
        try:
            collection.delete(ids=ids)
        except Exception as e:
            log.warning("consolidation.delete_failed", error=str(e))
            return False

        # Store consolidated memory with explicit consolidated flag
        memory_id = str(uuid4())
        collection.add(
            ids=[memory_id],
            documents=[summary],
            metadatas=[{
                "emotion": best_meta.get("emotion", "neutral"),
                "valence": float(best_meta.get("valence", 0.0)),
                "arousal": float(best_meta.get("arousal", 0.3)),
                "importance": max_importance,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "tags": "consolidated",
                "consolidated": True,
                "source_count": len(ids),
            }],
        )

        self.consolidated_count += 1
        log.info(
            "consolidation.merged",
            source_count=len(ids),
            importance=max_importance,
            summary=summary[:80],
        )
        return True
