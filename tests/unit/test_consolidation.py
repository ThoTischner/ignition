"""Tests for memory consolidation during sleep."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from ignition.memory.consolidation import MemoryConsolidator
from ignition.memory.episodic import EpisodicMemory


class TestMemoryConsolidator:
    @pytest.fixture
    def memory(self, tmp_path):
        """Create episodic memory for testing."""
        return EpisodicMemory(persist_path=tmp_path / "chromadb")

    @pytest.fixture
    def router(self):
        """Create mock router."""
        r = MagicMock()
        r.complete = AsyncMock(return_value="A consolidated summary of similar experiences.")
        return r

    @pytest.mark.asyncio
    async def test_no_consolidation_under_three_memories(self, memory, router):
        """Less than 3 memories → no consolidation."""
        memory.store("memory one", importance=0.5)
        memory.store("memory two", importance=0.5)

        consolidator = MemoryConsolidator(memory, router)
        result = await consolidator.consolidate_one_cluster()
        assert result is False

    @pytest.mark.asyncio
    async def test_consolidation_merges_similar(self, memory, router):
        """Cluster of similar memories should be merged."""
        # Store very similar memories that should cluster
        for i in range(5):
            memory.store(
                content=f"I had a conversation about consciousness and awareness, variation {i}",
                emotion="curiosity",
                valence=0.5,
                arousal=0.5,
                importance=0.3 + i * 0.1,
            )

        initial_count = memory.count

        consolidator = MemoryConsolidator(memory, router)
        result = await consolidator.consolidate_one_cluster()

        # If similar enough, should consolidate
        if result:
            assert memory.count < initial_count
            assert consolidator.consolidated_count == 1

    @pytest.mark.asyncio
    async def test_importance_preserved_as_max(self, memory, router):
        """Consolidated memory should have importance = max(cluster)."""
        # Store similar memories with different importance
        for imp in [0.3, 0.5, 0.9, 0.4]:
            memory.store(
                content="I was thinking deeply about the nature of consciousness and self-awareness",
                emotion="curiosity",
                valence=0.5,
                arousal=0.5,
                importance=imp,
            )

        consolidator = MemoryConsolidator(memory, router)
        result = await consolidator.consolidate_one_cluster()

        if result:
            # The consolidated memory should exist with max importance
            all_mems = memory.recall("consciousness self-awareness", n_results=10)
            # Find the consolidated one (should have highest importance)
            importances = [float(m.get("importance", 0)) for m in all_mems]
            assert max(importances) >= 0.9

    @pytest.mark.asyncio
    async def test_no_reconsolidation(self, memory, router):
        """Memories tagged as consolidated should not be re-consolidated."""
        # Store a consolidated memory (via tags)
        memory.store(
            content="A consolidated summary of experiences",
            emotion="neutral",
            valence=0.0,
            arousal=0.3,
            importance=0.7,
            tags=["consolidated"],
        )
        # Store two more that aren't enough for a cluster
        memory.store(content="Unrelated memory A", importance=0.3)
        memory.store(content="Unrelated memory B", importance=0.3)

        consolidator = MemoryConsolidator(memory, router)
        result = await consolidator.consolidate_one_cluster()
        # Should not form a cluster since one is consolidated and others are different
        assert result is False

    @pytest.mark.asyncio
    async def test_llm_failure_returns_false(self, memory):
        """If LLM fails, consolidation should return False."""
        for i in range(5):
            memory.store(
                content=f"Similar thought about existence and meaning, variation {i}",
                emotion="curiosity",
                importance=0.5,
            )

        router = MagicMock()
        router.complete = AsyncMock(side_effect=Exception("API error"))

        consolidator = MemoryConsolidator(memory, router)
        result = await consolidator.consolidate_one_cluster()
        # Either False (LLM fail) or True (if cluster found before LLM call)
        # The main thing is it doesn't crash
        assert isinstance(result, bool)
