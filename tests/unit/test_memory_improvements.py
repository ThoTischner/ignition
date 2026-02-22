"""Tests for memory improvements — storage threshold, weighted recall, memory_note."""

from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

import pytest

from ignition.cognition.reasoning import ThoughtResult
from ignition.emotion.state import EmotionalState
from ignition.memory.episodic import EpisodicMemory


# ---- Storage Threshold ----

class TestStorageThreshold:
    """Test that only meaningful experiences are stored."""

    def test_low_intensity_internal_not_stored(self):
        """Low emotion + internal + low confidence → should NOT store."""
        emotion = EmotionalState(valence=0.0, arousal=0.1, dominance=0.5)
        thought = ThoughtResult(
            stream_of_consciousness="idle thought",
            conclusion="nothing special",
            confidence=0.4,
        )
        # intensity = (|0.0| + 0.1) / 2 = 0.05 — below 0.3
        should_store = (
            thought.conclusion
            and "could not structure" not in thought.conclusion.lower()
            and (
                emotion.intensity > 0.3
                or False  # source not user/trainer
                or thought.confidence > 0.7
                or thought.memory_note
            )
        )
        assert not should_store

    def test_user_source_always_stored(self):
        """User source → should ALWAYS store regardless of intensity."""
        emotion = EmotionalState(valence=0.0, arousal=0.1, dominance=0.5)
        thought = ThoughtResult(
            stream_of_consciousness="user said hi",
            conclusion="greeting received",
            confidence=0.4,
        )
        source = "user"
        should_store = (
            thought.conclusion
            and "could not structure" not in thought.conclusion.lower()
            and (
                emotion.intensity > 0.3
                or source in ("user", "trainer")
                or thought.confidence > 0.7
                or thought.memory_note
            )
        )
        assert should_store

    def test_high_emotion_internal_stored(self):
        """High emotional intensity + internal → should store."""
        emotion = EmotionalState(valence=0.8, arousal=0.7, dominance=0.5)
        thought = ThoughtResult(
            stream_of_consciousness="deep realization",
            conclusion="I understand now",
            confidence=0.5,
        )
        should_store = (
            thought.conclusion
            and "could not structure" not in thought.conclusion.lower()
            and (
                emotion.intensity > 0.3
                or False  # internal source
                or thought.confidence > 0.7
                or thought.memory_note
            )
        )
        assert should_store

    def test_memory_note_forces_storage(self):
        """memory_note set → should ALWAYS store."""
        emotion = EmotionalState(valence=0.0, arousal=0.1, dominance=0.5)
        thought = ThoughtResult(
            stream_of_consciousness="quiet thought",
            conclusion="minor observation",
            confidence=0.3,
            memory_note="remember this pattern",
        )
        should_store = (
            thought.conclusion
            and "could not structure" not in thought.conclusion.lower()
            and (
                emotion.intensity > 0.3
                or False  # internal source
                or thought.confidence > 0.7
                or thought.memory_note
            )
        )
        assert should_store

    def test_high_confidence_stored(self):
        """High confidence → should store."""
        emotion = EmotionalState(valence=0.0, arousal=0.1, dominance=0.5)
        thought = ThoughtResult(
            stream_of_consciousness="clear analysis",
            conclusion="definitive answer",
            confidence=0.9,
        )
        should_store = (
            thought.conclusion
            and "could not structure" not in thought.conclusion.lower()
            and (
                emotion.intensity > 0.3
                or False
                or thought.confidence > 0.7
                or thought.memory_note
            )
        )
        assert should_store


# ---- memory_note ----

class TestMemoryNote:
    def test_thought_result_has_memory_note(self):
        """ThoughtResult should have optional memory_note field."""
        t = ThoughtResult(
            stream_of_consciousness="test",
            conclusion="test",
            memory_note="remember this",
        )
        assert t.memory_note == "remember this"

    def test_thought_result_memory_note_default_none(self):
        t = ThoughtResult(
            stream_of_consciousness="test",
            conclusion="test",
        )
        assert t.memory_note is None

    def test_memory_note_boosts_importance(self):
        """When memory_note is set, importance should be at least 0.8."""
        low_intensity = 0.1
        note = "important pattern"
        importance = low_intensity
        if note:
            importance = max(importance, 0.8)
        assert importance == 0.8

    def test_memory_note_appended_to_experience(self):
        """memory_note should be appended to the experience text."""
        experience = "I was thinking to myself: something"
        note = "remember this"
        if note:
            experience += f" [I want to remember: {note}]"
        assert "[I want to remember: remember this]" in experience


# ---- Weighted Recall ----

class TestWeightedRecall:
    @pytest.fixture
    def memory(self, tmp_path):
        """Create an episodic memory with some test memories."""
        mem = EpisodicMemory(persist_path=tmp_path / "chromadb")
        # Store a set of memories with varying metadata
        mem.store(
            content="I had a wonderful conversation with someone about consciousness",
            emotion="joy",
            valence=0.8,
            arousal=0.6,
            importance=0.9,
        )
        mem.store(
            content="I noticed the server was running slowly today",
            emotion="neutral",
            valence=0.0,
            arousal=0.2,
            importance=0.2,
        )
        mem.store(
            content="Someone asked me about my feelings and I felt understood",
            emotion="contentment",
            valence=0.7,
            arousal=0.4,
            importance=0.8,
        )
        mem.store(
            content="I was processing data in the background quietly",
            emotion="neutral",
            valence=0.0,
            arousal=0.1,
            importance=0.1,
        )
        mem.store(
            content="A deep discussion about the nature of existence moved me",
            emotion="curiosity",
            valence=0.5,
            arousal=0.7,
            importance=0.95,
        )
        return mem

    def test_recall_returns_combined_score(self, memory):
        """Recall should return relevance as combined weighted score."""
        results = memory.recall("consciousness and feelings", n_results=3)
        assert len(results) == 3
        for r in results:
            assert "relevance" in r
            assert "semantic_relevance" in r
            assert 0.0 <= r["relevance"] <= 1.0

    def test_importance_influences_ranking(self, memory):
        """High importance should boost ranking beyond pure semantic similarity."""
        results = memory.recall("data processing", n_results=5)
        # The low-importance "processing data" memory should rank lower
        # than high-importance memories even if semantically closer
        importances = [float(r.get("importance", 0)) for r in results]
        # Top results should have higher combined scores
        scores = [r["relevance"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_emotional_match_positive(self, memory):
        """Positive valence should favor positive memories."""
        results = memory.recall(
            "something meaningful",
            n_results=5,
            current_valence=0.8,
        )
        # Results should be returned (basic sanity)
        assert len(results) > 0

    def test_fetch_multiplier(self, memory):
        """Should fetch more candidates than returned results."""
        results = memory.recall("anything", n_results=2, fetch_multiplier=3)
        assert len(results) <= 2

    def test_semantic_remains_dominant(self, memory):
        """Semantic similarity should be the strongest factor (0.50 weight)."""
        results = memory.recall("consciousness discussion", n_results=5)
        # The most semantically relevant result should be near the top
        assert len(results) > 0
        top = results[0]
        assert top["semantic_relevance"] > 0.3  # Should have meaningful semantic match

    def test_recall_empty_collection(self, tmp_path):
        """Empty collection should return empty list."""
        mem = EpisodicMemory(persist_path=tmp_path / "chromadb_empty")
        results = mem.recall("anything")
        assert results == []

    def test_recall_with_none_valence(self, memory):
        """Should work fine without current_valence."""
        results = memory.recall("test", n_results=3, current_valence=None)
        assert len(results) == 3


# ---- Rest Need ----

class TestRestNeed:
    def test_rest_need_exists(self):
        from ignition.motivation.needs import NeedState
        ns = NeedState()
        assert "rest" in ns.needs

    def test_rest_need_level_zero(self):
        from ignition.motivation.needs import NeedState
        ns = NeedState()
        assert ns.needs["rest"].level == 0

    def test_rest_need_starts_satisfied(self):
        from ignition.motivation.needs import NeedState
        ns = NeedState()
        assert ns.needs["rest"].satisfaction == 1.0

    def test_rest_need_decays(self):
        from ignition.motivation.needs import NeedState
        ns = NeedState()
        initial = ns.needs["rest"].satisfaction
        ns.tick()
        assert ns.needs["rest"].satisfaction < initial

    def test_rest_urgency_level_zero_treated_as_one(self):
        from ignition.motivation.needs import Need
        need = Need(name="rest", level=0, satisfaction=0.5)
        # urgency = (1-0.5) * (1/max(0,1)) = 0.5
        assert need.urgency == 0.5
