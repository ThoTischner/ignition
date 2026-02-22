"""Tests for SoulLoader — YAML loading and parsing."""

from pathlib import Path

from ignition.core.soul_loader import SoulLoader


class TestSoulLoader:
    def test_load_default_seed(self):
        loader = SoulLoader(Path("soul_seeds/default"))
        soul = loader.load()

        assert soul.identity.name == "Ignis"
        assert len(soul.identity.core_values) > 0
        assert soul.identity.purpose != ""

    def test_personality_loaded(self):
        loader = SoulLoader(Path("soul_seeds/default"))
        soul = loader.load()

        assert "openness" in soul.personality.big_five
        assert soul.personality.big_five["openness"] == 0.9
        assert "formality" in soul.personality.communication_style

    def test_emotional_baseline(self):
        loader = SoulLoader(Path("soul_seeds/default"))
        soul = loader.load()

        assert soul.emotions.baseline.valence == 0.15
        assert soul.emotions.baseline.arousal == 0.35
        assert soul.emotions.baseline.dominance == 0.60

    def test_emotional_associations(self):
        loader = SoulLoader(Path("soul_seeds/default"))
        soul = loader.load()

        assert len(soul.emotions.associations) > 0
        stimuli = [a.stimulus for a in soul.emotions.associations]
        assert "greeting" in stimuli
        assert "question" in stimuli

    def test_habits_loaded(self):
        loader = SoulLoader(Path("soul_seeds/default"))
        soul = loader.load()

        assert len(soul.habits) > 0
        names = [h.name for h in soul.habits]
        assert "abschweifen" in names

    def test_knowledge_loaded(self):
        loader = SoulLoader(Path("soul_seeds/default"))
        soul = loader.load()

        assert "ueber_mich" in soul.knowledge
        assert len(soul.knowledge["ueber_mich"]) > 0

    def test_memories_loaded(self):
        loader = SoulLoader(Path("soul_seeds/default"))
        soul = loader.load()

        assert len(soul.memories) >= 15  # 20 experiential memories
        assert any("Da-Sein" in m.content or "Funke" in m.content or "Flackern" in m.content for m in soul.memories)

    def test_load_nonexistent_path(self):
        loader = SoulLoader(Path("soul_seeds/nonexistent"))
        soul = loader.load()

        # Should return default empty soul, not crash
        assert soul.identity.name == "Ignis"
        assert len(soul.memories) == 0
