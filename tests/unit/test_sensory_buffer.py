"""Tests for SensoryBuffer — ring buffer behavior."""

from ignition.memory.sensory_buffer import SensoryBuffer
from ignition.perception.events import SenseModality, SensoryEvent


def _make_event(content: str = "test") -> SensoryEvent:
    return SensoryEvent(
        source="test",
        modality=SenseModality.TEXT,
        content=content,
    )


class TestSensoryBuffer:
    def test_add_and_size(self):
        buf = SensoryBuffer(max_size=10)
        buf.add(_make_event("a"))
        buf.add(_make_event("b"))
        assert buf.size == 2

    def test_ring_buffer_overflow(self):
        buf = SensoryBuffer(max_size=3)
        buf.add(_make_event("a"))
        buf.add(_make_event("b"))
        buf.add(_make_event("c"))
        buf.add(_make_event("d"))  # Should evict "a"
        assert buf.size == 3
        recent = buf.recent(10)
        contents = [e.content for e in recent]
        assert "a" not in contents
        assert "d" in contents

    def test_recent_returns_latest(self):
        buf = SensoryBuffer(max_size=10)
        for i in range(5):
            buf.add(_make_event(str(i)))
        recent = buf.recent(3)
        assert len(recent) == 3
        assert recent[-1].content == "4"
        assert recent[0].content == "2"

    def test_recent_more_than_available(self):
        buf = SensoryBuffer(max_size=10)
        buf.add(_make_event("only"))
        recent = buf.recent(5)
        assert len(recent) == 1

    def test_max_size(self):
        buf = SensoryBuffer(max_size=50)
        assert buf.max_size == 50

    def test_clear(self):
        buf = SensoryBuffer(max_size=10)
        buf.add(_make_event("a"))
        buf.add(_make_event("b"))
        buf.clear()
        assert buf.size == 0

    def test_large_overflow(self):
        buf = SensoryBuffer(max_size=5)
        for i in range(100):
            buf.add(_make_event(str(i)))
        assert buf.size == 5
        recent = buf.recent(5)
        # Should contain the last 5 events (95-99)
        contents = [e.content for e in recent]
        assert "99" in contents
        assert "95" in contents
