"""Unit tests for ConsciousnessMetrics — recording, aggregation, persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ignition.metrics import ConsciousnessMetrics, CycleRecord, SessionSummary


@pytest.fixture
def metrics(tmp_path: Path) -> ConsciousnessMetrics:
    m = ConsciousnessMetrics(tmp_path / "metrics.jsonl")
    m.set_initial_memory_count(10)
    return m


def _make_record(**kwargs) -> CycleRecord:
    defaults = dict(
        tick=1,
        timestamp="2026-01-01T00:00:00Z",
        valence=0.2,
        arousal=0.4,
        dominance=0.6,
        emotional_shift_magnitude=0.05,
        primary_emotion="curiosity",
        confidence=0.7,
        action_type="speak",
        memory_recall_count=3,
        follow_up_count=1,
        concentration=0.6,
        was_idle=False,
        thought_depth=1,
        focus_source="user",
    )
    defaults.update(kwargs)
    return CycleRecord(**defaults)


class TestCycleRecording:
    def test_record_and_count(self, metrics):
        assert metrics.cycle_count == 0
        metrics.record_cycle(_make_record(tick=1))
        metrics.record_cycle(_make_record(tick=2))
        assert metrics.cycle_count == 2

    def test_empty_metrics(self, metrics):
        summary = metrics.finalize_session(10)
        assert summary.total_cycles == 0
        assert summary.memory_growth == 0


class TestSessionSummary:
    def test_action_ratios(self, metrics):
        metrics.record_cycle(_make_record(action_type="speak"))
        metrics.record_cycle(_make_record(action_type="speak"))
        metrics.record_cycle(_make_record(action_type="think"))
        metrics.record_cycle(_make_record(action_type="wait"))

        summary = metrics.finalize_session(14)

        assert summary.total_cycles == 4
        assert summary.speak_count == 2
        assert summary.think_count == 1
        assert summary.wait_count == 1
        assert summary.speak_ratio == 0.5

    def test_emotional_range(self, metrics):
        metrics.record_cycle(_make_record(valence=-0.5, arousal=0.2))
        metrics.record_cycle(_make_record(valence=0.8, arousal=0.9))
        metrics.record_cycle(_make_record(valence=0.1, arousal=0.5))

        summary = metrics.finalize_session(13)

        assert summary.valence_min == -0.5
        assert summary.valence_max == 0.8
        assert summary.arousal_min == 0.2
        assert summary.arousal_max == 0.9

    def test_unique_emotions(self, metrics):
        metrics.record_cycle(_make_record(primary_emotion="joy"))
        metrics.record_cycle(_make_record(primary_emotion="curiosity"))
        metrics.record_cycle(_make_record(primary_emotion="joy"))
        metrics.record_cycle(_make_record(primary_emotion="sadness"))

        summary = metrics.finalize_session(14)
        assert summary.unique_emotions == 3

    def test_means(self, metrics):
        metrics.record_cycle(_make_record(confidence=0.4, concentration=0.6, emotional_shift_magnitude=0.1))
        metrics.record_cycle(_make_record(confidence=0.8, concentration=0.8, emotional_shift_magnitude=0.3))

        summary = metrics.finalize_session(12)

        assert summary.mean_confidence == 0.6
        assert summary.mean_concentration == 0.7
        assert summary.mean_emotional_shift == 0.2

    def test_memory_growth(self, metrics):
        metrics.record_cycle(_make_record())

        summary = metrics.finalize_session(17)
        assert summary.memory_growth == 7  # 17 - 10

    def test_idle_ratio(self, metrics):
        metrics.record_cycle(_make_record(was_idle=True))
        metrics.record_cycle(_make_record(was_idle=True))
        metrics.record_cycle(_make_record(was_idle=False))

        summary = metrics.finalize_session(13)

        assert summary.idle_cycles == 2
        assert abs(summary.idle_thought_ratio - 0.667) < 0.01

    def test_thought_depth(self, metrics):
        metrics.record_cycle(_make_record(thought_depth=1))
        metrics.record_cycle(_make_record(thought_depth=2))
        metrics.record_cycle(_make_record(thought_depth=1))

        summary = metrics.finalize_session(13)

        assert abs(summary.mean_thought_depth - 1.33) < 0.01
        assert summary.max_thought_depth == 2


class TestJSONLPersistence:
    def test_creates_file(self, tmp_path):
        path = tmp_path / "sub" / "metrics.jsonl"
        m = ConsciousnessMetrics(path)
        m.set_initial_memory_count(0)
        m.record_cycle(_make_record())
        m.finalize_session(1)

        assert path.exists()

    def test_valid_json_per_line(self, tmp_path):
        path = tmp_path / "metrics.jsonl"
        m = ConsciousnessMetrics(path)
        m.set_initial_memory_count(5)
        m.record_cycle(_make_record())
        m.finalize_session(8)

        lines = path.read_text().strip().split("\n")
        assert len(lines) == 1

        data = json.loads(lines[0])
        assert data["total_cycles"] == 1
        assert data["memory_growth"] == 3
        assert "session_start" in data
        assert "session_end" in data

    def test_appends_across_sessions(self, tmp_path):
        path = tmp_path / "metrics.jsonl"

        # Session 1
        m1 = ConsciousnessMetrics(path)
        m1.set_initial_memory_count(0)
        m1.record_cycle(_make_record())
        m1.finalize_session(5)

        # Session 2
        m2 = ConsciousnessMetrics(path)
        m2.set_initial_memory_count(5)
        m2.record_cycle(_make_record())
        m2.record_cycle(_make_record())
        m2.finalize_session(10)

        lines = path.read_text().strip().split("\n")
        assert len(lines) == 2

        s1 = json.loads(lines[0])
        s2 = json.loads(lines[1])
        assert s1["total_cycles"] == 1
        assert s1["memory_growth"] == 5
        assert s2["total_cycles"] == 2
        assert s2["memory_growth"] == 5


class TestNewSessionFields:
    """Tests for mean_follow_up_rate, emotional_range, autonomy_ratio."""

    def test_follow_up_rate(self, metrics):
        metrics.record_cycle(_make_record(follow_up_count=2))
        metrics.record_cycle(_make_record(follow_up_count=4))
        metrics.record_cycle(_make_record(follow_up_count=0))

        summary = metrics.finalize_session(13)
        assert summary.mean_follow_up_rate == 2.0

    def test_emotional_range_field(self, metrics):
        metrics.record_cycle(_make_record(valence=-0.3))
        metrics.record_cycle(_make_record(valence=0.5))

        summary = metrics.finalize_session(12)
        assert summary.emotional_range == 0.8

    def test_autonomy_ratio(self, metrics):
        # 2 internal active + 1 external active + 1 wait (not counted)
        metrics.record_cycle(
            _make_record(action_type="speak", focus_source="internal")
        )
        metrics.record_cycle(
            _make_record(action_type="think", focus_source="internal")
        )
        metrics.record_cycle(
            _make_record(action_type="speak", focus_source="user")
        )
        metrics.record_cycle(
            _make_record(action_type="wait", focus_source="user")
        )

        summary = metrics.finalize_session(14)
        assert abs(summary.autonomy_ratio - 0.667) < 0.01

    def test_autonomy_no_active_cycles(self, metrics):
        metrics.record_cycle(_make_record(action_type="wait"))

        summary = metrics.finalize_session(11)
        assert summary.autonomy_ratio == 0.0

    def test_empty_session_new_fields(self, metrics):
        summary = metrics.finalize_session(10)
        assert summary.mean_follow_up_rate == 0.0
        assert summary.emotional_range == 0.0
        assert summary.autonomy_ratio == 0.0


class TestLoadLastSession:
    def test_missing_file(self, tmp_path):
        m = ConsciousnessMetrics(tmp_path / "nonexistent.jsonl")
        assert m._last_session is None

    def test_empty_file(self, tmp_path):
        path = tmp_path / "metrics.jsonl"
        path.write_text("")
        m = ConsciousnessMetrics(path)
        assert m._last_session is None

    def test_valid_jsonl(self, tmp_path):
        path = tmp_path / "metrics.jsonl"
        data = {
            "session_start": "2026-01-01T00:00:00",
            "session_end": "2026-01-01T01:00:00",
            "total_cycles": 42,
            "unique_emotions": 5,
            "emotional_range": 0.8,
            "autonomy_ratio": 0.34,
            "mean_thought_depth": 1.2,
            "mean_follow_up_rate": 2.1,
        }
        path.write_text(json.dumps(data) + "\n")
        m = ConsciousnessMetrics(path)

        assert m._last_session is not None
        assert m._last_session.total_cycles == 42
        assert m._last_session.unique_emotions == 5
        assert m._last_session.emotional_range == 0.8

    def test_loads_last_line(self, tmp_path):
        path = tmp_path / "metrics.jsonl"
        line1 = json.dumps({"total_cycles": 10})
        line2 = json.dumps({"total_cycles": 25})
        path.write_text(line1 + "\n" + line2 + "\n")
        m = ConsciousnessMetrics(path)

        assert m._last_session is not None
        assert m._last_session.total_cycles == 25

    def test_corrupt_json_returns_none(self, tmp_path):
        path = tmp_path / "metrics.jsonl"
        path.write_text("not valid json\n")
        m = ConsciousnessMetrics(path)
        assert m._last_session is None


class TestLiveStats:
    def test_empty_records(self, metrics):
        assert metrics.live_stats(10) == ""

    def test_with_records_no_last_session(self, metrics):
        metrics.record_cycle(
            _make_record(
                primary_emotion="joy",
                valence=0.5,
                action_type="speak",
                focus_source="internal",
                thought_depth=1,
                follow_up_count=3,
            )
        )
        metrics.record_cycle(
            _make_record(
                primary_emotion="curiosity",
                valence=-0.2,
                action_type="think",
                focus_source="user",
                thought_depth=2,
                follow_up_count=1,
            )
        )

        line = metrics.live_stats(12)

        # No arrows (no last session)
        assert "\u2191" not in line
        assert "\u2193" not in line
        # Contains all 5 labels
        assert "Differenzierung:" in line
        assert "Lebendigkeit:" in line
        assert "Autonomie:" in line
        assert "Tiefgang:" in line
        assert "Neugier:" in line
        # No "letzt:" reference
        assert "letzt:" not in line

    def test_with_last_session_arrows(self, tmp_path):
        path = tmp_path / "metrics.jsonl"
        # Previous session with known values
        prev = {
            "total_cycles": 42,
            "unique_emotions": 2,
            "emotional_range": 0.3,
            "autonomy_ratio": 0.5,
            "mean_thought_depth": 1.5,
            "mean_follow_up_rate": 1.0,
        }
        path.write_text(json.dumps(prev) + "\n")

        m = ConsciousnessMetrics(path)
        m.set_initial_memory_count(10)

        # Current session: unique=3 (>2 → ↑), range=0.7 (>0.3 → ↑),
        # autonomy=50% (=50% → no arrow), depth=1.0 (<1.5 → ↓), follow_up=2.0 (>1.0 → ↑)
        m.record_cycle(
            _make_record(
                primary_emotion="joy",
                valence=-0.2,
                action_type="speak",
                focus_source="internal",
                thought_depth=1,
                follow_up_count=2,
            )
        )
        m.record_cycle(
            _make_record(
                primary_emotion="curiosity",
                valence=0.5,
                action_type="think",
                focus_source="user",
                thought_depth=1,
                follow_up_count=2,
            )
        )
        m.record_cycle(
            _make_record(
                primary_emotion="sadness",
                valence=0.1,
                action_type="wait",
                focus_source="user",
                thought_depth=1,
                follow_up_count=2,
            )
        )

        line = m.live_stats(13)

        # Should have arrows and last session reference
        assert "letzt:42cy" in line
        assert "\u2191" in line  # at least some ↑ arrows
        # unique_emotions=3 > 2 → ↑
        assert "Differenzierung:3\u2191" in line
        # depth=1.0 < 1.5 → ↓
        assert "Tiefgang:1\u2193" in line
