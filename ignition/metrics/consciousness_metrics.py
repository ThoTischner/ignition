"""Quantitative consciousness metrics — per-cycle recording and session summaries."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import structlog

log = structlog.get_logger()


@dataclass
class CycleRecord:
    """Per-cycle snapshot of consciousness state."""

    tick: int = 0
    timestamp: str = ""
    # VAD coordinates
    valence: float = 0.0
    arousal: float = 0.0
    dominance: float = 0.0
    emotional_shift_magnitude: float = 0.0
    primary_emotion: str = "neutral"
    # Decision & action
    confidence: float = 0.5
    action_type: str = "wait"
    # Memory & cognition
    memory_recall_count: int = 0
    follow_up_count: int = 0
    concentration: float = 0.5
    was_idle: bool = False
    thought_depth: int = 1  # 1=FAST/MEDIUM, 2=DEEP escalation
    focus_source: str = "none"
    # Self-modification
    self_mod_applied: bool = False
    self_mod_tier: int = 0  # 0=none, 1=param, 2=soul, 3=code


@dataclass
class SessionSummary:
    """Aggregated metrics for a full session."""

    total_cycles: int = 0
    duration_seconds: float = 0.0
    # Action distribution
    speak_count: int = 0
    think_count: int = 0
    wait_count: int = 0
    speak_ratio: float = 0.0
    # Idle behaviour
    idle_cycles: int = 0
    idle_thought_ratio: float = 0.0
    # Emotional range
    valence_min: float = 0.0
    valence_max: float = 0.0
    arousal_min: float = 0.0
    arousal_max: float = 0.0
    unique_emotions: int = 0
    # Means
    mean_confidence: float = 0.0
    mean_concentration: float = 0.0
    mean_emotional_shift: float = 0.0
    # Memory
    memory_growth: int = 0
    # Thought depth
    mean_thought_depth: float = 1.0
    max_thought_depth: int = 1
    # Consciousness-relevant aggregates
    mean_follow_up_rate: float = 0.0
    emotional_range: float = 0.0
    autonomy_ratio: float = 0.0
    # Self-modification
    self_mod_count: int = 0
    self_mod_tier_max: int = 0
    active_plugins: int = 0


class ConsciousnessMetrics:
    """Records per-cycle metrics and produces session summaries.

    Persists session summaries to a JSONL file (one JSON line per session).
    """

    def __init__(self, metrics_path: Path) -> None:
        self._metrics_path = metrics_path
        self._records: list[CycleRecord] = []
        self._initial_memory_count: int = 0
        self._active_plugins: int = 0
        self._session_start: datetime = datetime.now(timezone.utc)
        self._last_session: SessionSummary | None = self._load_last_session()

    def set_initial_memory_count(self, count: int) -> None:
        """Set the memory count at session start (for computing growth)."""
        self._initial_memory_count = count

    def record_cycle(self, record: CycleRecord) -> None:
        """Append a cycle record."""
        self._records.append(record)

    @property
    def cycle_count(self) -> int:
        return len(self._records)

    @property
    def memory_growth(self) -> int:
        """Compute memory growth since session start (needs final count)."""
        # This is a rough estimate — actual growth set during finalize
        return len(self._records)  # each cycle stores one memory

    def metrics_hint(self, final_memory_count: int) -> str:
        """Short string for display title bar, e.g. 'mem+7'."""
        growth = final_memory_count - self._initial_memory_count
        if growth > 0:
            return f"mem+{growth}"
        return ""

    def finalize_session(self, final_memory_count: int) -> SessionSummary:
        """Compute session summary from all recorded cycles and persist to JSONL."""
        records = self._records
        n = len(records)

        if n == 0:
            summary = SessionSummary()
            self._persist(summary)
            return summary

        duration = (datetime.now(timezone.utc) - self._session_start).total_seconds()

        speak = sum(1 for r in records if r.action_type == "speak")
        think = sum(1 for r in records if r.action_type == "think")
        wait = sum(1 for r in records if r.action_type == "wait")
        idle = sum(1 for r in records if r.was_idle)

        emotions = {r.primary_emotion for r in records}

        valences = [r.valence for r in records]
        arousals = [r.arousal for r in records]

        depths = [r.thought_depth for r in records]

        # Autonomy: (speak+think with internal focus) / (speak+think total)
        active = [r for r in records if r.action_type in ("speak", "think")]
        internal_active = [r for r in active if r.focus_source == "internal"]
        autonomy = round(len(internal_active) / len(active), 3) if active else 0.0

        # Self-modification
        sm_applied = [r for r in records if r.self_mod_applied]
        sm_tiers = [r.self_mod_tier for r in sm_applied if r.self_mod_tier > 0]

        v_min = round(min(valences), 3)
        v_max = round(max(valences), 3)

        summary = SessionSummary(
            total_cycles=n,
            duration_seconds=round(duration, 1),
            speak_count=speak,
            think_count=think,
            wait_count=wait,
            speak_ratio=round(speak / n, 3) if n else 0.0,
            idle_cycles=idle,
            idle_thought_ratio=round(idle / n, 3) if n else 0.0,
            valence_min=v_min,
            valence_max=v_max,
            arousal_min=round(min(arousals), 3),
            arousal_max=round(max(arousals), 3),
            unique_emotions=len(emotions),
            mean_confidence=round(sum(r.confidence for r in records) / n, 3),
            mean_concentration=round(sum(r.concentration for r in records) / n, 3),
            mean_emotional_shift=round(
                sum(r.emotional_shift_magnitude for r in records) / n, 3
            ),
            memory_growth=final_memory_count - self._initial_memory_count,
            mean_thought_depth=round(sum(depths) / n, 2),
            max_thought_depth=max(depths),
            mean_follow_up_rate=round(
                sum(r.follow_up_count for r in records) / n, 2
            ),
            emotional_range=round(v_max - v_min, 3),
            autonomy_ratio=autonomy,
            self_mod_count=len(sm_applied),
            self_mod_tier_max=max(sm_tiers) if sm_tiers else 0,
            active_plugins=self._active_plugins,
        )

        self._persist(summary)
        return summary

    def _load_last_session(self) -> SessionSummary | None:
        """Load the last session summary from metrics.jsonl."""
        if not self._metrics_path.exists():
            return None
        try:
            text = self._metrics_path.read_text(encoding="utf-8").strip()
            if not text:
                return None
            last_line = text.split("\n")[-1]
            data = json.loads(last_line)
            field_names = {f.name for f in dataclasses.fields(SessionSummary)}
            filtered = {k: v for k, v in data.items() if k in field_names}
            return SessionSummary(**filtered)
        except Exception:
            return None

    def live_stats(self, current_memory_count: int) -> str:
        """Running consciousness metrics for live subtitle display.

        Shows 5 consciousness-relevant metrics with ↑/↓ arrows comparing
        to the previous session.
        """
        records = self._records
        if not records:
            return ""

        n = len(records)

        # Running aggregations
        unique = len({r.primary_emotion for r in records})
        valences = [r.valence for r in records]
        emo_range = round(max(valences) - min(valences), 1)

        active = [r for r in records if r.action_type in ("speak", "think")]
        internal_active = [r for r in active if r.focus_source == "internal"]
        autonomy_pct = round(len(internal_active) / len(active) * 100) if active else 0

        depth = round(sum(r.thought_depth for r in records) / n, 1)
        follow_up = round(sum(r.follow_up_count for r in records) / n, 1)

        last = self._last_session

        def _arrow(current: float, previous: float | None) -> str:
            if previous is None:
                return ""
            if current > previous:
                return "\u2191"
            if current < previous:
                return "\u2193"
            return ""

        def _fmt(v: float) -> str:
            """Compact float: 0.8 → '.8', 1.0 → '1', 1.2 → '1.2'."""
            s = f"{v:.1f}"
            if s.startswith("0."):
                return s[1:]  # ".8"
            if s.endswith(".0"):
                return s[:-2]  # "1"
            return s

        # Self-modification stats
        sm_count = sum(1 for r in records if r.self_mod_applied)

        parts = [
            f"Differenzierung:{unique}"
            + _arrow(unique, last.unique_emotions if last else None),
            f"Lebendigkeit:{_fmt(emo_range)}"
            + _arrow(emo_range, last.emotional_range if last else None),
            f"Autonomie:{autonomy_pct}%"
            + _arrow(autonomy_pct, round(last.autonomy_ratio * 100) if last else None),
            f"Tiefgang:{_fmt(depth)}"
            + _arrow(depth, last.mean_thought_depth if last else None),
            f"Neugier:{_fmt(follow_up)}"
            + _arrow(follow_up, last.mean_follow_up_rate if last else None),
        ]

        # Show self-mod metrics only when active
        if sm_count > 0 or self._active_plugins > 0:
            sm_label = f"Wandel:{sm_count}"
            sm_label += _arrow(sm_count, last.self_mod_count if last else None)
            if self._active_plugins > 0:
                sm_label += f"({self._active_plugins}P)"
            parts.append(sm_label)

        line = " ".join(parts)
        if last:
            line += f" | letzt:{last.total_cycles}cy"
        return line

    def _persist(self, summary: SessionSummary) -> None:
        """Append session summary as one JSON line to the metrics file."""
        try:
            self._metrics_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "session_start": self._session_start.isoformat(),
                "session_end": datetime.now(timezone.utc).isoformat(),
                **{
                    k: v
                    for k, v in summary.__dict__.items()
                },
            }
            with self._metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.info("metrics.saved", path=str(self._metrics_path))
        except Exception as e:
            log.error("metrics.save_failed", error=str(e))
