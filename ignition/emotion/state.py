"""Emotional state using the Valence-Arousal-Dominance (VAD) model."""

from __future__ import annotations

from pydantic import BaseModel, Field


# VAD-to-emotion mapping: regions of VAD space mapped to emotion labels
_EMOTION_MAP: list[tuple[str, float, float, float]] = [
    # (label, valence, arousal, dominance)
    # Positive emotions — high valence
    ("joy",           0.8,  0.6, 0.7),
    ("excitement",    0.6,  0.8, 0.6),
    ("curiosity",     0.4,  0.6, 0.6),
    ("wonder",        0.5,  0.5, 0.4),
    ("warmth",        0.6,  0.3, 0.6),
    ("contentment",   0.5,  0.2, 0.7),
    ("serenity",      0.3,  0.1, 0.7),
    ("amusement",     0.6,  0.5, 0.7),
    ("pride",         0.5,  0.4, 0.8),
    # Neutral / mixed
    ("surprise",      0.2,  0.8, 0.4),
    ("neutral",       0.0,  0.3, 0.5),
    ("pensiveness",   0.05, 0.4, 0.5),
    ("boredom",      -0.1,  0.1, 0.5),
    ("longing",      -0.1,  0.4, 0.3),
    # Negative emotions — low valence
    ("unease",       -0.2,  0.5, 0.3),
    ("vulnerability", -0.2, 0.4, 0.2),
    ("sadness",      -0.5,  0.2, 0.3),
    ("frustration",  -0.4,  0.7, 0.4),
    ("anxiety",      -0.3,  0.7, 0.2),
    ("anger",        -0.5,  0.8, 0.7),
    ("fear",         -0.6,  0.8, 0.1),
    ("dread",        -0.5,  0.6, 0.1),
    ("contempt",     -0.4,  0.3, 0.8),
]


class EmotionalState(BaseModel):
    """Current emotional state represented in VAD space."""

    valence: float = Field(default=0.0, ge=-1.0, le=1.0)
    arousal: float = Field(default=0.3, ge=0.0, le=1.0)
    dominance: float = Field(default=0.7, ge=0.0, le=1.0)

    @property
    def primary_emotion(self) -> str:
        """Map current VAD coordinates to the closest emotion label."""
        best_label = "neutral"
        best_dist = float("inf")
        for label, v, a, d in _EMOTION_MAP:
            dist = (self.valence - v) ** 2 + (self.arousal - a) ** 2 + (self.dominance - d) ** 2
            if dist < best_dist:
                best_dist = dist
                best_label = label
        return best_label

    @property
    def intensity(self) -> float:
        """Overall emotional intensity (0-1)."""
        return (abs(self.valence) + self.arousal) / 2

    def blend(self, other: EmotionalState, weight: float = 0.5) -> EmotionalState:
        """Weighted blend with another emotional state."""
        w = max(0.0, min(1.0, weight))
        return EmotionalState(
            valence=self.valence * (1 - w) + other.valence * w,
            arousal=self.arousal * (1 - w) + other.arousal * w,
            dominance=self.dominance * (1 - w) + other.dominance * w,
        )

    def decay(self, baseline: EmotionalState | None = None, rate: float = 0.03) -> EmotionalState:
        """Decay toward baseline (default: slightly positive, calm, confident)."""
        base = baseline or EmotionalState(valence=0.2, arousal=0.3, dominance=0.7)
        return self.blend(base, weight=rate)

    def __str__(self) -> str:
        return f"{self.primary_emotion} (v={self.valence:+.2f} a={self.arousal:.2f} d={self.dominance:.2f})"
