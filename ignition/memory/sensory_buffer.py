"""Sensory buffer — ring buffer for raw sensory events."""

from __future__ import annotations

from collections import deque

from ignition.perception.events import SensoryEvent


class SensoryBuffer:
    """Ring buffer holding recent sensory events (like human sensory memory)."""

    def __init__(self, max_size: int = 100) -> None:
        self._buffer: deque[SensoryEvent] = deque(maxlen=max_size)

    def add(self, event: SensoryEvent) -> None:
        """Add a sensory event to the buffer."""
        self._buffer.append(event)

    def recent(self, n: int = 10) -> list[SensoryEvent]:
        """Get the n most recent events."""
        items = list(self._buffer)
        return items[-n:]

    @property
    def size(self) -> int:
        return len(self._buffer)

    @property
    def max_size(self) -> int:
        return self._buffer.maxlen or 100

    def clear(self) -> None:
        self._buffer.clear()
