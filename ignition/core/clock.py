"""Consciousness clock — tracks cycles, timing, and uptime."""

from __future__ import annotations

import time


class ConsciousnessClock:
    """Tracks consciousness loop timing and cycle count."""

    def __init__(self) -> None:
        self._start_time = time.monotonic()
        self._tick_count = 0
        self._last_tick_time = self._start_time
        self._last_tick_duration = 0.0

    def tick(self) -> int:
        """Advance one consciousness cycle. Returns the new tick count."""
        now = time.monotonic()
        self._last_tick_duration = now - self._last_tick_time
        self._last_tick_time = now
        self._tick_count += 1
        return self._tick_count

    @property
    def tick_count(self) -> int:
        return self._tick_count

    @property
    def uptime_seconds(self) -> float:
        return time.monotonic() - self._start_time

    @property
    def last_tick_duration(self) -> float:
        return self._last_tick_duration

    def uptime_str(self) -> str:
        """Human-readable uptime."""
        s = int(self.uptime_seconds)
        hours, remainder = divmod(s, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
