"""Focus manager — tracks what consciousness is currently attending to."""

from __future__ import annotations

from ignition.perception.events import SensoryEvent


class FocusManager:
    """Manages the current focus of attention.

    Key behavior: user input is processed ONCE (single cycle), then focus clears.
    The system doesn't endlessly re-chew the same input.
    """

    def __init__(self) -> None:
        self._current_focus: SensoryEvent | None = None
        self._focus_duration: int = 0
        self._resolved: bool = False  # Has this focus been acted upon?

    @property
    def current(self) -> SensoryEvent | None:
        return self._current_focus

    @property
    def focus_duration(self) -> int:
        return self._focus_duration

    @property
    def is_resolved(self) -> bool:
        return self._resolved

    def update(self, events: list[SensoryEvent]) -> SensoryEvent | None:
        """Update focus based on filtered events.

        Returns the new focus event, or None if nothing worth focusing on.
        """
        if not events:
            # No new events — if current focus is resolved, go idle
            if self._resolved or self._current_focus is None:
                return None
            # Unresolved focus continues (e.g. still thinking about something)
            self._focus_duration += 1
            return self._current_focus

        # New events available — take the highest-salience one
        best = max(events, key=lambda e: e.salience or 0.0)

        # Check if this is genuinely new or the same focus
        if self._current_focus and best.content == self._current_focus.content:
            self._focus_duration += 1
        else:
            self._current_focus = best
            self._focus_duration = 1
            self._resolved = False

        return self._current_focus

    def resolve(self) -> None:
        """Mark current focus as resolved (acted upon). Next idle cycle will clear it."""
        self._resolved = True

    def clear(self) -> None:
        """Clear current focus entirely."""
        self._current_focus = None
        self._focus_duration = 0
        self._resolved = False
