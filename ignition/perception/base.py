"""Base sense interface — abstract perception."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from ignition.perception.events import SensoryEvent


class Sense(ABC):
    """Abstract base for all senses (perception channels)."""

    @abstractmethod
    async def perceive(self) -> AsyncIterator[SensoryEvent]:
        """Yield sensory events as they occur. Non-blocking."""
        yield  # type: ignore[misc]
