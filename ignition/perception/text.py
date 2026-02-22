"""Text sense — user text input as perception."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from ignition.perception.base import Sense
from ignition.perception.events import SenseModality, SensoryEvent


class TextSense(Sense):
    """Async queue-based text input sense."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()

    def inject(self, text: str, source: str = "user") -> None:
        """Inject text input into the perception queue."""
        self._queue.put_nowait((text, source))

    async def perceive(self) -> AsyncIterator[SensoryEvent]:
        """Yield text input as sensory events. Non-blocking — yields nothing if queue is empty."""
        while not self._queue.empty():
            try:
                text, source = self._queue.get_nowait()
                yield SensoryEvent(
                    source=source,
                    modality=SenseModality.TEXT,
                    content=text,
                )
            except asyncio.QueueEmpty:
                break
