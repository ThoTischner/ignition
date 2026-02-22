"""Working memory — capacity-limited active context."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class WorkingMemoryItem:
    """A single item in working memory."""

    key: str
    content: str
    relevance: float = 0.5
    access_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def refresh(self) -> None:
        """Refresh this item — increases access count and relevance."""
        self.access_count += 1
        self.relevance = min(1.0, self.relevance + 0.1)


class WorkingMemory:
    """Capacity-limited working memory (~7 items, like Miller's number)."""

    def __init__(self, capacity: int = 7) -> None:
        self.capacity = capacity
        self._items: dict[str, WorkingMemoryItem] = {}

    def add(self, key: str, content: str, relevance: float = 0.5, metadata: dict | None = None) -> None:
        """Add an item to working memory. Evicts lowest-relevance if at capacity."""
        if key in self._items:
            # Update existing item
            self._items[key].content = content
            self._items[key].refresh()
            return

        if len(self._items) >= self.capacity:
            self._evict()

        self._items[key] = WorkingMemoryItem(
            key=key,
            content=content,
            relevance=relevance,
            metadata=metadata or {},
        )

    def get(self, key: str) -> WorkingMemoryItem | None:
        """Retrieve and refresh an item."""
        item = self._items.get(key)
        if item:
            item.refresh()
        return item

    def remove(self, key: str) -> None:
        """Remove an item from working memory."""
        self._items.pop(key, None)

    def _evict(self) -> None:
        """Remove the lowest-relevance item."""
        if not self._items:
            return
        lowest = min(self._items.values(), key=lambda i: i.relevance)
        del self._items[lowest.key]

    @property
    def items(self) -> list[WorkingMemoryItem]:
        """All items sorted by relevance (highest first)."""
        return sorted(self._items.values(), key=lambda i: i.relevance, reverse=True)

    @property
    def size(self) -> int:
        return len(self._items)

    def context_string(self) -> str:
        """Format working memory contents for LLM context."""
        if not self._items:
            return "[Working memory is empty]"
        lines = []
        for item in self.items:
            lines.append(f"- [{item.key}] {item.content}")
        return "\n".join(lines)

    def clear(self) -> None:
        self._items.clear()
