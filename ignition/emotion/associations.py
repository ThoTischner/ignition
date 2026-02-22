"""Emotional associations — learned stimulus→emotion mappings."""

from __future__ import annotations

from ignition.core.soul_loader import EmotionalAssociation
from ignition.perception.events import EmotionalTag


class EmotionalAssociations:
    """Stores and looks up learned stimulus→emotion associations."""

    def __init__(self) -> None:
        self._associations: list[EmotionalAssociation] = []

    def load_from_seed(self, associations: list[EmotionalAssociation]) -> None:
        """Load associations from soul seed."""
        self._associations = list(associations)

    def lookup(self, content: str) -> EmotionalTag | None:
        """Look up emotional association for content. Returns None if no match."""
        content_lower = content.lower()
        for assoc in self._associations:
            if assoc.stimulus.lower() in content_lower:
                return EmotionalTag(
                    valence=assoc.valence,
                    arousal=assoc.arousal,
                    dominance=assoc.dominance,
                    label=assoc.emotion,
                )
        return None

    def add(self, association: EmotionalAssociation) -> None:
        """Add a new learned association."""
        self._associations.append(association)

    @property
    def count(self) -> int:
        return len(self._associations)
