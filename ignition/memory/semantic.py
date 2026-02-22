"""Semantic memory — factual knowledge store (dict-based for Phase 1)."""

from __future__ import annotations

import structlog

log = structlog.get_logger()


class SemanticMemory:
    """Simple dict-based semantic memory. Topics map to lists of facts."""

    def __init__(self) -> None:
        self._topics: dict[str, list[str]] = {}

    def load_from_seed(self, knowledge: dict[str, list[str]]) -> None:
        """Load knowledge from soul seed."""
        for topic, facts in knowledge.items():
            self._topics[topic] = list(facts)
        log.info("semantic.loaded", topics=list(self._topics.keys()))

    def add(self, topic: str, fact: str) -> None:
        """Add a fact to a topic."""
        if topic not in self._topics:
            self._topics[topic] = []
        if fact not in self._topics[topic]:
            self._topics[topic].append(fact)

    def query(self, search: str, max_results: int = 10) -> list[str]:
        """Simple keyword search across all topics and facts."""
        search_lower = search.lower()
        results = []

        for topic, facts in self._topics.items():
            # Check if topic name matches
            topic_match = search_lower in topic.lower()
            for fact in facts:
                if topic_match or search_lower in fact.lower():
                    results.append(fact)
                    if len(results) >= max_results:
                        return results

        return results

    def get_topic(self, topic: str) -> list[str]:
        """Get all facts for a specific topic."""
        return self._topics.get(topic, [])

    @property
    def topics(self) -> list[str]:
        return list(self._topics.keys())

    @property
    def total_facts(self) -> int:
        return sum(len(facts) for facts in self._topics.values())
