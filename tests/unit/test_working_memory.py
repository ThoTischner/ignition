"""Tests for WorkingMemory — capacity, eviction, refresh."""

from ignition.memory.working import WorkingMemory


class TestWorkingMemory:
    def test_add_and_retrieve(self):
        wm = WorkingMemory(capacity=7)
        wm.add("key1", "content1")
        item = wm.get("key1")
        assert item is not None
        assert item.content == "content1"

    def test_capacity_limit(self):
        wm = WorkingMemory(capacity=3)
        wm.add("a", "content_a", relevance=0.5)
        wm.add("b", "content_b", relevance=0.3)
        wm.add("c", "content_c", relevance=0.7)
        assert wm.size == 3

        # Adding a 4th item should evict the lowest relevance ("b")
        wm.add("d", "content_d", relevance=0.6)
        assert wm.size == 3
        assert wm.get("b") is None
        assert wm.get("d") is not None

    def test_update_existing(self):
        wm = WorkingMemory(capacity=3)
        wm.add("key1", "old_content")
        wm.add("key1", "new_content")
        assert wm.size == 1
        assert wm.get("key1").content == "new_content"

    def test_refresh_increases_access_count(self):
        wm = WorkingMemory()
        wm.add("key1", "content")
        item = wm.get("key1")
        assert item.access_count == 1  # get() refreshes
        wm.get("key1")
        item = wm.get("key1")
        assert item.access_count == 3

    def test_refresh_increases_relevance(self):
        wm = WorkingMemory()
        wm.add("key1", "content", relevance=0.3)
        wm.get("key1")  # Refreshes → relevance += 0.1
        item = wm.get("key1")
        assert item.relevance > 0.3

    def test_eviction_removes_lowest_relevance(self):
        wm = WorkingMemory(capacity=2)
        wm.add("low", "low_content", relevance=0.1)
        wm.add("high", "high_content", relevance=0.9)
        wm.add("new", "new_content", relevance=0.5)
        assert wm.get("low") is None
        assert wm.get("high") is not None
        assert wm.get("new") is not None

    def test_remove(self):
        wm = WorkingMemory()
        wm.add("key1", "content")
        wm.remove("key1")
        assert wm.get("key1") is None
        assert wm.size == 0

    def test_items_sorted_by_relevance(self):
        wm = WorkingMemory()
        wm.add("low", "low", relevance=0.1)
        wm.add("high", "high", relevance=0.9)
        wm.add("mid", "mid", relevance=0.5)
        items = wm.items
        assert items[0].key == "high"
        assert items[-1].key == "low"

    def test_context_string(self):
        wm = WorkingMemory()
        wm.add("identity", "I am Ignis")
        wm.add("focus", "User said hello")
        ctx = wm.context_string()
        assert "identity" in ctx
        assert "Ignis" in ctx

    def test_context_string_empty(self):
        wm = WorkingMemory()
        assert "empty" in wm.context_string().lower()

    def test_clear(self):
        wm = WorkingMemory()
        wm.add("a", "1")
        wm.add("b", "2")
        wm.clear()
        assert wm.size == 0
