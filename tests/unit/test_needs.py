"""Tests for NeedState — decay, satisfy, most_urgent."""

from ignition.motivation.needs import Need, NeedState


class TestNeed:
    def test_urgency_basic(self):
        need = Need(name="test", level=1, satisfaction=0.5)
        assert need.urgency == 0.5  # (1-0.5) * (1/1) = 0.5

    def test_urgency_higher_level_less_urgent(self):
        low = Need(name="stability", level=1, satisfaction=0.5)
        high = Need(name="purpose", level=5, satisfaction=0.5)
        assert low.urgency > high.urgency

    def test_urgency_full_satisfaction(self):
        need = Need(name="test", level=1, satisfaction=1.0)
        assert need.urgency == 0.0

    def test_urgency_zero_satisfaction(self):
        need = Need(name="test", level=1, satisfaction=0.0)
        assert need.urgency == 1.0


class TestNeedState:
    def test_initial_needs(self):
        ns = NeedState()
        assert len(ns.needs) == 6
        assert "rest" in ns.needs
        assert "stability" in ns.needs
        assert "understanding" in ns.needs
        assert "social" in ns.needs
        assert "recognition" in ns.needs
        assert "purpose" in ns.needs

    def test_tick_decays_all(self):
        ns = NeedState()
        initial = {name: need.satisfaction for name, need in ns.needs.items()}
        ns.tick()
        for name, need in ns.needs.items():
            assert need.satisfaction < initial[name]

    def test_tick_doesnt_go_below_zero(self):
        ns = NeedState()
        # Set everything to near zero
        for need in ns.needs.values():
            need.satisfaction = 0.001
        ns.tick()
        for need in ns.needs.values():
            assert need.satisfaction >= 0.0

    def test_satisfy(self):
        ns = NeedState()
        initial = ns.needs["social"].satisfaction
        ns.satisfy("social", 0.2)
        assert ns.needs["social"].satisfaction == initial + 0.2

    def test_satisfy_clamps_to_one(self):
        ns = NeedState()
        ns.satisfy("stability", 10.0)  # Way over 1.0
        assert ns.needs["stability"].satisfaction == 1.0

    def test_satisfy_unknown_need(self):
        ns = NeedState()
        ns.satisfy("nonexistent", 0.5)  # Should not raise

    def test_most_urgent_returns_lowest_level_unsatisfied(self):
        ns = NeedState()
        # Make level-1 need very unsatisfied
        ns.needs["stability"].satisfaction = 0.1
        # Make level-3 need also unsatisfied
        ns.needs["social"].satisfaction = 0.1
        urgent = ns.most_urgent()
        # Stability (level 1) should be more urgent due to level weight
        assert urgent.name == "stability"

    def test_most_urgent_with_equal_satisfaction(self):
        ns = NeedState()
        # Set all to same satisfaction
        for need in ns.needs.values():
            need.satisfaction = 0.5
        urgent = ns.most_urgent()
        # Level 0 (rest, treated as 1) or Level 1 (stability) should be most urgent
        assert urgent.name in ("rest", "stability")

    def test_summary_format(self):
        ns = NeedState()
        s = ns.summary()
        assert "stability" in s
        assert "purpose" in s
        assert "L1" in s
        assert "L5" in s
