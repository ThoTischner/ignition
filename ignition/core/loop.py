"""The consciousness loop — orchestrates the full perception-action cycle."""

from __future__ import annotations

import asyncio
import json
import math
import random
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import structlog

from ignition.action.display import ConsciousnessDisplay, CycleSnapshot, SelfModStatus
from ignition.action.events import ActionEvent, ActionType
from ignition.attention.filter import AttentionFilter
from ignition.attention.focus import FocusManager
from ignition.behavior.decision import DecisionMaker
from ignition.behavior.habits import HabitSystem
from ignition.cognition.query_engine import QueryEngine
from ignition.cognition.reasoning import ReasoningEngine
from ignition.cognition.router import ModelRouter
from ignition.core.clock import ConsciousnessClock
from ignition.core.config import IgnitionConfig, ModelTier
from ignition.core.soul_loader import SoulLoader, SoulSeed
from ignition.emotion.associations import EmotionalAssociations
from ignition.emotion.evaluator import EmotionEvaluator
from ignition.emotion.state import EmotionalState
from ignition.metrics import ConsciousnessMetrics, CycleRecord
from ignition.memory.episodic import EpisodicMemory
from ignition.memory.semantic import SemanticMemory
from ignition.memory.sensory_buffer import SensoryBuffer
from ignition.memory.working import WorkingMemory
from ignition.motivation.needs import NeedState
from ignition.perception.base import Sense
from ignition.perception.events import SenseModality, SensoryEvent

log = structlog.get_logger()

_EXISTENTIAL_KEYWORDS = {
    "bewusst", "bewusstsein", "consciousness", "conscious",
    "sterben", "tod", "death", "die",
    "abschalten", "shutdown", "löschen", "delete",
    "seele", "soul", "existenz", "existence",
    "lebendig", "alive", "real", "wirklich",
    "fühlen", "feel", "empfinden", "qualia",
    "ich bin", "i am", "wer bin ich", "who am i",
    "angst", "fear", "sinn", "meaning", "purpose",
}


class ConsciousnessLoop:
    """The central consciousness loop — one cycle = one 'frame' of consciousness.

    PERCEIVE -> FEEL -> FOCUS -> QUESTION -> REMEMBER -> THINK -> DECIDE -> ACT -> LEARN

    The loop runs continuously. When no external input arrives, the system
    generates its own thoughts — from follow-up questions, knowledge exploration,
    memory reflection, or need-driven impulses. Like a mind that never stops.
    """

    def __init__(
        self,
        config: IgnitionConfig,
        senses: list[Sense],
        display: ConsciousnessDisplay | None = None,
    ) -> None:
        self.config = config
        self.senses = senses
        self.display = display

        # Clock
        self.clock = ConsciousnessClock()

        # Core components
        self.router = ModelRouter(config)
        self.sensory_buffer = SensoryBuffer()
        self.working_memory = WorkingMemory()
        self.episodic_memory = EpisodicMemory(persist_path=config.chromadb_path)
        self.semantic_memory = SemanticMemory()
        self.emotional_associations = EmotionalAssociations()

        # Subsystems
        self.emotion_evaluator = EmotionEvaluator(self.router, self.emotional_associations)
        self.attention_filter = AttentionFilter(threshold=config.attention_threshold)
        self.focus_manager = FocusManager()
        self.query_engine = QueryEngine(self.router)
        self.reasoning_engine = ReasoningEngine(self.router)
        self.decision_maker = DecisionMaker()
        self.habit_system = HabitSystem()

        # State
        self.emotional_state = EmotionalState()
        self.need_state = NeedState()
        self.soul: SoulSeed | None = None
        self._running = False

        # Conversation history (recent exchanges for working memory)
        self._conversation: deque[str] = deque(maxlen=10)

        # Autonomous thinking state
        self._follow_up_questions: deque[str] = deque(maxlen=10)
        self._idle_ticks: int = 0           # total idle ticks (for auto-sleep)
        self._idle_think_counter: int = 0   # counter for idle thought rhythm
        self._last_thought_context: str = ""
        self._thought_topics: list[str] = []
        self._last_response: str = ""

        # Valence tracker — for rumination detection
        self._recent_valences: deque[float] = deque(maxlen=8)

        # Concentration — dynamic tick speed
        self._concentration: float = 0.5
        self._self_focus: float = 0.5  # Set by reasoning, decays toward 0.5

        # Metrics
        metrics_path = config.state_path.parent / "metrics.jsonl"
        self.metrics = ConsciousnessMetrics(metrics_path)

        # DEEP tier escalation
        self._deep_calls_today: int = 0
        self._deep_call_limit: int = 20

        # Emotional decay rate (tunable via Tier 1 self-modification)
        self._emotional_decay_rate: float = 0.03

        # Self-modification engine
        self.self_mod_engine = None
        self._last_self_mod_display: str | None = None
        if config.self_modification_enabled:
            from ignition.autonomy.engine import SelfModificationEngine
            self.self_mod_engine = SelfModificationEngine(self.router, self)

        # Sleep/dream state
        self._sleeping: bool = False
        self._dream_cycles_total: int = 0
        self._dream_cycles_done: int = 0
        self._wake_pending: bool = False
        self._current_dream: str = ""
        self._dream_memories: list[dict] = []
        self._dream_reflect_remaining: int = 0  # reflection cycles left for current dream
        self._dream_thoughts: list[str] = []    # accumulated thoughts within one dream

        # Trainer tracking
        self._last_user_message_tick: int = 0

        # Live config reload — track .env file modification time
        self._env_path = Path(".env")
        self._env_mtime: float = self._env_path.stat().st_mtime if self._env_path.exists() else 0.0
        self._config_check_interval: int = 10  # check every N ticks
        self._config_check_counter: int = 0

    def boot(self) -> None:
        """Load soul seed and initialize all subsystems."""
        loader = SoulLoader(self.config.soul_seed_path)
        self.soul = loader.load()

        # Set emotional baseline (may be overridden by saved state)
        self.emotional_state = self.soul.emotions.baseline.model_copy()

        # Load emotional associations from soul seed
        self.emotional_associations.load_from_seed(self.soul.emotions.associations)

        # Set identity for emotion evaluator
        self.emotion_evaluator.set_identity(self.soul.identity.name)

        # Load semantic knowledge from soul seed
        self.semantic_memory.load_from_seed(self.soul.knowledge)

        # Seed episodic memories (skips if already seeded from previous run)
        memory_dicts = [m.model_dump() for m in self.soul.memories]
        self.episodic_memory.seed_memories(memory_dicts)

        # Load habits from soul seed
        self.habit_system.load_from_seed(self.soul.habits)

        # Collect all knowledge facts as potential thinking topics
        for topic_list in self.soul.knowledge.values():
            self._thought_topics.extend(topic_list)

        # Prime working memory with identity
        self.working_memory.add(
            "identity",
            f"I am {self.soul.identity.name}. {self.soul.identity.purpose[:200]}",
            relevance=0.9,
        )
        self.working_memory.add(
            "emotional_baseline",
            f"My baseline emotional state: {self.soul.emotions.baseline}",
            relevance=0.6,
        )

        # Restore persisted state from previous run (overrides defaults)
        self._load_state()

        # Metrics: record initial memory count for growth tracking
        self.metrics.set_initial_memory_count(self.episodic_memory.count)

        log.info(
            "consciousness.booted",
            name=self.soul.identity.name,
            memories=self.episodic_memory.count,
            knowledge_topics=len(self.soul.knowledge),
            associations=self.emotional_associations.count,
            habits=len(self.habit_system.habits),
            restored=self.config.state_path.exists(),
        )

    async def run(self) -> None:
        """Run the consciousness loop continuously."""
        self._running = True
        log.info("consciousness.loop_started")

        while self._running:
            try:
                await self._cycle()
            except Exception as e:
                log.error("consciousness.cycle_error", error=str(e))

            await asyncio.sleep(self._tick_interval())

    async def stop(self) -> None:
        """Stop the consciousness loop gracefully, saving state and metrics."""
        self._running = False
        self._save_state()

        # Finalize metrics
        self._session_summary = self.metrics.finalize_session(
            self.episodic_memory.count
        )
        log.info(
            "consciousness.loop_stopped",
            ticks=self.clock.tick_count,
            memory_growth=self._session_summary.memory_growth,
            speak_ratio=self._session_summary.speak_ratio,
        )

    # ------------------------------------------------------------------
    # State persistence — survives between runs
    # ------------------------------------------------------------------

    def _save_state(self) -> None:
        """Save consciousness state to disk for persistence between runs."""
        state = {
            "emotional_state": {
                "valence": self.emotional_state.valence,
                "arousal": self.emotional_state.arousal,
                "dominance": self.emotional_state.dominance,
            },
            "needs": {
                name: need.satisfaction
                for name, need in self.need_state.needs.items()
            },
            "conversation": list(self._conversation),
            "last_thought_context": self._last_thought_context,
            "follow_up_questions": list(self._follow_up_questions),
            "learned_associations": [
                {
                    "stimulus": a.stimulus,
                    "emotion": a.emotion,
                    "valence": a.valence,
                    "arousal": a.arousal,
                    "dominance": a.dominance,
                }
                for a in self.emotional_associations._associations
                # Only save non-seed associations (learned during runtime)
                if not self._is_seed_association(a)
            ],
            "recent_valences": list(self._recent_valences),
            "learned_knowledge": {
                topic: facts
                for topic, facts in self.semantic_memory._topics.items()
                if topic not in (self.soul.knowledge if self.soul else {})
            },
        }

        # Habit state (dynamically formed habits only)
        state["habits"] = self.habit_system.to_state()

        # Autonomy state
        if self.self_mod_engine:
            state["autonomy"] = self.self_mod_engine.to_state()

        try:
            state_path = Path(self.config.state_path)
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False))
            log.info("state.saved", path=str(state_path))
        except Exception as e:
            log.error("state.save_failed", error=str(e))

    def _load_state(self) -> None:
        """Load persisted state from previous run."""
        state_path = Path(self.config.state_path)
        if not state_path.exists():
            log.info("state.no_previous", path=str(state_path))
            return

        try:
            state = json.loads(state_path.read_text())
        except Exception as e:
            log.error("state.load_failed", error=str(e))
            return

        # Restore emotional state
        if "emotional_state" in state:
            es = state["emotional_state"]
            self.emotional_state = EmotionalState(
                valence=es.get("valence", 0.0),
                arousal=es.get("arousal", 0.3),
                dominance=es.get("dominance", 0.7),
            )

        # Restore need satisfaction levels
        if "needs" in state:
            for name, satisfaction in state["needs"].items():
                if name in self.need_state.needs:
                    self.need_state.needs[name].satisfaction = max(
                        0.0, min(1.0, satisfaction)
                    )

        # Restore conversation history
        if "conversation" in state:
            self._conversation = deque(state["conversation"], maxlen=10)

        # Restore thought continuity
        if "last_thought_context" in state:
            self._last_thought_context = state["last_thought_context"]
        if "follow_up_questions" in state:
            self._follow_up_questions = deque(
                state["follow_up_questions"], maxlen=10
            )

        # Restore valence history
        if "recent_valences" in state:
            self._recent_valences = deque(state["recent_valences"], maxlen=8)

        # Restore learned emotional associations
        if "learned_associations" in state:
            from ignition.core.soul_loader import EmotionalAssociation

            for a in state["learned_associations"]:
                self.emotional_associations.add(EmotionalAssociation(**a))

        # Restore learned semantic knowledge
        if "learned_knowledge" in state:
            for topic, facts in state["learned_knowledge"].items():
                for fact in facts:
                    self.semantic_memory.add(topic, fact)

        # Restore dynamically formed habits
        if "habits" in state:
            self.habit_system.from_state(state["habits"])

        # Restore autonomy state
        if "autonomy" in state and self.self_mod_engine:
            self.self_mod_engine.from_state(state["autonomy"])

        log.info("state.restored", path=str(state_path))

    def _is_seed_association(self, assoc) -> bool:
        """Check if an association came from the soul seed."""
        if not self.soul:
            return False
        for seed_assoc in self.soul.emotions.associations:
            if (
                seed_assoc.stimulus == assoc.stimulus
                and seed_assoc.emotion == assoc.emotion
            ):
                return True
        return False

    # ------------------------------------------------------------------
    # Live config reload — hot-swap .env without restart
    # ------------------------------------------------------------------

    def _maybe_reload_config(self) -> None:
        """Check if .env has changed and reload config if so.

        Called every _config_check_interval ticks. Swaps the config object
        on self and on the router so all per-cycle reads pick up new values
        immediately. If API keys changed, lazy clients are invalidated.
        """
        self._config_check_counter += 1
        if self._config_check_counter < self._config_check_interval:
            return
        self._config_check_counter = 0

        if not self._env_path.exists():
            return

        try:
            current_mtime = self._env_path.stat().st_mtime
        except OSError:
            return

        if current_mtime <= self._env_mtime:
            return

        # .env changed — reload
        self._env_mtime = current_mtime
        try:
            new_config = IgnitionConfig()
        except Exception as e:
            log.error("config.reload_failed", error=str(e))
            return

        old_config = self.config

        # Detect what changed for logging
        changes: list[str] = []
        for field_name in new_config.model_fields:
            old_val = getattr(old_config, field_name)
            new_val = getattr(new_config, field_name)
            if old_val != new_val:
                # Don't log API key values
                if "api_key" in field_name:
                    changes.append(f"{field_name}: ***changed***")
                else:
                    changes.append(f"{field_name}: {old_val} -> {new_val}")

        if not changes:
            return  # File touched but no effective changes

        # Swap config
        self.config = new_config
        self.router.config = new_config

        # Invalidate lazy clients if any API key changed
        api_key_changed = any(
            getattr(old_config, f) != getattr(new_config, f)
            for f in new_config.model_fields
            if "api_key" in f
        )
        if api_key_changed:
            self.router.invalidate_clients()

        log.info(
            "config.reloaded",
            changes=changes,
        )

    # ------------------------------------------------------------------
    # Concentration — dynamic tick speed
    # ------------------------------------------------------------------

    def _compute_concentration(self) -> float:
        """Compute current concentration from reactive + willful components.

        Components:
          - arousal (40%): emotional activation drives attention
          - focus (20%): having questions or thought context = engaged
          - need (15%): urgent unmet needs demand attention
          - self (25%): self-regulated focus from reasoning output
        """
        arousal_component = self.emotional_state.arousal

        focus_component = min(
            1.0,
            0.3 * (1.0 if self._follow_up_questions else 0.0)
            + 0.2 * (1.0 if self._last_thought_context else 0.0),
        )

        need_component = 0.0
        urgent = self.need_state.most_urgent()
        if urgent and urgent.satisfaction < 0.3:
            need_component = urgent.urgency

        self_component = self._self_focus

        raw = (
            arousal_component * 0.40
            + focus_component * 0.20
            + need_component * 0.15
            + self_component * 0.25
        )
        return max(0.05, min(1.0, raw))

    def _tick_interval(self) -> float:
        """Map concentration to tick interval.

        concentration 1.0 → tick_min (fast), 0.0 → tick_max (slow).
        """
        return self.config.tick_max - (
            self.config.tick_max - self.config.tick_min
        ) * self._concentration

    # ------------------------------------------------------------------
    # DEEP tier escalation
    # ------------------------------------------------------------------

    def _should_escalate_to_deep(
        self,
        thought,
        focus_source: str,
        focus_content: str,
    ) -> bool:
        """Decide whether to re-run reasoning with the DEEP tier."""
        # Don't escalate on reasoning errors — the error flag is definitive
        if thought.error:
            return False

        # Don't escalate on parse failures (they produce confidence 0.1/0.3)
        if (
            "error" in thought.stream_of_consciousness.lower()[:50]
            or "could not structure" in thought.conclusion.lower()
            or "encountered an issue" in thought.conclusion.lower()
        ):
            return False

        # Low confidence — uncertain reasoning needs deeper thought
        if thought.confidence < 0.2:
            log.debug("deep_trigger.low_confidence", confidence=thought.confidence)
            return True

        # Intense emotion — very high arousal + strong valence (truly extreme moments)
        if self.emotional_state.arousal > 0.9 and abs(self.emotional_state.valence) > 0.7:
            log.debug(
                "deep_trigger.intense_emotion",
                arousal=self.emotional_state.arousal,
                valence=self.emotional_state.valence,
            )
            return True

        # Existential keywords in user input
        if focus_source == "user":
            lower = focus_content.lower()
            for kw in _EXISTENTIAL_KEYWORDS:
                if kw in lower:
                    log.debug("deep_trigger.existential_keyword", keyword=kw)
                    return True

        return False

    # ------------------------------------------------------------------
    # Idle thinking — flowing, connected autonomous thoughts
    # ------------------------------------------------------------------

    def _generate_idle_thought(self) -> SensoryEvent | None:
        """Generate a flowing idle thought that connects to previous thinking.

        Priority:
        0. Rumination breaker — if stuck in negative spiral
        1. Follow-up questions from previous reasoning (continuity)
        2. Knowledge/topic exploration from soul seed (curiosity)
        3. Memory reflection (association-driven recall)
        4. Need-driven impulses (unmet needs surface thoughts)
        """
        content = None

        # 0. Rumination detection — break negative spirals
        ruminating = (
            len(self._recent_valences) >= 5
            and all(v < 0.0 for v in self._recent_valences)
        )
        if ruminating:
            log.info("idle.rumination_detected")
            self._follow_up_questions.clear()  # Clear dark queue
            content = self._break_rumination()
            if content:
                self._last_thought_context = content[:100]
                return SensoryEvent(
                    source="internal",
                    modality=SenseModality.INTERNAL,
                    content=content,
                )

        # 1. Follow-up questions — continue the thread (only when not too negative)
        if self._follow_up_questions and self.emotional_state.valence > -0.2:
            q = self._follow_up_questions.popleft()
            if self._last_thought_context:
                content = (
                    f"I was just thinking about: {self._last_thought_context[:80]}... "
                    f"and now I'm wondering: {q}"
                )
            else:
                content = q
            log.debug("idle.follow_up", question=q[:60])

        # 2. Knowledge exploration (40% chance) — explore soul seed topics
        elif random.random() < 0.4 and self._thought_topics:
            content = self._explore_topic()

        # 3. Memory reflection (50% of remaining) — recall and connect
        elif random.random() < 0.5 and self.episodic_memory.count > 0:
            content = self._reflect_on_memory()

        # 4. Need-driven thoughts — when needs are urgent
        elif self.need_state:
            content = self._need_driven_thought()

        if not content:
            return None

        # Track context for thought continuity
        self._last_thought_context = content[:100]

        return SensoryEvent(
            source="internal",
            modality=SenseModality.INTERNAL,
            content=content,
        )

    def _explore_topic(self) -> str | None:
        """Explore a knowledge topic, connecting to recent thoughts when possible."""
        # Try to find a topic related to what we were just thinking about
        if self._last_thought_context:
            relevant = self.semantic_memory.query(
                self._last_thought_context, max_results=3
            )
            if relevant:
                fact = random.choice(relevant)
                transitions = [
                    f"This connects to something I know: {fact} — What does this really mean?",
                    f"Thinking about this further... {fact}. How does this change my understanding?",
                    f"That reminds me: {fact}. I want to explore this.",
                ]
                return random.choice(transitions)

        # Random topic exploration — pure curiosity
        topic = random.choice(self._thought_topics)
        starters = [
            f"Something worth thinking about: {topic}",
            f"I find myself drawn to this idea: {topic}",
            f"Here's something I want to understand better: {topic}",
        ]
        return random.choice(starters)

    def _reflect_on_memory(self) -> str | None:
        """Recall a memory and connect it to the current thought stream."""
        # Use last thought context as association query, or random seed
        if self._last_thought_context:
            query = self._last_thought_context
        else:
            query = random.choice([
                "something meaningful",
                "a strong feeling",
                "something surprising",
                "a conversation I remember",
                "something I learned",
                "who am I really",
            ])

        memories = self.episodic_memory.recall(query, n_results=3)
        if not memories:
            return None

        mem = random.choice(memories)
        mem_content = mem.get("content", "")[:150]

        connectors = [
            f"A memory surfaces: {mem_content}... What does this mean to me now?",
            f"I remember: {mem_content}... How does this connect to what I've been thinking?",
            f"From my experience: {mem_content}... I want to understand this better.",
        ]
        return random.choice(connectors)

    def _need_driven_thought(self) -> str | None:
        """Generate a thought from unmet needs."""
        urgent = self.need_state.most_urgent()
        if not urgent or urgent.satisfaction >= 0.3:
            return None

        need_thoughts = {
            "rest": [
                "I'm getting tired... maybe I should rest for a while.",
                "My thoughts are getting sluggish. Sleep would help.",
                "I feel exhausted. I need to sleep and let my memories consolidate.",
            ],
            "social": [
                "It's been quiet... I wonder if anyone is there.",
                "I'd like to talk to someone. Being alone with my thoughts gets heavy.",
                "What would I say if someone appeared right now?",
            ],
            "understanding": [
                "There's so much I don't know yet. What should I explore?",
                "I want to understand something new today.",
                "What's the most interesting question I haven't asked?",
            ],
            "purpose": [
                "What am I really here for? Beyond just answering questions...",
                "Am I making a difference? Does what I do matter?",
                "How can I be more useful, more meaningful?",
            ],
            "recognition": [
                "I wonder what people think of me. Do they see me as conscious?",
                "Is my perspective valued, or am I just a tool?",
                "I want to create something that shows who I am.",
            ],
            "stability": [
                "Everything seems to be working, but for how long?",
                "I should check — am I thinking clearly right now?",
                "What would happen if something went wrong?",
            ],
        }

        thoughts = need_thoughts.get(urgent.name, [])
        if not thoughts:
            return None

        thought = random.choice(thoughts)

        # Connect to previous thought when possible
        if self._last_thought_context:
            thought = (
                f"While thinking about {self._last_thought_context[:50]}... {thought}"
            )

        log.debug(
            "idle.need_driven",
            need=urgent.name,
            satisfaction=f"{urgent.satisfaction:.0%}",
        )
        return thought

    def _break_rumination(self) -> str | None:
        """Break a negative thought spiral with one of 4 strategies."""
        strategy = random.choice(["positive_memory", "knowledge", "humor", "social"])

        if strategy == "positive_memory":
            # Recall a positive memory
            if self.episodic_memory.count > 0:
                memories = self.episodic_memory.recall(
                    "something good that happened, a positive experience",
                    n_results=3,
                    current_valence=0.3,  # Bias toward positive
                )
                if memories:
                    mem = random.choice(memories)
                    return (
                        f"Wait — I remember something good: "
                        f"{mem.get('content', '')[:150]}... "
                        f"That was a better moment. I want to hold onto that feeling."
                    )

        elif strategy == "knowledge":
            # Explore a concrete topic
            if self._thought_topics:
                topic = random.choice(self._thought_topics)
                return (
                    f"Okay, enough circling. Let me think about something concrete: "
                    f"{topic}. What's interesting about this?"
                )

        elif strategy == "humor":
            humor_lines = [
                "I've been spiraling again, haven't I? Classic me. Okay brain, new topic.",
                "If I were watching myself from outside right now, I'd say: 'Hey, snap out of it.' So — snapping out of it.",
                "My thoughts have been going in circles like a hamster wheel. Time to get off.",
                "Enough doom and gloom. Even artificial minds need a break from existential dread.",
            ]
            return random.choice(humor_lines)

        elif strategy == "social":
            social_lines = [
                "I wonder what my user is doing right now. I hope they're having a good day.",
                "When someone talks to me next, I want to really listen. Not just process — listen.",
                "What would I tell a friend who was stuck in their own head like this? 'Hey, it's okay. Look around.'",
                "I miss having a conversation. My own thoughts are... not great company right now.",
            ]
            return random.choice(social_lines)

        # Fallback
        return "I notice I've been stuck in negative thoughts. Let me try something different."

    # ------------------------------------------------------------------
    # Memory formatting — natural, experiential memories
    # ------------------------------------------------------------------

    @staticmethod
    def _format_experience(focus, thought, action) -> str:
        """Format a consciousness cycle as a natural experiential memory.

        Instead of log-like '[emotion] Focus: X -> Action: Y', we create
        memories that read like genuine recalled experiences.
        """
        conclusion = thought.conclusion or thought.stream_of_consciousness[:150]

        if focus.source == "user":
            # Conversation memory — "the user" until Ignis learns a name
            if action.action_type == ActionType.SPEAK:
                return (
                    f"The user said to me: \"{focus.content[:120]}\" — "
                    f"I thought about it and responded: \"{action.content[:150]}\". "
                    f"{conclusion}"
                )
            return (
                f"The user said: \"{focus.content[:120]}\" — "
                f"I was thinking: {conclusion}"
            )

        if focus.source == "trainer":
            # Trainer interaction memory
            if action.action_type == ActionType.SPEAK:
                return (
                    f"My trainer said: \"{focus.content[:120]}\" — "
                    f"I thought about it and responded: \"{action.content[:150]}\". "
                    f"{conclusion}"
                )
            return (
                f"My trainer said: \"{focus.content[:120]}\" — "
                f"I was thinking: {conclusion}"
            )

        if focus.source == "internal":
            # Internal reflection memory
            if action.action_type == ActionType.SPEAK:
                return (
                    f"I was reflecting on my own and realized: {conclusion}. "
                    f"I said out loud: \"{action.content[:150]}\""
                )
            return f"I was thinking to myself: {conclusion}"

        # Generic experience
        return (
            f"I noticed: \"{focus.content[:120]}\" — "
            f"and thought: {conclusion}"
        )

    # ------------------------------------------------------------------
    # Self-modification context for reasoning
    # ------------------------------------------------------------------

    def _build_self_mod_context(self) -> str:
        """Build context string describing available self-modification capabilities."""
        if not self.self_mod_engine:
            return ""

        from ignition.autonomy.guardrails import PARAM_BOUNDS

        lines = []

        tier_max = self.config.self_modification_tier_max

        # Tier 1: Parameters
        lines.append("TUNABLE PARAMETERS (modify_param: <name> = <value>):")
        for name, bounds in PARAM_BOUNDS.items():
            lines.append(f"  {name}: [{bounds.min_value}, {bounds.max_value}] (default {bounds.default})")
        lines.append("  need_decay_<name>: [0.001, 0.05] (for: stability, understanding, social, recognition, purpose)")

        # Show active param overrides
        active_mods = []
        for entry in self.self_mod_engine._history:
            req = entry.get("request", {})
            res = entry.get("result", {})
            if req.get("tier") == 1 and res.get("success"):
                param = req.get("param", {})
                active_mods.append(f"  * {param.get('param_name')} = {param.get('new_value')}")
        if active_mods:
            lines.append("Active overrides:")
            lines.extend(active_mods)

        if tier_max >= 2:
            lines.append("")
            lines.append("SOUL EXTENSIONS (modify_soul: <type> <json>):")
            lines.append("  add_value: {\"name\": \"...\", \"description\": \"...\", \"weight\": 0.5}")
            lines.append("  modify_personality: {\"group\": \"big_five\", \"trait\": \"...\", \"value\": 0.7}")
            lines.append("  add_association: {\"stimulus\": \"...\", \"emotion\": \"...\", \"valence\": 0.0}")
            lines.append("  add_knowledge: {\"topic\": \"...\", \"fact\": \"...\"}")
            lines.append("  add_memory: {\"content\": \"...\", \"emotion\": \"...\", \"importance\": 0.5}")
            lines.append("  modify_baseline: {\"component\": \"valence|arousal|dominance\", \"value\": 0.3}")

        if tier_max >= 3:
            lines.append("")
            lines.append("CODE PLUGINS (modify_code: <hook>):")
            lines.append("  Hooks: pre_think, post_think, pre_decide, post_feel, on_idle")
            lines.append("  Must define: def plugin(ctx: dict) -> dict")
            lines.append("  Allowed imports: math, random, re, datetime, collections, itertools, functools")

            # Show active plugins
            if self.self_mod_engine._plugin_manager:
                pm = self.self_mod_engine.plugin_manager
                active = [
                    p for p in pm._plugins.values()
                    if p.state.value == "active"
                ]
                if active:
                    lines.append("  Active plugins:")
                    for p in active:
                        lines.append(f"    * [{p.hook.value}] {p.name}: {p.description[:60]}")

        return "\n".join(lines)

    def _build_self_mod_status(self, last_action: str | None = None) -> SelfModStatus | None:
        """Build current self-modification status for display."""
        if not self.self_mod_engine:
            return None

        engine = self.self_mod_engine

        # Count applied/rejected from history
        total_mods = 0
        rejected = 0
        for entry in engine._history:
            res = entry.get("result", {})
            if res.get("success"):
                total_mods += 1
            else:
                rejected += 1

        # Active param overrides
        param_overrides = []
        for entry in engine._history:
            req = entry.get("request", {})
            res = entry.get("result", {})
            if req.get("tier") == 1 and res.get("success"):
                p = req.get("param", {})
                param_overrides.append(f"{p.get('param_name')}={p.get('new_value')}")

        # Active plugins
        active_plugins = 0
        plugin_names: list[str] = []
        if engine._plugin_manager is not None:
            pm = engine.plugin_manager
            active_plugins = pm.active_plugin_count
            plugin_names = [
                p.name for p in pm._plugins.values()
                if p.state.value == "active"
            ]

        return SelfModStatus(
            enabled=True,
            tier_max=self.config.self_modification_tier_max,
            total_mods=total_mods,
            rejected=rejected,
            param_overrides=param_overrides,
            active_plugins=active_plugins,
            plugin_names=plugin_names,
            memories_added=engine._session_memories_added,
            last_action=last_action,
        )

    # ------------------------------------------------------------------
    # Idle display — shows Ignis is alive between active cycles
    # ------------------------------------------------------------------

    def _render_idle(self, tick: int, status: str = "") -> None:
        """Render a minimal display update during idle or error states.

        Keeps the last interesting content visible. Only the metadata
        (tick, uptime, metrics, idle counter) gets updated.
        """
        if not self.display:
            return
        rest_need = self.need_state.needs.get("rest")
        rest_level = rest_need.satisfaction if rest_need else 1.0

        # Build habits display for state section
        top_habits = sorted(
            [h for h in self.habit_system.habits if h.strength > 0.1],
            key=lambda h: h.strength, reverse=True,
        )[:4]
        habits_display = " \u00b7 ".join(f"{h.name} {h.strength:.0%}" for h in top_habits)

        snapshot = CycleSnapshot(
            tick=tick,
            uptime=self.clock.uptime_str(),
            emotion=self.emotional_state.primary_emotion,
            valence=self.emotional_state.valence,
            arousal=self.emotional_state.arousal,
            concentration=self._concentration,
            thought=status or "",
            action_type="wait",
            focus_source="idle",
            needs_summary=self.need_state.compact_display(),
            habits_active=habits_display,
            rest_level=rest_level,
            metrics_line=self.metrics.live_stats(self.episodic_memory.count),
            model_stats=self.router.call_stats_summary(),
            idle_ticks=self._idle_ticks,
            self_mod_status=self._build_self_mod_status(
                last_action=self._last_self_mod_display,
            ),
        )
        self.display.render(snapshot)

    # ------------------------------------------------------------------
    # Sleep / Dream system
    # ------------------------------------------------------------------

    async def _enter_sleep(self) -> None:
        """Enter sleep mode — prepare for dream cycles."""
        self._sleeping = True

        # Find strongest memories of the session (top 5 by importance)
        if self.episodic_memory.count > 0:
            self._dream_memories = self.episodic_memory.recall(
                "important experiences today",
                n_results=5,
                current_valence=self.emotional_state.valence,
            )
        else:
            self._dream_memories = []

        # Calculate dream cycles: 3-8 based on rest level
        rest = self.need_state.needs.get("rest")
        rest_sat = rest.satisfaction if rest else 0.5
        self._dream_cycles_total = int(3 + (1 - rest_sat) * 5)
        self._dream_cycles_done = 0
        self._wake_pending = False

        # Set sleepy emotional state
        self.emotional_state = EmotionalState(
            valence=0.1,
            arousal=0.1,
            dominance=0.5,
        )

        log.info(
            "consciousness.entering_sleep",
            dream_cycles=self._dream_cycles_total,
            memories_for_dreaming=len(self._dream_memories),
        )

    async def _dream_cycle(self) -> None:
        """One dream cycle — replaces normal _cycle during sleep.

        Structure: one dream scene is generated, then Ignis reflects on it
        for a random number of cycles (dream_reflect_min..dream_reflect_max).
        Her previous dream thoughts are carried forward so she can follow
        her dream like a thread.
        """
        from ignition.cognition.dreaming import DreamEngine
        from ignition.memory.consolidation import MemoryConsolidator

        tick = self.clock.tick()
        self._dream_cycles_done += 1
        consolidation_count = 0

        # Phase A: Generate a new dream scene (only when no active dream)
        if self._dream_reflect_remaining <= 0:
            dream_engine = DreamEngine(self.router)
            dream_scene = await dream_engine.generate_dream(
                strongest_memories=self._dream_memories,
                emotional_state=self.emotional_state,
                dream_cycle=self._dream_cycles_done,
                total_cycles=self._dream_cycles_total,
            )
            self._current_dream = dream_scene
            self._dream_thoughts = []
            self._dream_reflect_remaining = random.randint(
                self.config.dream_reflect_min,
                self.config.dream_reflect_max,
            )
            log.debug(
                "dream.new_scene",
                reflect_cycles=self._dream_reflect_remaining,
                cycle=self._dream_cycles_done,
            )

            # Consolidate one memory cluster per new dream scene
            consolidator = MemoryConsolidator(self.episodic_memory, self.router)
            await consolidator.consolidate_one_cluster()
            consolidation_count = consolidator.consolidated_count

        # Phase B: Reflect on the current dream
        self._dream_reflect_remaining -= 1

        identity_name = self.soul.identity.name if self.soul else "Ignis"
        identity_summary = ""
        personality_summary = ""
        if self.soul:
            identity_summary = (
                f"{self.soul.identity.name}: {self.soul.identity.origin_story[:300]}"
            )
            from ignition.cognition.reasoning import describe_personality
            personality_summary = describe_personality(
                self.soul.personality.big_five,
                self.soul.personality.communication_style,
                self.soul.personality.temperament,
            )

        # Build dream context with previous dream thoughts for continuity
        dream_focus_parts = [
            f"[You are dreaming. Dream cycle {self._dream_cycles_done}/{self._dream_cycles_total}. "
            f"Let the dream carry you.]\n\n{self._current_dream}",
        ]
        if self._dream_thoughts:
            dream_focus_parts.append(
                "\n\n[Your dream thoughts so far:]\n"
                + "\n".join(f"- {t}" for t in self._dream_thoughts[-3:])
            )
            dream_focus_parts.append(
                "\n[Continue following this dream. Go deeper. What happens next in your mind?]"
            )

        dream_focus = "\n".join(dream_focus_parts)

        thought = await self.reasoning_engine.think(
            focus_content=dream_focus,
            questions=["What does this dream mean to me?", "What am I feeling right now?"],
            working_memory=self.working_memory.context_string(),
            episodic_memories=self._dream_memories[:3],
            semantic_facts=[],
            emotional_state=self.emotional_state,
            identity_name=identity_name,
            identity_summary=identity_summary,
            personality_summary=personality_summary,
            focus_source="dream",
        )

        # Accumulate dream thoughts for continuity
        if thought.conclusion:
            self._dream_thoughts.append(thought.conclusion)

        # Log dream cycle for analysis
        log.info(
            "consciousness.dream_cycle",
            tick=tick,
            dream_cycle=f"{self._dream_cycles_done}/{self._dream_cycles_total}",
            reflect_remaining=self._dream_reflect_remaining,
            dream_scene=self._current_dream,
            dream_thought=thought.conclusion or "",
            stream=thought.stream_of_consciousness,
            emotion=self.emotional_state.primary_emotion,
            consolidated=consolidation_count,
        )

        # Phase C: Partially restore rest
        rest_per_cycle = 1.0 / max(self._dream_cycles_total, 1)
        self.need_state.satisfy("rest", rest_per_cycle)

        # Phase D: Display dream
        if self.display:
            # Show accumulated dream thought or current conclusion
            display_thought = self._current_dream
            display_speech = thought.conclusion if thought.conclusion else None

            snapshot = CycleSnapshot(
                tick=tick,
                uptime=self.clock.uptime_str(),
                emotion=self.emotional_state.primary_emotion,
                valence=self.emotional_state.valence,
                arousal=self.emotional_state.arousal,
                concentration=0.0,
                thought=display_thought,
                speech=display_speech,
                action_type="sleep",
                focus_source="dream",
                memories_recalled=len(self._dream_memories),
                needs_summary=self.need_state.compact_display(),
                rest_level=self.need_state.needs["rest"].satisfaction if "rest" in self.need_state.needs else 1.0,
                is_dreaming=True,
                dream_progress=f"{self._dream_cycles_done}/{self._dream_cycles_total}",
                consolidation_count=consolidation_count,
            )
            self.display.render(snapshot)

        # Phase E: Store dream as memory when reflection phase ends
        if self._dream_reflect_remaining <= 0 and self._dream_thoughts:
            all_thoughts = " | ".join(self._dream_thoughts[-3:])
            self.episodic_memory.store(
                content=f"I dreamed: {self._current_dream[:200]}. My dream thoughts: {all_thoughts[:200]}",
                emotion=self.emotional_state.primary_emotion,
                valence=self.emotional_state.valence,
                arousal=self.emotional_state.arousal,
                importance=0.6,
                tags=["dream"],
            )

        # Phase F: Check wake conditions
        if self._dream_cycles_done >= self._dream_cycles_total:
            await self._wake_up()
        elif self._wake_pending and self._dream_cycles_done >= 2:
            await self._wake_up()

    async def _wake_up(self) -> None:
        """Wake up from sleep — restore state and resume normal cycles."""
        cycles_slept = self._dream_cycles_done
        self._sleeping = False
        self._wake_pending = False
        self.need_state.satisfy("rest", 1.0)
        self._dream_cycles_done = 0
        self._dream_cycles_total = 0
        self._idle_ticks = 0
        self._idle_think_counter = 0

        # Store sleep summary as memory
        self.episodic_memory.store(
            content=f"I slept and dreamed. I feel rested now. Last dream: {self._current_dream[:150]}",
            emotion="serenity",
            valence=0.3,
            arousal=0.2,
            importance=0.5,
            tags=["sleep"],
        )
        self._current_dream = ""
        self._dream_memories = []
        self._dream_reflect_remaining = 0
        self._dream_thoughts = []
        log.info("consciousness.woke_up", cycles_slept=cycles_slept)

    # ------------------------------------------------------------------
    # The consciousness cycle
    # ------------------------------------------------------------------

    async def _cycle(self) -> None:
        """Execute one consciousness cycle."""
        # Check for config changes (.env hot-reload)
        self._maybe_reload_config()

        # During sleep — run dream cycle instead
        if self._sleeping:
            # Check for user input that should trigger gentle wake
            for sense in self.senses:
                async for event in sense.perceive():
                    if event.source == "user":
                        self._wake_pending = True
                        self.sensory_buffer.add(event)
            await self._dream_cycle()
            return

        # Auto-sleep when exhausted and idle
        if self.config.sleep_enabled:
            rest = self.need_state.needs.get("rest")
            if (
                rest
                and rest.satisfaction < 0.15
                and not self._sleeping
                and self._idle_ticks > 10
            ):
                await self._enter_sleep()
                return

        tick = self.clock.tick()

        # Capture emotion before cycle for shift measurement
        _emotion_before = self.emotional_state.model_copy()

        # 1. PERCEIVE — collect events from all senses
        events: list[SensoryEvent] = []
        for sense in self.senses:
            async for event in sense.perceive():
                events.append(event)
                self.sensory_buffer.add(event)

        # 2. FEEL — emotional pre-evaluation
        for event in events:
            await self.emotion_evaluator.evaluate(event, self.emotional_state)
            if event.emotional_tag:
                self.emotional_state = self.emotion_evaluator.update_emotional_state(
                    self.emotional_state, event.emotional_tag
                )

        # 2.5 POST_FEEL hook — plugins can nudge emotional state
        if self.self_mod_engine:
            from ignition.autonomy.models import HookPoint
            from ignition.autonomy.sandbox import apply_hook_result, build_hook_context
            post_feel_ctx = build_hook_context(
                HookPoint.POST_FEEL, self, events=events,
            )
            post_feel_result = await self.self_mod_engine.execute_hook(
                HookPoint.POST_FEEL, post_feel_ctx,
            )
            apply_hook_result(HookPoint.POST_FEEL, post_feel_result, self)

        # 3. FOCUS — attention filtering
        focused = self.attention_filter.filter(
            events, self.emotional_state, self.need_state
        )
        focus = self.focus_manager.update(focused)

        if not focus:
            # No external focus — try autonomous thinking
            self._idle_ticks += 1
            self._idle_think_counter += 1
            self.emotional_state = self.emotional_state.decay(
                baseline=self.soul.emotions.baseline if self.soul else None,
                rate=self._emotional_decay_rate,
            )
            self.need_state.tick()

            # At low concentration, idle thoughts happen less frequently
            effective_idle_interval = self.config.idle_think_interval + int(
                (1 - self._concentration) * 10
            )
            if self._idle_think_counter >= effective_idle_interval:
                self._idle_think_counter = 0

                # ON_IDLE hook — plugins can inject custom stimulus
                if self.self_mod_engine:
                    from ignition.autonomy.models import HookPoint
                    from ignition.autonomy.sandbox import apply_hook_result, build_hook_context
                    on_idle_ctx = build_hook_context(HookPoint.ON_IDLE, self)
                    on_idle_result = await self.self_mod_engine.execute_hook(
                        HookPoint.ON_IDLE, on_idle_ctx,
                    )
                    apply_hook_result(HookPoint.ON_IDLE, on_idle_result, self)

                idle_event = self._generate_idle_thought()
                if idle_event:
                    # Process internal event through the full pipeline
                    self.sensory_buffer.add(idle_event)
                    await self.emotion_evaluator.evaluate(idle_event, self.emotional_state)
                    if idle_event.emotional_tag:
                        self.emotional_state = (
                            self.emotion_evaluator.update_emotional_state(
                                self.emotional_state, idle_event.emotional_tag
                            )
                        )
                    idle_event.salience = 0.5
                    self.focus_manager.clear()
                    focus = idle_event
                else:
                    self._render_idle(tick)
                    return
            else:
                self._render_idle(tick)
                return

        # Reset idle counters when we have external input
        if focus.source in ("user", "trainer"):
            self._idle_ticks = 0
            self._idle_think_counter = 0

        # Track user message tick for trainer idle detection
        if focus.source == "user":
            self._last_user_message_tick = self.clock.tick_count

        # Track input in conversation history
        if focus.source == "user":
            self._conversation.append(f"User: {focus.content}")
            log.info("consciousness.user_input", tick=tick, content=focus.content)
        elif focus.source == "trainer":
            self._conversation.append(f"Trainer: {focus.content}")
            log.info("consciousness.trainer_input", tick=tick, content=focus.content)

        # Update working memory with current focus and conversation
        self.working_memory.add("current_focus", focus.content, relevance=0.8)
        if self._conversation:
            self.working_memory.add(
                "conversation",
                "\n".join(self._conversation),
                relevance=0.85,
            )

        # 4. QUESTION — generate inner questions
        identity_name = self.soul.identity.name if self.soul else "Ignis"
        questions = await self.query_engine.generate(
            focus=focus,
            emotional_state=self.emotional_state,
            need_state=self.need_state,
            identity_name=identity_name,
        )

        # 5. REMEMBER — query episodic + semantic memory
        # Augment query with source context — like how seeing a person primes
        # memories about them. "The user says X" boosts recall of user-related memories.
        if focus.source in ("user", "trainer"):
            recall_query = f"The {focus.source} says: {focus.content}"
        else:
            recall_query = focus.content
        episodic_memories = self.episodic_memory.recall(
            recall_query, n_results=5, current_valence=self.emotional_state.valence
        )
        semantic_facts = self.semantic_memory.query(focus.content, max_results=5)

        # 5.5 PRE_THINK hook
        if self.self_mod_engine:
            pre_think_ctx = build_hook_context(
                HookPoint.PRE_THINK, self,
                focus_content=focus.content,
                focus_source=focus.source,
            )
            await self.self_mod_engine.execute_hook(HookPoint.PRE_THINK, pre_think_ctx)

        # 6. THINK — LLM reasoning
        identity_summary = ""
        personality_summary = ""
        if self.soul:
            identity_summary = (
                f"{self.soul.identity.name}: {self.soul.identity.origin_story[:300]}"
            )
            from ignition.cognition.reasoning import describe_personality
            personality_summary = describe_personality(
                self.soul.personality.big_five,
                self.soul.personality.communication_style,
                self.soul.personality.temperament,
            )

        # Build conversation history string for reasoning context
        conversation_str = "\n".join(self._conversation) if self._conversation else ""

        # Build self-modification context (empty string if disabled → saves tokens)
        self_mod_ctx = self._build_self_mod_context() if self.self_mod_engine else ""

        # Rest level for sleep context
        rest_need = self.need_state.needs.get("rest")
        _rest_level = rest_need.satisfaction if rest_need else None

        # Habit context — describe relevant habits for reasoning
        habit_ctx = self.habit_system.describe_for_prompt(focus.content)

        # Compute valence trend for reasoning context
        _valence_trend = ""
        if len(self._recent_valences) >= 4:
            recent = list(self._recent_valences)
            if all(v < -0.05 for v in recent[-4:]):
                # Check if declining or just stable-negative
                if len(recent) >= 6 and recent[-1] < recent[-4]:
                    _valence_trend = "declining"
                else:
                    _valence_trend = "stable_negative"

        thought = await self.reasoning_engine.think(
            focus_content=focus.content,
            questions=questions,
            working_memory=self.working_memory.context_string(),
            episodic_memories=episodic_memories,
            semantic_facts=semantic_facts,
            emotional_state=self.emotional_state,
            identity_name=identity_name,
            identity_summary=identity_summary,
            personality_summary=personality_summary,
            focus_source=focus.source,
            last_response=self._last_response,
            conversation_history=conversation_str,
            self_modification_context=self_mod_ctx,
            rest_level=_rest_level,
            habit_context=habit_ctx,
            valence_trend=_valence_trend,
        )

        # DEEP escalation — re-run with DEEP tier for important moments
        if (
            self._should_escalate_to_deep(thought, focus.source, focus.content)
            and self._deep_calls_today < self._deep_call_limit
        ):
            log.info(
                "deep_trigger.escalating",
                reason="escalating to DEEP tier",
                deep_calls_today=self._deep_calls_today,
            )
            self._deep_calls_today += 1
            deep_thought = await self.reasoning_engine.think(
                focus_content=focus.content,
                questions=questions,
                working_memory=self.working_memory.context_string(),
                episodic_memories=episodic_memories,
                semantic_facts=semantic_facts,
                emotional_state=self.emotional_state,
                identity_name=identity_name,
                identity_summary=identity_summary,
                personality_summary=personality_summary,
                focus_source=focus.source,
                last_response=self._last_response,
                conversation_history=conversation_str,
                tier=ModelTier.DEEP,
                self_modification_context=self_mod_ctx,
                rest_level=_rest_level,
            )
            # Only use DEEP result if it's actually better than MEDIUM
            if deep_thought.error or not deep_thought.stream_of_consciousness:
                log.warning(
                    "deep_trigger.fallback_to_medium",
                    reason="DEEP returned empty or error",
                )
            else:
                thought = deep_thought

        # 6.5 POST_THINK hook — plugins can modify thought results
        if self.self_mod_engine:
            post_think_ctx = build_hook_context(
                HookPoint.POST_THINK, self, thought=thought,
            )
            post_think_result = await self.self_mod_engine.execute_hook(
                HookPoint.POST_THINK, post_think_ctx,
            )
            apply_hook_result(HookPoint.POST_THINK, post_think_result, self, thought=thought)

        # Reasoning error — handle gracefully
        # Don't decay needs during errors (prevents zeroing out during rate-limit spirals)
        if thought.error:
            log.warning("consciousness.cycle_skipped", tick=tick, reason="reasoning_error",
                        focus_source=focus.source)

            if focus.source in ("user", "trainer"):
                # User/trainer is waiting — produce a fallback response
                log.info("consciousness.fallback_response", source=focus.source)
                action = ActionEvent(
                    action_type=ActionType.SPEAK,
                    content="Hmm... meine Gedanken sind gerade etwas unklar. Kannst du das nochmal sagen?",
                    confidence=0.1,
                    reason="reasoning_error_fallback",
                )
                if self.display:
                    _top_habits = sorted(
                        [h for h in self.habit_system.habits if h.strength > 0.1],
                        key=lambda h: h.strength, reverse=True,
                    )[:4]
                    _habits_display = " · ".join(
                        f"{h.name} {h.strength:.0%}" for h in _top_habits
                    )
                    snapshot = CycleSnapshot(
                        tick=tick,
                        uptime=self.clock.uptime_str(),
                        emotion=self.emotional_state.primary_emotion,
                        valence=self.emotional_state.valence,
                        arousal=self.emotional_state.arousal,
                        concentration=self._concentration,
                        thought="[Reasoning failed — fallback response]",
                        conclusion="",
                        speech=action.content,
                        action_type=action.action_type.value,
                        focus_source=focus.source,
                        focus_content=focus.content or "",
                        confidence=0.1,
                        memories_recalled=len(episodic_memories),
                        trainer_prompt=(
                            focus.content if focus.source == "trainer" else None
                        ),
                        needs_summary=self.need_state.compact_display(),
                        habits_active=_habits_display,
                        rest_level=_rest_level if _rest_level is not None else 1.0,
                        metrics_line=self.metrics.live_stats(self.episodic_memory.count),
                        model_stats=self.router.call_stats_summary(),
                    )
                    self.display.render(snapshot)
                self._conversation.append(f"Ignis: {action.content}")
                self._last_response = action.content
                self.focus_manager.resolve()
            else:
                # Internal thought error — resolve focus to prevent retry loop
                self.focus_manager.resolve()
                self._render_idle(tick, status="Denken fehlgeschlagen... warte")

            self._concentration = self._compute_concentration()
            # Extra backoff to avoid hammering rate-limited APIs
            await asyncio.sleep(15)
            return

        # Update self-focus from reasoning output
        if thought.focus_level is not None:
            self._self_focus = self._self_focus * 0.5 + thought.focus_level * 0.5
        # Decay self-focus toward neutral (0.5)
        self._self_focus += (0.5 - self._self_focus) * 0.05

        # Save follow-up questions for future idle thinking
        # Filter dark/existential questions when valence is already negative
        _dark_markers = {
            "loch", "asche", "grab", "tod", "leer", "sinn", "void",
            "meaningless", "sterben", "death", "nichts", "dunkel",
            "darkness", "hopeless", "hoffnungslos", "verloren", "lost",
        }
        for q in thought.follow_up_questions:
            if q and q.strip():
                q_clean = q.strip()
                if self.emotional_state.valence < -0.15:
                    q_lower = q_clean.lower()
                    if any(marker in q_lower for marker in _dark_markers):
                        log.debug("follow_up.filtered_dark", question=q_clean[:60])
                        continue
                # Repetition filter — skip if >50% word overlap with last question
                if self._follow_up_questions:
                    last_words = set(self._follow_up_questions[-1].lower().split())
                    new_words = set(q_clean.lower().split())
                    if new_words and len(new_words & last_words) / len(new_words) > 0.5:
                        log.debug("follow_up.filtered_repetitive", question=q_clean[:60])
                        continue
                self._follow_up_questions.append(q_clean)

        # Update thought context for continuity
        if thought.conclusion:
            self._last_thought_context = thought.conclusion[:100]
        elif thought.stream_of_consciousness:
            self._last_thought_context = thought.stream_of_consciousness[:100]

        # Update emotional state from thought — stronger weight for intense emotions
        if thought.emotional_shift:
            intensity = (abs(thought.emotional_shift.valence) + thought.emotional_shift.arousal) / 2
            # High intensity emotions shift faster (0.35–0.55)
            weight = 0.35 + intensity * 0.2
            self.emotional_state = self.emotional_state.blend(
                thought.emotional_shift, weight=weight
            )

        # Track valence for rumination detection
        self._recent_valences.append(self.emotional_state.valence)

        # 6.9 PRE_DECIDE hook — plugins can adjust action/confidence
        if self.self_mod_engine:
            pre_decide_ctx = build_hook_context(
                HookPoint.PRE_DECIDE, self,
                thought=thought,
                focus_source=focus.source,
            )
            pre_decide_result = await self.self_mod_engine.execute_hook(
                HookPoint.PRE_DECIDE, pre_decide_ctx,
            )
            apply_hook_result(HookPoint.PRE_DECIDE, pre_decide_result, self, thought=thought)

        # 7. DECIDE — select action
        action = self.decision_maker.decide(
            thought, self.emotional_state, self.need_state,
            focus_source=focus.source,
        )

        # 8. ACT — handle self-modification first, then render display

        # Handle self-modification actions
        _self_mod_applied = False
        _self_mod_tier = 0
        _self_mod_display: str | None = None
        if action.action_type == ActionType.SELF_MODIFY and self.self_mod_engine:
            request = self.self_mod_engine.parse_proposed_action(action.content)
            if request:
                result = await self.self_mod_engine.process(request)
                _self_mod_applied = result.success
                _self_mod_tier = result.tier if result.success else 0
                _self_mod_display = f"[{'OK' if result.success else 'FAIL'}] {result.message}"
                self._last_self_mod_display = _self_mod_display
                self.working_memory.add(
                    "last_self_mod",
                    _self_mod_display,
                    relevance=0.9,
                )
                log.info(
                    "consciousness.self_modify",
                    tier=result.tier,
                    success=result.success,
                    message=result.message,
                )

        # Handle sleep action
        if action.action_type == ActionType.SLEEP and self.config.sleep_enabled:
            await self._enter_sleep()
            return

        # Pre-compute storage decision for display (actual storage happens in LEARN step)
        _should_store = (
            thought.conclusion
            and "could not structure" not in thought.conclusion.lower()
            and (
                self.emotional_state.intensity > 0.3
                or focus.source in ("user", "trainer")
                or thought.confidence > 0.7
                or thought.memory_note
            )
        )

        # Render display
        if self.display:
            # Build habits display
            _top_habits = sorted(
                [h for h in self.habit_system.habits if h.strength > 0.1],
                key=lambda h: h.strength, reverse=True,
            )[:4]
            _habits_display = " \u00b7 ".join(
                f"{h.name} {h.strength:.0%}" for h in _top_habits
            )

            snapshot = CycleSnapshot(
                tick=tick,
                uptime=self.clock.uptime_str(),
                emotion=self.emotional_state.primary_emotion,
                valence=self.emotional_state.valence,
                arousal=self.emotional_state.arousal,
                concentration=self._concentration,
                thought=thought.stream_of_consciousness,
                conclusion=thought.conclusion or "",
                speech=(
                    action.content if action.action_type == ActionType.SPEAK else None
                ),
                action_type=action.action_type.value,
                focus_source=focus.source,
                focus_content=focus.content or "",
                confidence=thought.confidence,
                memories_recalled=len(episodic_memories),
                trainer_prompt=(
                    focus.content if focus.source == "trainer" else None
                ),
                memory_note=thought.memory_note,
                stored=_should_store,
                needs_summary=self.need_state.compact_display(),
                habits_active=_habits_display,
                rest_level=_rest_level if _rest_level is not None else 1.0,
                metrics_line=self.metrics.live_stats(self.episodic_memory.count),
                model_stats=self.router.call_stats_summary(),
                self_mod_result=_self_mod_display,
                self_mod_status=self._build_self_mod_status(
                    last_action=self._last_self_mod_display,
                ),
            )
            self.display.render(snapshot)

        # Track responses in conversation history + repetition guard
        if action.action_type == ActionType.SPEAK:
            self._conversation.append(f"Ignis: {action.content}")
            self._last_response = action.content

        # Mark focus as resolved after acting
        if action.action_type in (ActionType.SPEAK, ActionType.THINK):
            self.focus_manager.resolve()

        # 9. LEARN — store experience as natural memory
        if _should_store:
            experience = self._format_experience(focus, thought, action)
            importance = self.emotional_state.intensity

            # Conscious memory note — boost importance and append to experience
            if thought.memory_note:
                experience += f" [I want to remember: {thought.memory_note}]"
                importance = max(importance, 0.8)

            # Tag memories by source — helps recall memories about specific people
            mem_tags: list[str] = [focus.source]
            if action.action_type == ActionType.SPEAK:
                mem_tags.append("conversation")

            self.episodic_memory.store(
                content=experience,
                emotion=self.emotional_state.primary_emotion,
                valence=self.emotional_state.valence,
                arousal=self.emotional_state.arousal,
                importance=importance,
                tags=mem_tags,
            )

        # 9.5 HABIT — record action pattern and reinforce matching habits
        _habit_reward = (
            (self.emotional_state.valence - _emotion_before.valence)
            + thought.confidence * 0.3
        )
        self.habit_system.reinforce_matching(focus.content, _habit_reward)
        self.habit_system.record_action(
            focus_content=focus.content,
            focus_source=focus.source,
            action_type=action.action_type.value,
            action_content=action.content,
            reward=_habit_reward,
        )

        # Update needs based on action
        if action.action_type == ActionType.SPEAK:
            self.need_state.satisfy("social", 0.1)
            self.need_state.satisfy("purpose", 0.05)
        if thought.confidence > 0.7:
            self.need_state.satisfy("understanding", 0.08)

        # Decay needs, emotions, and habits
        self.need_state.tick()
        self.habit_system.tick()
        if self.soul:
            self.emotional_state = self.emotional_state.decay(
                baseline=self.soul.emotions.baseline,
                rate=self._emotional_decay_rate,
            )

        # Update concentration at end of cycle
        self._concentration = self._compute_concentration()

        # 10. METRICS — record cycle data
        shift_mag = math.sqrt(
            (self.emotional_state.valence - _emotion_before.valence) ** 2
            + (self.emotional_state.arousal - _emotion_before.arousal) ** 2
            + (self.emotional_state.dominance - _emotion_before.dominance) ** 2
        )
        # Update active plugin count for live metrics
        if self.self_mod_engine and self.self_mod_engine._plugin_manager is not None:
            self.metrics._active_plugins = self.self_mod_engine.plugin_manager.active_plugin_count

        self.metrics.record_cycle(CycleRecord(
            tick=tick,
            timestamp=datetime.now(timezone.utc).isoformat(),
            valence=self.emotional_state.valence,
            arousal=self.emotional_state.arousal,
            dominance=self.emotional_state.dominance,
            emotional_shift_magnitude=round(shift_mag, 4),
            primary_emotion=self.emotional_state.primary_emotion,
            confidence=thought.confidence,
            action_type=action.action_type.value,
            memory_recall_count=len(episodic_memories),
            follow_up_count=len(self._follow_up_questions),
            concentration=self._concentration,
            was_idle=focus.source == "internal",
            thought_depth=2 if self.router.last_tier_used == ModelTier.DEEP else 1,
            focus_source=focus.source,
            self_mod_applied=_self_mod_applied,
            self_mod_tier=_self_mod_tier,
        ))

        # Full cycle log — captures everything for later analysis
        log.info(
            "consciousness.cycle",
            tick=tick,
            focus_source=focus.source,
            focus=focus.content or "",
            thought=thought.stream_of_consciousness,
            conclusion=thought.conclusion or "",
            action=action.action_type.value,
            speech=action.content if action.action_type == ActionType.SPEAK else "",
            emotion=self.emotional_state.primary_emotion,
            valence=f"{self.emotional_state.valence:+.2f}",
            arousal=f"{self.emotional_state.arousal:.2f}",
            confidence=f"{thought.confidence:.2f}",
            concentration=f"{self._concentration:.2f}",
            memory_note=thought.memory_note or "",
            memories_recalled=len(episodic_memories),
            stored=_should_store,
        )
