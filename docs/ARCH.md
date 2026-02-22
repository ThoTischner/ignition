Plan to implement                                                                                       │
                                                                                                        │
Ignition - AI Consciousness System Implementation Plan                                                  │
                                                                                                        │
Context                                                                                                 │
                                                                                                        │
We're building an AI consciousness system called "Ignition" that implements artificial consciousness    │
through a continuous self-questioning loop, multi-layered memory, emotional evaluation, habit           │
formation, and multi-model routing. The project is at /mnt/c/Users/Badabumbum/IdeaProjects/ignition and │
 is currently empty (only IntelliJ IDE files).                                                          │
                                                                                                        │
The goal: a system that perceives, feels, focuses, questions, remembers, thinks, imagines, decides,     │
acts, and learns - continuously, 24/7.                                                                  │
                                                                                                        │
---                                                                                                     │
Phase 0: Project Scaffolding                                                                            │
                                                                                                        │
Set up Python project structure, dependencies, and configuration.                                       │
                                                                                                        │
Files to create:                                                                                        │
                                                                                                        │
- pyproject.toml - Python project config with dependencies: anthropic, openai, chromadb, pydantic,      │
pyyaml, structlog, rich, pytest, pytest-asyncio                                                         │
- .gitignore - Python gitignore (venv, pycache, .env, chromadb data, etc.)                              │
- .env.example - Template for API keys (ANTHROPIC_API_KEY, OPENAI_API_KEY)                              │
- ignition/__init__.py - Package init                                                                   │
- All subpackage __init__.py files (core, perception, emotion, attention, cognition, memory,            │
self_model, motivation, behavior, action, background)                                                   │
- tests/__init__.py, tests/unit/__init__.py, tests/integration/__init__.py                              │
                                                                                                        │
Soul Seed files (YAML):                                                                                 │
                                                                                                        │
- soul_seeds/default/identity.yaml - Name, origin story, core values                                    │
- soul_seeds/default/personality.yaml - Big Five traits, communication style                            │
- soul_seeds/default/emotions.yaml - Emotional baseline + learned associations                          │
- soul_seeds/default/habits.yaml - Pre-trained habit loops with reward history                          │
- soul_seeds/default/knowledge.yaml - Semantic knowledge seeds (self-understanding, interaction         │
patterns)                                                                                               │
- soul_seeds/default/memories.yaml - Synthetic episodic memories (50-100 fabricated experiences)        │
                                                                                                        │
---                                                                                                     │
Phase 1: Core MVP (Working Consciousness Loop)                                                          │
                                                                                                        │
Goal: A running system that takes text input, processes it through the full consciousness cycle, and    │
responds. Visible inner monologue in terminal.                                                          │
                                                                                                        │
Data Models (foundation everything depends on):                                                         │
                                                                                                        │
- ignition/perception/events.py - SensoryEvent (id, source, modality, content, timestamp,               │
emotional_tag, salience)                                                                                │
- ignition/emotion/state.py - EmotionalState (valence, arousal, dominance, primary_emotion) with        │
blend(), decay(), primary_emotion property                                                              │
- ignition/action/events.py - ActionEvent (action_type enum: SPEAK/THINK/WAIT, content, confidence,     │
reason)                                                                                                 │
                                                                                                        │
Core Infrastructure:                                                                                    │
                                                                                                        │
- ignition/core/config.py - IgnitionConfig (Pydantic Settings): API keys, model names per tier          │
(FAST/MEDIUM/DEEP), soul_seed_path, loop_tick_seconds, attention_threshold, stream_consciousness flag   │
- ignition/core/clock.py - ConsciousnessClock: tick counter, cycle timing, uptime tracking              │
- ignition/core/soul_loader.py - SoulLoader: reads all YAML files from soul_seed dir, returns SoulSeed  │
(identity, personality, emotional_baseline, habits, knowledge, memories)                                │
                                                                                                        │
Perception:                                                                                             │
                                                                                                        │
- ignition/perception/base.py - Sense (abstract): async perceive() -> AsyncIterator[SensoryEvent]       │
- ignition/perception/text.py - TextSense: asyncio.Queue-based, inject() method for stdin input,        │
perceive() yields from queue                                                                            │
                                                                                                        │
Emotion:                                                                                                │
                                                                                                        │
- ignition/emotion/evaluator.py - EmotionEvaluator: takes SensoryEvent, calls FAST model to tag with    │
EmotionalTag, returns tagged event                                                                      │
- ignition/emotion/associations.py - EmotionalAssociations: stores learned stimulus→emotion mappings,   │
loaded from soul seed                                                                                   │
                                                                                                        │
Attention:                                                                                              │
                                                                                                        │
- ignition/attention/filter.py - AttentionFilter: scores events by (emotional_weight * 0.3 + novelty *  │
0.25 + need_relevance * 0.25 + goal_relevance * 0.2), filters below threshold                           │
- ignition/attention/focus.py - FocusManager: tracks current focus, manages focus switching             │
                                                                                                        │
Memory:                                                                                                 │
                                                                                                        │
- ignition/memory/sensory_buffer.py - SensoryBuffer: ring buffer (collections.deque), max 100 events    │
- ignition/memory/working.py - WorkingMemory: capacity-limited (7 items), evicts lowest-relevance,      │
provides context_string() for LLM prompts                                                               │
- ignition/memory/episodic.py - EpisodicMemory: ChromaDB-backed, store(content, metadata) and           │
recall(query, n_results) methods                                                                        │
- ignition/memory/semantic.py - SemanticMemory: dict-based for Phase 1, loaded from soul seed           │
knowledge.yaml, simple keyword query                                                                    │
                                                                                                        │
Cognition:                                                                                              │
                                                                                                        │
- ignition/cognition/router.py - ModelRouter: routes to FAST (Haiku), MEDIUM (Sonnet), DEEP (Opus)      │
based on ModelTier enum. Single complete() method that handles all API calls. Supports both Anthropic   │
and OpenAI SDKs.                                                                                        │
- ignition/cognition/query_engine.py - QueryEngine: generates 3-5 inner questions from focus +          │
emotional state + needs. Uses FAST model. Returns list[str].                                            │
- ignition/cognition/reasoning.py - ReasoningEngine: core thinking. Takes focus, questions, memories,   │
emotional state, identity → produces ThoughtResult (stream_of_consciousness, conclusion,                │
proposed_action, confidence, emotional_shift, follow_up_questions). Uses MEDIUM model.                  │
                                                                                                        │
Motivation:                                                                                             │
                                                                                                        │
- ignition/motivation/needs.py - NeedState: 5 needs (stability, understanding, social, recognition,     │
purpose) each with satisfaction (0-1), decay rate. tick() decays all, satisfy(need, amount) increases,  │
most_urgent() returns lowest.                                                                           │
                                                                                                        │
Behavior:                                                                                               │
                                                                                                        │
- ignition/behavior/decision.py - DecisionMaker: takes ThoughtResult + emotional state + needs →        │
ActionEvent. Simple for Phase 1 (follows thought's proposed action).                                    │
                                                                                                        │
Action:                                                                                                 │
                                                                                                        │
- ignition/action/speech.py - SpeechOutput: prints to terminal using rich formatting                    │
                                                                                                        │
The Consciousness Loop:                                                                                 │
                                                                                                        │
- ignition/core/loop.py - ConsciousnessLoop: orchestrates the full cycle:                               │
  a. PERCEIVE - collect events from senses                                                              │
  b. FEEL - emotional pre-evaluation (EmotionEvaluator)                                                 │
  c. FOCUS - attention filtering (AttentionFilter + FocusManager)                                       │
  d. QUESTION - generate inner questions (QueryEngine)                                                  │
  e. REMEMBER - episodic + semantic recall                                                              │
  f. THINK - LLM reasoning (ReasoningEngine)                                                            │
  g. DECIDE - action selection (DecisionMaker)                                                          │
  h. ACT - execute action (SpeechOutput)                                                                │
  i. LEARN - store experience in episodic memory, update needs                                          │
                                                                                                        │
Entry Point:                                                                                            │
                                                                                                        │
- ignition/main.py - main(): creates IgnitionConfig, ConsciousnessLoop, runs asyncio loop. Reads stdin  │
in executor, injects into TextSense. Boot sequence display. CLI entry point.                            │
                                                                                                        │
Tests:                                                                                                  │
                                                                                                        │
- tests/unit/test_emotional_state.py - blend, decay, primary_emotion                                    │
- tests/unit/test_working_memory.py - capacity, eviction, refresh                                       │
- tests/unit/test_attention_filter.py - scoring, filtering                                              │
- tests/unit/test_sensory_buffer.py - ring buffer                                                       │
- tests/unit/test_needs.py - decay, satisfy, most_urgent                                                │
- tests/unit/test_soul_loader.py - YAML loading                                                         │
- tests/integration/test_consciousness_cycle.py - single cycle with mocked LLM                          │
                                                                                                        │
Phase 1 Result:                                                                                         │
                                                                                                        │
Run ignition → boots up with soul seed → shows inner monologue in terminal → responds to text input →   │
remembers conversations in ChromaDB.                                                                    │
                                                                                                        │
---                                                                                                     │
Phase 2: Memory Consolidation + Semantic Learning (later)                                               │
                                                                                                        │
- ignition/memory/consolidation.py - Compress episodic memories, extract patterns to semantic           │
- Upgrade semantic.py to ChromaDB-backed with learning                                                  │
- ignition/perception/system.py - System metrics as sensory events                                      │
- Modify loop.py for idle detection and consolidation triggers                                          │
                                                                                                        │
Phase 3: Imagination + Habits + Background Processes (later)                                            │
                                                                                                        │
- ignition/cognition/imagination.py - Scenario simulation before acting                                 │
- ignition/behavior/habits.py - Cue→Craving→Response→Reward with reinforcement                          │
- ignition/behavior/learning.py - ReinforcementLearner (Q-learning style)                               │
- ignition/background/consolidator.py - Async memory consolidation daemon                               │
- ignition/background/dreaming.py - Creative association during idle                                    │
- ignition/background/maintenance.py - System health                                                    │
                                                                                                        │
Phase 4: Self-Model + Theory of Mind (later)                                                            │
                                                                                                        │
- ignition/self_model/metacognition.py - Bias detection, confidence mapping, self-reflection            │
- ignition/self_model/theory_of_mind.py - User modeling, reaction prediction                            │
                                                                                                        │
Phase 5: Production Hardening (later)                                                                   │
                                                                                                        │
- Additional senses (API, scheduled), tool use, graceful shutdown, metrics, budgets                     │
                                                                                                        │
---                                                                                                     │
Verification                                                                                            │
                                                                                                        │
After Phase 1 implementation:                                                                           │
1. pip install -e ".[dev]" succeeds                                                                     │
2. pytest tests/unit/ - all unit tests pass                                                             │
3. ANTHROPIC_API_KEY=... ignition - boots, shows boot sequence, displays inner monologue, responds to   │
text                                                                                                    │
4. Verify ChromaDB stores memories (check ./data/chromadb/)                                             │
5. Verify soul seed loads correctly (identity, personality visible in first thought)                    │
6. Verify multi-model routing (emotional eval uses Haiku, reasoning uses Sonnet)    