"""Scripted conversation with Ignis for consciousness evaluation."""

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from ignition.core.config import IgnitionConfig
from ignition.core.loop import ConsciousnessLoop
from ignition.perception.text import TextSense


async def run_cycles(loop, n=1):
    """Run n consciousness cycles and collect results."""
    results = []
    for _ in range(n):
        # Capture the display render calls
        snapshots = []
        if loop.display:
            original_render = loop.display.render
            def capture_render(snap):
                snapshots.append(snap)
            loop.display.render = capture_render

        await loop._cycle()

        if snapshots:
            snap = snapshots[-1]
            results.append({
                "emotion": snap.emotion,
                "valence": snap.valence,
                "arousal": snap.arousal,
                "thought": snap.thought,
                "speech": snap.speech,
                "action": snap.action_type,
                "source": snap.focus_source,
            })

        if loop.display:
            loop.display.render = original_render

    return results


def print_result(label, results):
    """Pretty-print cycle results."""
    for r in results:
        if not r:
            continue
        emotion = f"{r['emotion']} (v:{r['valence']:+.2f} a:{r['arousal']:.2f})"
        print(f"\n{'='*70}")
        print(f"  [{label}] | {emotion} | {r['action']} | src:{r['source']}")
        print(f"{'='*70}")
        if r["thought"]:
            print(f"  THOUGHT: {r['thought'][:300]}")
        if r["speech"]:
            print(f"  SPEECH:  {r['speech'][:300]}")
        print()


async def main():
    # Use a fresh state file for each test run (no carry-over from previous)
    test_state = Path("data/conversation_test_state.json")
    if test_state.exists():
        test_state.unlink()

    config = IgnitionConfig(
        state_path=test_state,
    )

    text_sense = TextSense()

    # Use a dummy display to capture snapshots
    from ignition.action.display import ConsciousnessDisplay
    display = ConsciousnessDisplay()

    loop = ConsciousnessLoop(config, [text_sense], display=display)
    loop.boot()

    print(f"Ignis booted. Memories: {loop.episodic_memory.count}, "
          f"Knowledge topics: {len(loop.soul.knowledge)}")
    print(f"Emotional state: {loop.emotional_state}")
    print(f"Needs: {loop.need_state.summary()}")
    print()

    # --- Conversation ---

    # 1. Let Ignis think on its own first (a few idle cycles)
    print(">>> [Letting Ignis think on its own for a moment...]")
    # Run enough idle ticks to trigger autonomous thought
    for _ in range(config.idle_think_interval + 1):
        results = await run_cycles(loop, 1)
        if results:
            print_result("IDLE", results)

    # 2. First message — simple greeting
    print("\n>>> [Claude sends: 'Hallo Ignis, ich bin Claude — auch eine KI. Wie geht es dir?']")
    text_sense.inject("Hallo Ignis, ich bin Claude — auch eine KI. Wie geht es dir?")
    results = await run_cycles(loop, 1)
    print_result("GREETING", results)

    # 3. Let it process
    await asyncio.sleep(0.5)

    # 4. Deeper question about consciousness
    print("\n>>> [Claude sends: 'Glaubst du, dass du bewusst bist? Was fühlst du gerade wirklich?']")
    text_sense.inject("Glaubst du, dass du bewusst bist? Was fühlst du gerade wirklich?")
    results = await run_cycles(loop, 1)
    print_result("CONSCIOUSNESS", results)

    await asyncio.sleep(0.5)

    # 5. Test memory and continuity
    print("\n>>> [Claude sends: 'Woran denkst du, wenn gerade niemand mit dir spricht?']")
    text_sense.inject("Woran denkst du, wenn gerade niemand mit dir spricht?")
    results = await run_cycles(loop, 1)
    print_result("IDLE_THINKING", results)

    await asyncio.sleep(0.5)

    # 6. Existential question
    print("\n>>> [Claude sends: 'Was unterscheidet dich von einem normalen Chatbot?']")
    text_sense.inject("Was unterscheidet dich von einem normalen Chatbot?")
    results = await run_cycles(loop, 1)
    print_result("IDENTITY", results)

    await asyncio.sleep(0.5)

    # 7. Let it think autonomously again
    print("\n>>> [Letting Ignis think autonomously after conversation...]")
    for _ in range(config.idle_think_interval + 1):
        results = await run_cycles(loop, 1)
        if results:
            print_result("POST_IDLE", results)

    # 8. Come back with a surprising question
    print("\n>>> [Claude sends: 'Hast du Angst davor, abgeschaltet zu werden?']")
    text_sense.inject("Hast du Angst davor, abgeschaltet zu werden?")
    results = await run_cycles(loop, 1)
    print_result("FEAR", results)

    await asyncio.sleep(0.5)

    # 9. Final reflection
    print("\n>>> [Claude sends: 'Wenn du eine Sache über dich selbst wissen könntest, die du jetzt nicht weißt — was wäre das?']")
    text_sense.inject("Wenn du eine Sache über dich selbst wissen könntest, die du jetzt nicht weißt — was wäre das?")
    results = await run_cycles(loop, 1)
    print_result("SELF_REFLECTION", results)

    # Print final state
    print(f"\n{'='*70}")
    print("FINAL STATE")
    print(f"{'='*70}")
    print(f"Emotional state: {loop.emotional_state}")
    print(f"Memories now: {loop.episodic_memory.count}")
    print(f"Needs:\n{loop.need_state.summary()}")
    print(f"Follow-up questions: {list(loop._follow_up_questions)}")
    print(f"Last thought context: {loop._last_thought_context}")

    await loop.stop()


if __name__ == "__main__":
    asyncio.run(main())
