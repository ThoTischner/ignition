"""One-time cleanup: Remove error artifacts from Ignis' data.

429 rate-limit errors caused garbage memories and polluted state.
The bug is fixed (thought.error → skip LEARN), but old artifacts remain.

Usage:
    python scripts/cleanup_errors.py          # dry-run (default)
    python scripts/cleanup_errors.py --apply  # actually delete
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chromadb

# ── Paths ──────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STATE_PATH = DATA_DIR / "state.json"
CHROMADB_PATH = DATA_DIR / "chromadb"

# ── Patterns that indicate error artifacts ─────────────────────────────
ERROR_PATTERNS = [
    "encountered an issue",
    "Could not structure",
    "Error in reasoning",
]

COLLECTION_NAME = "episodic_memory"


def cleanup_chromadb(dry_run: bool) -> int:
    """Remove error memories from ChromaDB. Returns count of deleted entries."""
    if not CHROMADB_PATH.exists():
        print("  ChromaDB path not found, skipping.")
        return 0

    client = chromadb.PersistentClient(path=str(CHROMADB_PATH))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    before_count = collection.count()
    print(f"  Memories before: {before_count}")

    total_deleted = 0

    for pattern in ERROR_PATTERNS:
        # Query for matching documents
        results = collection.get(
            where_document={"$contains": pattern},
        )

        ids = results["ids"]
        docs = results["documents"] or []

        if not ids:
            print(f"  Pattern '{pattern}': 0 matches")
            continue

        print(f"  Pattern '{pattern}': {len(ids)} matches")
        for i, doc_id in enumerate(ids):
            preview = docs[i][:100] if i < len(docs) else "?"
            print(f"    - [{doc_id[:8]}] {preview}")

        if not dry_run:
            collection.delete(ids=ids)
            total_deleted += len(ids)
            print(f"    → deleted {len(ids)}")
        else:
            total_deleted += len(ids)
            print(f"    → would delete {len(ids)} (dry-run)")

    after_count = collection.count()
    print(f"  Memories after: {after_count}")
    return total_deleted


def cleanup_state(dry_run: bool) -> dict:
    """Clean error entries from state.json. Returns summary of changes."""
    if not STATE_PATH.exists():
        print("  state.json not found, skipping.")
        return {}

    with open(STATE_PATH) as f:
        state = json.load(f)

    changes = {}

    # ── Filter conversation entries ────────────────────────────────────
    conversation = state.get("conversation", [])
    original_len = len(conversation)

    cleaned = [
        msg for msg in conversation
        if not any(pattern in msg for pattern in ERROR_PATTERNS)
    ]
    removed = original_len - len(cleaned)
    changes["conversation_removed"] = removed

    if removed:
        print(f"  Conversation: removed {removed}/{original_len} error entries")
        for msg in conversation:
            if any(p in msg for p in ERROR_PATTERNS):
                print(f"    - {msg[:100]}")
    else:
        print(f"  Conversation: no error entries found ({original_len} total)")

    state["conversation"] = cleaned

    # ── Also deduplicate consecutive conversation entries ──────────────
    deduped = []
    for msg in state["conversation"]:
        if not deduped or msg != deduped[-1]:
            deduped.append(msg)

    dupes_removed = len(state["conversation"]) - len(deduped)
    if dupes_removed:
        print(f"  Conversation: removed {dupes_removed} consecutive duplicates")
        changes["duplicates_removed"] = dupes_removed
    state["conversation"] = deduped

    # ── Reset last_thought_context ─────────────────────────────────────
    old_context = state.get("last_thought_context", "")
    if old_context:
        print(f"  last_thought_context: '{old_context[:80]}...' → ''")
        state["last_thought_context"] = ""
        changes["thought_context_reset"] = True
    else:
        print("  last_thought_context: already empty")

    # ── Save ───────────────────────────────────────────────────────────
    if not dry_run:
        with open(STATE_PATH, "w") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        print("  → state.json saved")
    else:
        print("  → would save state.json (dry-run)")

    return changes


def main() -> None:
    apply = "--apply" in sys.argv
    mode = "APPLY" if apply else "DRY-RUN"

    print(f"{'='*60}")
    print(f"  Ignis Error Cleanup [{mode}]")
    print(f"{'='*60}")

    print(f"\n[1/2] ChromaDB ({CHROMADB_PATH})")
    deleted = cleanup_chromadb(dry_run=not apply)

    print(f"\n[2/2] State ({STATE_PATH})")
    changes = cleanup_state(dry_run=not apply)

    print(f"\n{'='*60}")
    print(f"  Summary")
    print(f"{'='*60}")
    print(f"  ChromaDB entries to remove: {deleted}")
    print(f"  Conversation errors removed: {changes.get('conversation_removed', 0)}")
    print(f"  Duplicates removed: {changes.get('duplicates_removed', 0)}")
    print(f"  Thought context reset: {changes.get('thought_context_reset', False)}")

    if not apply:
        print(f"\n  → Re-run with --apply to execute changes")


if __name__ == "__main__":
    main()
