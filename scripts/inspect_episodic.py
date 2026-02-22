#!/usr/bin/env python3
"""Inspect all episodic memories in ChromaDB."""

import chromadb
from collections import Counter

DB_PATH = "/mnt/c/Users/Badabumbum/IdeaProjects/ignition/data/chromadb"

def main():
    client = chromadb.PersistentClient(path=DB_PATH)

    # List all collections for context
    collections = client.list_collections()
    print(f"Collections in DB: {[c.name for c in collections]}\n")

    try:
        collection = client.get_collection("episodic_memory")
    except Exception as e:
        print(f"ERROR: Could not get 'episodic_memory' collection: {e}")
        return

    total = collection.count()
    print(f"Total episodic memories: {total}\n")

    if total == 0:
        print("No memories found.")
        return

    # Get ALL documents with metadata
    results = collection.get(
        include=["documents", "metadatas"],
        limit=total,
    )

    documents = results["documents"] or []
    metadatas = results["metadatas"] or []
    ids = results["ids"] or []

    # Track suspicious entries and stats
    suspicious = []
    seen_contents = {}
    synthetic_count = 0
    runtime_count = 0

    print("=" * 110)
    print(f"{'#':>4}  {'Emotion':<16} {'Val':>5} {'Aro':>5} {'Imp':>5} {'Seed':>5}  Content (first 120 chars)")
    print("=" * 110)

    for i, (doc_id, doc, meta) in enumerate(zip(ids, documents, metadatas)):
        content = doc or ""
        meta = meta or {}

        emotion = meta.get("emotion", "?")
        valence = meta.get("valence", "?")
        arousal = meta.get("arousal", "?")
        importance = meta.get("importance", "?")
        is_synthetic = meta.get("synthetic", meta.get("seeded", False))

        if is_synthetic:
            synthetic_count += 1
        else:
            runtime_count += 1

        # Format numeric values
        def fmt(v):
            if isinstance(v, (int, float)):
                return f"{v:.2f}"
            return str(v)

        truncated = content[:120].replace("\n", " ")
        seed_flag = "YES" if is_synthetic else "no"

        print(f"{i:>4}  {str(emotion):<16} {fmt(valence):>5} {fmt(arousal):>5} {fmt(importance):>5} {seed_flag:>5}  {truncated}")

        # --- Suspicious checks ---
        flags = []

        if not content or content.strip() == "":
            flags.append("EMPTY content")

        if len(content.strip()) < 10 and content.strip():
            flags.append(f"VERY SHORT ({len(content.strip())} chars)")

        if "Could not structure" in content:
            flags.append("Contains 'Could not structure'")

        error_keywords = ["error", "traceback", "exception", "failed to"]
        for kw in error_keywords:
            if kw.lower() in content.lower()[:200]:
                flags.append(f"Error-like content ('{kw}')")
                break

        # Duplicate check (by first 100 chars)
        content_key = content.strip()[:100]
        if content_key in seen_contents:
            flags.append(f"DUPLICATE of #{seen_contents[content_key]}")
        else:
            seen_contents[content_key] = i

        if flags:
            suspicious.append((i, doc_id, flags))

    # --- Summary ---
    print("\n" + "=" * 110)
    print("SUMMARY")
    print("=" * 110)
    print(f"  Total memories:      {total}")
    print(f"  Synthetic/seeded:    {synthetic_count}")
    print(f"  Runtime (organic):   {runtime_count}")
    print(f"  Suspicious entries:  {len(suspicious)}")

    if suspicious:
        print(f"\n  --- Suspicious Details ---")
        for idx, doc_id, flags in suspicious:
            id_display = doc_id[:40] + "..." if len(doc_id) > 40 else doc_id
            print(f"  #{idx} (id={id_display}): {', '.join(flags)}")

    print()


if __name__ == "__main__":
    main()
