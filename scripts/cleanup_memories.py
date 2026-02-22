#!/usr/bin/env python3
"""One-time cleanup script for episodic memory.

Removes:
1. Duplicate seed memories (keeps one copy of each)
2. Exact runtime duplicates (keeps oldest)
3. "Could not structure" error memories
4. Adds seed marker for future deduplication
"""

import chromadb

DB_PATH = "data/chromadb"
SEED_MARKER_ID = "__seed_marker__"


def main():
    client = chromadb.PersistentClient(path=DB_PATH)
    col = client.get_or_create_collection("episodic_memory")

    print(f"Total memories before cleanup: {col.count()}")

    # Get all entries
    all_data = col.get(include=["documents", "metadatas"])
    ids = all_data["ids"]
    docs = all_data["documents"]
    metas = all_data["metadatas"]

    ids_to_remove = []

    # --- 1. Deduplicate seeds: keep first copy of each unique seed doc ---
    seen_seed_docs = set()
    seed_kept = 0
    seed_removed = 0
    for i, (doc_id, doc, meta) in enumerate(zip(ids, docs, metas)):
        if not meta.get("synthetic"):
            continue
        if meta.get("marker"):
            continue  # keep existing markers
        if doc in seen_seed_docs:
            ids_to_remove.append(doc_id)
            seed_removed += 1
        else:
            seen_seed_docs.add(doc)
            seed_kept += 1

    print(f"Seeds: keeping {seed_kept}, removing {seed_removed} duplicates")

    # --- 2. Remove exact runtime duplicates (keep first occurrence) ---
    seen_runtime_docs = set()
    runtime_dup_removed = 0
    for i, (doc_id, doc, meta) in enumerate(zip(ids, docs, metas)):
        if meta.get("synthetic"):
            continue
        if doc in seen_runtime_docs:
            ids_to_remove.append(doc_id)
            runtime_dup_removed += 1
        else:
            seen_runtime_docs.add(doc)

    print(f"Runtime exact duplicates removed: {runtime_dup_removed}")

    # --- 3. Remove "Could not structure" error memories ---
    error_removed = 0
    for i, (doc_id, doc, meta) in enumerate(zip(ids, docs, metas)):
        if doc_id in ids_to_remove:
            continue  # already marked
        if "could not structure" in doc.lower():
            ids_to_remove.append(doc_id)
            error_removed += 1

    print(f"Error memories removed: {error_removed}")

    # --- Execute removal ---
    if ids_to_remove:
        # ChromaDB delete in batches (max 5000)
        for i in range(0, len(ids_to_remove), 5000):
            batch = ids_to_remove[i:i + 5000]
            col.delete(ids=batch)
        print(f"Total removed: {len(ids_to_remove)}")
    else:
        print("Nothing to remove")

    # --- 4. Ensure seed marker exists ---
    try:
        existing = col.get(ids=[SEED_MARKER_ID])
        if not existing["ids"]:
            raise ValueError("no marker")
    except Exception:
        from datetime import datetime, timezone
        col.add(
            ids=[SEED_MARKER_ID],
            documents=["[seed marker — do not delete]"],
            metadatas=[{"synthetic": True, "marker": True, "timestamp": datetime.now(timezone.utc).isoformat()}],
        )
        print("Seed marker added")

    print(f"Total memories after cleanup: {col.count()}")


if __name__ == "__main__":
    main()
