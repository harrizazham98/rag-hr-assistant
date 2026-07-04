"""
list_documents.py
──────────────────
Lists every unique source filename currently indexed in the vector store.

USAGE:
    python ingestion/list_documents.py
"""

from __future__ import annotations

import qdrant_client

from rag_engine.config import get_settings


def main() -> None:
    settings = get_settings()
    client = qdrant_client.QdrantClient(path=settings.qdrant_persist_dir)

    all_filenames = set()
    offset = None

    while True:
        results, offset = client.scroll(
            collection_name=settings.qdrant_collection,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for r in results:
            fname = r.payload.get("metadata", {}).get("file_name") or r.payload.get("file_name")
            if fname:
                all_filenames.add(fname)
        if offset is None:
            break

    print(f"Total unique files: {len(all_filenames)}\n")
    for name in sorted(all_filenames):
        print(f"  - {name}")


if __name__ == "__main__":
    main()
