"""
delete_document.py
────────────────────
Deletes all vectors for a specific source filename from the vector store.

USAGE:
    python ingestion/delete_document.py "leave-policy.md"
"""

from __future__ import annotations

import sys

import qdrant_client
from qdrant_client.models import PointIdsList

from rag_engine.config import get_settings


def delete_by_filename(client, collection_name: str, file_name: str) -> None:
    print(f"\nFile input   : {file_name}")
    print(f"Searching in : {collection_name}\n")

    all_ids = []
    offset = None

    while True:
        results, offset = client.scroll(
            collection_name=collection_name,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for r in results:
            fname = r.payload.get("metadata", {}).get("file_name") or r.payload.get("file_name", "")
            if fname == file_name:
                print(f"   Found: [{r.id}]  ->  {fname}")
                all_ids.append(r.id)
        if offset is None:
            break

    if not all_ids:
        print(f"No vectors found matching '{file_name}'. Nothing deleted.")
        print("Tip: run list_documents.py to see the exact filenames stored.")
        return

    print(f"\n{'-' * 50}")
    print(f"{len(all_ids)} vector(s) will be deleted for '{file_name}'.")
    confirm = input("Confirm delete? (yes/no): ").strip().lower()

    if confirm != "yes":
        print("Deletion cancelled.")
        return

    client.delete(collection_name=collection_name, points_selector=PointIdsList(points=all_ids))
    print(f"Successfully deleted {len(all_ids)} vector(s) for '{file_name}'.")


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python ingestion/delete_document.py "<filename>"')
        sys.exit(1)

    file_name = sys.argv[1]
    settings = get_settings()
    client = qdrant_client.QdrantClient(path=settings.qdrant_persist_dir)

    collections = client.get_collections().collections
    if not any(c.name == settings.qdrant_collection for c in collections):
        print(f"Collection '{settings.qdrant_collection}' not found in '{settings.qdrant_persist_dir}'.")
        sys.exit(1)

    delete_by_filename(client, settings.qdrant_collection, file_name)


if __name__ == "__main__":
    main()
