"""
update_document.py
────────────────────
Updates one or more existing documents in the vector store: deletes the old
vectors for a source file (matched by base filename, ignoring a trailing
date stamp) then re-parses, re-embeds, and re-inserts the new version.

HOW IT WORKS:
    1. Deletes existing vectors matching the OLD base filename.
    2. Re-parses the NEW file from --source (PDF via LlamaParse, else
       loaded directly).
    3. Re-embeds and re-inserts into the vector store.

USAGE:
    # Same filename, new content:
    python ingestion/update_document.py ./sample_data/leave-policy.md

    # Renamed file (old content should be removed under its old name):
    python ingestion/update_document.py ./sample_data/leave-policy-v2.md --old "leave-policy.md"
"""

from __future__ import annotations

import argparse
import os
import re

from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownElementNodeParser
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client.models import FieldCondition, Filter, MatchText, PointIdsList
import qdrant_client

from rag_engine.config import get_settings
from rag_engine.secrets import get_secrets


def get_base_name(file_name: str) -> str:
    """Strips extension and a trailing 8-digit date (YYYYMMDD) for matching.

    "leave-policy-20260226.md" -> "leave-policy"
    """
    name_without_ext = os.path.splitext(file_name)[0]
    return re.sub(r"[-_]?\d{8}\s*$", "", name_without_ext).strip()


def delete_document_chunks(client, collection_name: str, file_name: str) -> None:
    base_name = get_base_name(file_name)
    print(f"   Searching for existing vectors with base name: '{base_name}'")

    all_ids = []
    offset = None
    while True:
        results, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=Filter(
                must=[FieldCondition(key="metadata.file_name", match=MatchText(text=base_name))]
            ),
            limit=100,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        all_ids.extend([r.id for r in results])
        if offset is None:
            break

    if all_ids:
        client.delete(collection_name=collection_name, points_selector=PointIdsList(points=all_ids))
        print(f"   Deleted {len(all_ids)} existing vector(s) for base name '{base_name}'")
    else:
        print(f"   No existing vectors found for base name '{base_name}' -- will insert as new.")


def main() -> None:
    arg_parser = argparse.ArgumentParser(description="Update a document in the vector store.")
    arg_parser.add_argument("source", help="Path to the new/updated file.")
    arg_parser.add_argument("--old", default=None, help="Old filename to delete, if the file was renamed.")
    args = arg_parser.parse_args()

    settings = get_settings()
    secrets = get_secrets()

    llm = GoogleGenAI(model=settings.llm_main_model, api_key=secrets.google_api_key)
    embed_model = GoogleGenAIEmbedding(
        model_name=settings.embed_model, embed_batch_size=settings.embed_batch_size, api_key=secrets.google_api_key
    )
    Settings.embed_model = embed_model
    Settings.llm = llm

    client = qdrant_client.QdrantClient(path=settings.qdrant_persist_dir)
    if not any(c.name == settings.qdrant_collection for c in client.get_collections().collections):
        print(f"Collection '{settings.qdrant_collection}' not found. Run build_vector_db.py first.")
        return

    vector_store = QdrantVectorStore(client=client, collection_name=settings.qdrant_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store, persist_dir=settings.qdrant_persist_dir)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)

    file_name = os.path.basename(args.source)
    delete_name = args.old if args.old else file_name
    print(f"New file      : {file_name}")
    print(f"Delete target : {delete_name}")

    delete_document_chunks(client, settings.qdrant_collection, delete_name)

    if args.source.lower().endswith(".pdf"):
        if not secrets.llamaparse_api_key:
            print("Cannot parse a PDF without LLAMAPARSE_API_KEY set. Aborting.")
            return
        from llama_cloud_services import LlamaParse

        parser = LlamaParse(
            api_key=secrets.llamaparse_api_key,
            parse_mode="parse_page_with_agent",
            continuous_mode=True,
            model=settings.llm_main_model,
            language="en",
        )
        documents = parser.load_data(args.source)
    else:
        documents = SimpleDirectoryReader(input_files=[args.source]).load_data()

    for doc in documents:
        doc.metadata["file_name"] = file_name

    node_parser = MarkdownElementNodeParser(llm=llm, num_workers=4)
    nodes = node_parser.get_nodes_from_documents(documents)
    base_nodes, objects = node_parser.get_nodes_and_objects(nodes)
    print(f"-> Extracted {len(base_nodes)} text nodes and {len(objects)} table/object nodes.")

    storage_context.docstore.add_documents(objects)
    index.insert_nodes(base_nodes + objects)
    storage_context.persist(persist_dir=settings.qdrant_persist_dir)

    print(f"'{file_name}' updated and saved to disk.")


if __name__ == "__main__":
    main()
