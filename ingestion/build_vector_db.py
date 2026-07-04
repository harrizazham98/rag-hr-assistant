"""
build_vector_db.py
───────────────────
Builds the Qdrant vector store from the documents in `sample_data/`.

Supports a mixed corpus:
    - .pdf   -> parsed with LlamaParse (high-fidelity table extraction),
               requires LLAMAPARSE_API_KEY. Skipped with a warning if absent.
    - .md/.txt -> loaded directly with LlamaIndex's SimpleDirectoryReader,
               no extra API key needed.

Both paths converge on the same MarkdownElementNodeParser so tables (from
either source) become first-class retrievable objects instead of being
flattened into surrounding prose.

USAGE:
    python ingestion/build_vector_db.py
    python ingestion/build_vector_db.py --source ./sample_data
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownElementNodeParser
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
import qdrant_client

from rag_engine.config import get_settings
from rag_engine.secrets import get_secrets

PARSING_INSTRUCTION = (
    "You are parsing an HR policy document. Focus primarily on extracting "
    "tables accurately (e.g. leave entitlement by grade, benefit tiers). "
    "Ensure row alignment is preserved in HTML output."
)


def load_pdf_documents(pdf_paths: list[str], llamaparse_api_key: str, llm_model: str):
    from llama_cloud_services import LlamaParse

    parser = LlamaParse(
        api_key=llamaparse_api_key,
        parse_mode="parse_page_with_agent",
        continuous_mode=True,
        model=llm_model,
        parsing_instruction=PARSING_INSTRUCTION,
        language="en",
        high_res_ocr=True,
        adaptive_long_table=True,
        spreadsheet_extract_sub_tables=True,
        outlined_table_extraction=True,
        output_tables_as_HTML=True,
        skip_diagonal_text=True,
        page_separator="\n\n---\n\n",
    )

    documents = []
    for path in pdf_paths:
        docs = parser.load_data(path)
        for doc in docs:
            doc.metadata["file_name"] = os.path.basename(path)
        documents.extend(docs)
    return documents


def load_text_documents(text_paths: list[str]):
    if not text_paths:
        return []
    reader = SimpleDirectoryReader(input_files=text_paths)
    documents = reader.load_data()
    for doc in documents:
        source = doc.metadata.get("file_path", "")
        doc.metadata["file_name"] = os.path.basename(source) if source else doc.metadata.get("file_name", "")
    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Qdrant vector store from sample_data/.")
    parser.add_argument("--source", default="./sample_data", help="Directory of documents to ingest.")
    args = parser.parse_args()

    settings = get_settings()
    secrets = get_secrets()

    llm = GoogleGenAI(model=settings.llm_main_model, api_key=secrets.google_api_key, temperature=settings.llm_temperature)
    embed_model = GoogleGenAIEmbedding(
        model_name=settings.embed_model,
        embed_batch_size=settings.embed_batch_size,
        api_key=secrets.google_api_key,
    )
    Settings.embed_model = embed_model
    Settings.llm = llm

    all_paths = sorted(glob.glob(os.path.join(args.source, "*")))
    pdf_paths = [p for p in all_paths if p.lower().endswith(".pdf")]
    text_paths = [p for p in all_paths if p.lower().endswith((".md", ".txt"))]

    if not pdf_paths and not text_paths:
        print(f"No .pdf/.md/.txt files found in '{args.source}'. Nothing to ingest.")
        return

    documents = load_text_documents(text_paths)

    if pdf_paths:
        if secrets.llamaparse_api_key:
            print(f"Parsing {len(pdf_paths)} PDF(s) with LlamaParse...")
            documents += load_pdf_documents(pdf_paths, secrets.llamaparse_api_key, settings.llm_main_model)
        else:
            print(
                f"Skipping {len(pdf_paths)} PDF(s): LLAMAPARSE_API_KEY not set. "
                "Set it in .env to enable high-fidelity PDF/table parsing."
            )

    print(f"Loaded {len(documents)} document(s). Splitting into nodes...")
    node_parser = MarkdownElementNodeParser(llm=llm, num_workers=4)
    nodes = node_parser.get_nodes_from_documents(documents, show_progress=True)
    base_nodes, objects = node_parser.get_nodes_and_objects(nodes)
    print(f"-> {len(base_nodes)} text nodes, {len(objects)} table/object nodes.")

    Path(settings.qdrant_persist_dir).mkdir(parents=True, exist_ok=True)
    client = qdrant_client.QdrantClient(path=settings.qdrant_persist_dir)
    vector_store = QdrantVectorStore(client=client, collection_name=settings.qdrant_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    storage_context.docstore.add_documents(objects)

    VectorStoreIndex(nodes=base_nodes, embed_model=embed_model, storage_context=storage_context)
    storage_context.persist(persist_dir=settings.qdrant_persist_dir)

    print(
        f"Done. Collection '{settings.qdrant_collection}' persisted to "
        f"'{settings.qdrant_persist_dir}'."
    )


if __name__ == "__main__":
    main()
