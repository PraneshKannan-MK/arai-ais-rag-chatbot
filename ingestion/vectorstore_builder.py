"""
Vectorstore builder.
Uses HuggingFace embeddings locally (no Ollama for embeddings).
LLM still uses Ollama mistral for generation.

Run:
  python -m ingestion.vectorstore_builder --force
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from utils.config_loader import CONFIG
from utils.logger import logger


def get_embeddings():
    """
    HuggingFace embeddings — runs fully locally, no Ollama required.
    Uses BAAI/bge-small-en-v1.5 (smaller/faster than bge-base, still good quality).
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings

    # Use small model — faster on CPU, lower RAM
    model_name = os.getenv("HF_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    logger.info(f"Embeddings: HuggingFace/{model_name} (local, no Ollama needed)")

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32,
        },
    )


def _get_chroma(embeddings, persist_dir: str):
    try:
        from langchain_chroma import Chroma
    except ImportError:
        from langchain_community.vectorstores import Chroma

    return Chroma(
        collection_name=CONFIG["vectorstore"]["collection_name"],
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )


def build_vectorstore(
    pdf_dir: Optional[str] = None,
    persist_dir: Optional[str] = None,
    force_rebuild: bool = False,
):
    root = Path(CONFIG["_root"])
    cfg_vs = CONFIG["vectorstore"]
    cfg_ing = CONFIG["ingestion"]

    pdf_dir = pdf_dir or str(root / cfg_ing["pdf_dir"])
    persist_dir = persist_dir or str(root / cfg_vs["persist_dir"])
    Path(persist_dir).mkdir(parents=True, exist_ok=True)

    embeddings = get_embeddings()

    # Check existing
    existing_db = Path(persist_dir) / "chroma.sqlite3"
    if existing_db.exists() and not force_rebuild:
        logger.info("Vectorstore already exists. Loading from disk.")
        return _get_chroma(embeddings, persist_dir)

    # Parse — ONCE
    from ingestion.pdf_parser import parse_all_pdfs
    docs = parse_all_pdfs(
        pdf_dir,
        ocr_threshold=50,
        extract_tables=cfg_ing["extract_tables"],
    )
    if not docs:
        raise ValueError(f"No PDFs found in {pdf_dir}")

    # Chunk — ONCE
    from ingestion.chunker import chunk_all_documents
    chunks = chunk_all_documents(docs)

    logger.info(f"Embedding {len(chunks)} chunks into ChromaDB...")
    lc_docs = [c.to_langchain_doc() for c in chunks]

    try:
        from langchain_chroma import Chroma
    except ImportError:
        from langchain_community.vectorstores import Chroma

    # Batch size 500 is fine for HuggingFace (runs in Python process)
    BATCH_SIZE = 500
    vectorstore = None

    for i in range(0, len(lc_docs), BATCH_SIZE):
        batch = lc_docs[i: i + BATCH_SIZE]
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                collection_name=cfg_vs["collection_name"],
                persist_directory=persist_dir,
            )
        else:
            vectorstore.add_documents(batch)
        logger.info(
            f"  Batch {i // BATCH_SIZE + 1}: "
            f"{i + len(batch)}/{len(lc_docs)} chunks done"
        )

    logger.info(f"Vectorstore built at: {persist_dir}")
    return vectorstore


def load_vectorstore():
    root = Path(CONFIG["_root"])
    persist_dir = str(root / CONFIG["vectorstore"]["persist_dir"])
    return _get_chroma(get_embeddings(), persist_dir)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Force rebuild")
    args = parser.parse_args()
    vs = build_vectorstore(force_rebuild=args.force)
    logger.info(f"Done. Total chunks in DB: {vs._collection.count()}")