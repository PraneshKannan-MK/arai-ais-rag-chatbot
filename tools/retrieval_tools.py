"""
Tools registered with LangGraph agents.

Tools:
  1. vector_search        — MMR search in ChromaDB
  2. cross_encoder_rerank — rerank top candidates with a cross-encoder
  3. ais_document_lookup  — direct AIS code lookup (e.g. "find AIS-007")
  4. clause_extractor     — extract a specific clause from context
  5. web_fallback         — (stub) fall back to web search for unknown queries

All tools return JSON strings (required by LangGraph tool calling).
"""

from __future__ import annotations

import json
from typing import Any

from langchain.tools import tool
from langchain_community.vectorstores import Chroma

from utils.config_loader import CONFIG
from utils.logger import logger

# Lazy import — vectorstore is loaded once globally
_VECTORSTORE: Chroma | None = None


def _get_vectorstore() -> Chroma:
    global _VECTORSTORE
    if _VECTORSTORE is None:
        from ingestion.vectorstore_builder import load_vectorstore
        _VECTORSTORE = load_vectorstore()
    return _VECTORSTORE


def _get_reranker():
    """Load cross-encoder model (lazy, cached)."""
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(CONFIG["retrieval"]["reranker_model"])
    except Exception as e:
        logger.warning(f"Reranker unavailable: {e}")
        return None


_RERANKER = None  # loaded on first use


@tool
def vector_search(query: str) -> str:
    """
    Search the AIS document corpus using semantic vector search.
    Returns the top-K most relevant document chunks as a JSON string.

    Args:
        query: The search query string.
    """
    cfg = CONFIG["retrieval"]
    vs = _get_vectorstore()
    top_k = cfg["top_k"]

    try:
        results = vs.similarity_search_with_score(query, k=top_k * 2)  # over-fetch for reranking
        chunks = [
            {
                "content": doc.page_content,
                "score": float(score),
                "ais_code": doc.metadata.get("ais_code", ""),
                "page": doc.metadata.get("page_num", ""),
                "clause": doc.metadata.get("clause", ""),
                "chunk_type": doc.metadata.get("chunk_type", "text"),
                "source": doc.metadata.get("source", ""),
            }
            for doc, score in results
        ]
        return json.dumps({"chunks": chunks, "query": query})
    except Exception as e:
        logger.error(f"vector_search failed: {e}")
        return json.dumps({"error": str(e), "chunks": []})


@tool
def cross_encoder_rerank(query_and_chunks_json: str) -> str:
    """
    Rerank retrieved chunks using a cross-encoder model for precision.
    Input: JSON string with 'query' and 'chunks' keys.
    Returns: Top-K chunks sorted by cross-encoder score.
    """
    global _RERANKER

    try:
        data = json.loads(query_and_chunks_json)
        query = data["query"]
        chunks = data["chunks"]
    except Exception as e:
        return json.dumps({"error": f"Parse error: {e}", "chunks": []})

    if not CONFIG["retrieval"]["rerank"]:
        # No reranking — just return top-K
        return json.dumps({"chunks": chunks[: CONFIG["retrieval"]["top_k"]]})

    if _RERANKER is None:
        _RERANKER = _get_reranker()

    if _RERANKER is None:
        return json.dumps({"chunks": chunks[: CONFIG["retrieval"]["top_k"]]})

    try:
        pairs = [(query, c["content"]) for c in chunks]
        scores = _RERANKER.predict(pairs)
        for i, c in enumerate(chunks):
            c["rerank_score"] = float(scores[i])
        chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
        top_k = CONFIG["retrieval"]["top_k"]
        return json.dumps({"chunks": chunks[:top_k], "reranked": True})
    except Exception as e:
        logger.error(f"Reranking failed: {e}")
        return json.dumps({"chunks": chunks[: CONFIG["retrieval"]["top_k"]], "reranked": False})


@tool
def ais_document_lookup(ais_code: str) -> str:
    """
    Look up all chunks belonging to a specific AIS document code.
    Useful when the query explicitly mentions an AIS standard (e.g. 'AIS-007').

    Args:
        ais_code: The AIS document code, e.g. 'AIS-007' or 'AIS-001'.
    """
    vs = _get_vectorstore()
    try:
        results = vs.get(where={"ais_code": ais_code.upper()}, limit=20)
        if not results["documents"]:
            return json.dumps({"error": f"No documents found for {ais_code}", "chunks": []})
        chunks = [
            {
                "content": doc,
                "metadata": meta,
            }
            for doc, meta in zip(results["documents"], results["metadatas"])
        ]
        return json.dumps({"ais_code": ais_code, "chunks": chunks})
    except Exception as e:
        return json.dumps({"error": str(e), "chunks": []})


@tool
def clause_extractor(clause_and_context_json: str) -> str:
    """
    Extract specific clause content from provided context chunks.
    Input: JSON with 'clause_number' and 'chunks' keys.

    Args:
        clause_and_context_json: JSON string with clause_number and chunks.
    """
    try:
        data = json.loads(clause_and_context_json)
        clause_num = data.get("clause_number", "")
        chunks = data.get("chunks", [])
    except Exception as e:
        return json.dumps({"error": str(e)})

    import re
    pattern = re.compile(r"\b" + re.escape(clause_num) + r"\b")
    matching = [c for c in chunks if pattern.search(c.get("content", ""))]
    return json.dumps({"clause_number": clause_num, "matching_chunks": matching})


@tool
def web_fallback_search(query: str) -> str:
    """
    Fallback when AIS documents don't contain the answer.
    Returns a canned message directing user to ARAI website.
    (In production, wire to SerpAPI or Tavily.)

    Args:
        query: The user query that couldn't be answered from documents.
    """
    return json.dumps({
        "message": (
            f"The query '{query}' could not be fully answered from the AIS document corpus. "
            "Please refer to https://www.araiindia.com/downloads/ais-downloads "
            "for the latest official standards."
        ),
        "source": "web_fallback",
    })


# ── Tool registry ────────────────────────────────────────────────────────────
ALL_TOOLS = [
    vector_search,
    cross_encoder_rerank,
    ais_document_lookup,
    clause_extractor,
    web_fallback_search,
]

TOOL_MAP = {t.name: t for t in ALL_TOOLS}
