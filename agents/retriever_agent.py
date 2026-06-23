"""
RetrieverAgent

Responsibility:
  - Execute vector search for each sub-query
  - Apply cross-encoder reranking
  - Deduplicate and merge chunks across sub-queries
  - Return assembled context with source attribution

This agent owns tool calling for retrieval tools.
"""

from __future__ import annotations

import json
from typing import Any

from agents.base_agent import BaseAgent
from tools.retrieval_tools import (
    vector_search,
    cross_encoder_rerank,
    ais_document_lookup,
    clause_extractor,
)
from utils.config_loader import CONFIG
from utils.logger import logger


class RetrieverAgent(BaseAgent):
    name = "RetrieverAgent"
    description = "Retrieves relevant chunks from AIS document corpus via vector search + reranking"

    def run(
        self,
        sub_queries: list[str],
        ais_code_hint: str | None = None,
        clause_hint: str | None = None,
    ) -> dict[str, Any]:
        """
        Args:
            sub_queries: List of atomic queries to retrieve for.
            ais_code_hint: If query explicitly mentions an AIS code, use direct lookup too.
            clause_hint: If query mentions a specific clause number.

        Returns:
            {
              "chunks": [...],       # top-K merged, deduped, reranked chunks
              "sources": [...],      # source document list
              "context": str,        # assembled context string for generator
            }
        """
        logger.info(f"[{self.name}] Retrieving for {len(sub_queries)} sub-queries")
        top_k = CONFIG["retrieval"]["top_k"]
        all_chunks: list[dict] = []
        seen_hashes: set[str] = set()

        # ── 1. AIS-specific direct lookup if code is mentioned ────────────
        if ais_code_hint:
            logger.info(f"[{self.name}] AIS direct lookup: {ais_code_hint}")
            lookup_result = json.loads(ais_document_lookup.run(ais_code_hint))
            for c in lookup_result.get("chunks", []):
                _add_chunk(c, all_chunks, seen_hashes)

        # ── 2. Vector search for each sub-query ───────────────────────────
        for q in sub_queries:
            raw = json.loads(vector_search.run(q))
            for c in raw.get("chunks", []):
                _add_chunk(c, all_chunks, seen_hashes)

        if not all_chunks:
            logger.warning(f"[{self.name}] No chunks retrieved")
            return {"chunks": [], "sources": [], "context": ""}

        # ── 3. Rerank the merged pool ─────────────────────────────────────
        primary_query = sub_queries[0]
        rerank_input = json.dumps({
            "query": primary_query,
            "chunks": all_chunks,
        })
        reranked = json.loads(cross_encoder_rerank.run(rerank_input))
        final_chunks = reranked.get("chunks", all_chunks)[:top_k]

        # ── 4. Optional clause extraction ─────────────────────────────────
        if clause_hint:
            clause_input = json.dumps({
                "clause_number": clause_hint,
                "chunks": final_chunks,
            })
            clause_result = json.loads(clause_extractor.run(clause_input))
            clause_chunks = clause_result.get("matching_chunks", [])
            if clause_chunks:
                # Boost clause-specific chunks to the front
                final_chunks = clause_chunks + [
                    c for c in final_chunks if c not in clause_chunks
                ]
                final_chunks = final_chunks[:top_k]

        # ── 5. Assemble context string ────────────────────────────────────
        context_parts = []
        sources = []
        for i, chunk in enumerate(final_chunks):
            ais = chunk.get("ais_code", "")
            page = chunk.get("page", "")
            clause = chunk.get("clause", "")
            src = f"{ais} (Page {page}" + (f", {clause}" if clause else "") + ")"
            if src not in sources:
                sources.append(src)
            context_parts.append(f"[Source {i+1}: {src}]\n{chunk['content']}")

        context = "\n\n---\n\n".join(context_parts)

        logger.info(
            f"[{self.name}] Retrieved {len(final_chunks)} chunks "
            f"from {len(set(c.get('ais_code','') for c in final_chunks))} documents"
        )
        return {
            "chunks": final_chunks,
            "sources": sources,
            "context": context,
        }


def _add_chunk(chunk: dict, all_chunks: list, seen: set) -> None:
    """Deduplicate by content hash."""
    import hashlib
    content = chunk.get("content", "")
    h = hashlib.md5(content[:200].encode()).hexdigest()
    if h not in seen:
        seen.add(h)
        all_chunks.append(chunk)
