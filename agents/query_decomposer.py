"""
QueryDecomposerAgent

Breaks complex multi-hop queries into atomic sub-queries.
Resolves coreferences from conversation history.
"""
from __future__ import annotations

import json
import re
from typing import Any

from langchain.schema import HumanMessage, SystemMessage

from agents.base_agent import BaseAgent
from utils.logger import logger


_SYSTEM_PROMPT = """You are a query analysis expert for automotive standards documents (AIS — Automotive Industry Standards published by ARAI, India).

Your task: Analyze the user's question and decide if it needs to be broken into simpler sub-queries for better retrieval from a technical document corpus.

Rules:
1. If the question is SIMPLE (single fact, single clause, single document): return it as-is.
2. If the question is COMPLEX (multi-hop, comparative, involves multiple standards/clauses/vehicle categories): decompose it into 2-4 focused atomic sub-queries.
3. Each sub-query should be independently retrievable from a vector database.
4. Do NOT answer the question — only decompose it.

ALWAYS respond with valid JSON only. No explanation. Format:
{
  "is_complex": true,
  "original_query": "...",
  "sub_queries": ["sub-query 1", "sub-query 2"]
}
"""


class QueryDecomposerAgent(BaseAgent):
    name = "QueryDecomposerAgent"
    description = "Decomposes complex multi-hop queries into atomic sub-queries"

    def run(self, query: str, conversation_context: str = "") -> dict[str, Any]:
        logger.info(f"[{self.name}] Analyzing query: {query[:80]}...")

        resolved_query = query
        if conversation_context and any(
            ref in query.lower()
            for ref in ["it", "that", "this", "the standard", "the clause"]
        ):
            resolved_query = self._resolve_references(query, conversation_context)

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Conversation history (for context):\n{conversation_context}\n\n"
                    f"User Query: {resolved_query}"
                )
            ),
        ]

        try:
            raw = self._invoke(messages)
            raw = re.sub(r"```json\s*|\s*```", "", raw).strip()

            # Extract JSON object from response
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                raw = match.group(0)

            result = json.loads(raw)
            if not result.get("sub_queries"):
                result["sub_queries"] = [resolved_query]
            result["resolved_query"] = resolved_query

            logger.info(
                f"[{self.name}] Complex: {result.get('is_complex', False)}, "
                f"Sub-queries: {len(result['sub_queries'])}"
            )
            return result

        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"[{self.name}] Parse failed, using original query. Error: {e}")
            return {
                "is_complex": False,
                "original_query": query,
                "resolved_query": resolved_query,
                "sub_queries": [resolved_query],
            }

    def _resolve_references(self, query: str, context: str) -> str:
        messages = [
            SystemMessage(
                content=(
                    "You are a coreference resolver. Given a conversation history and a "
                    "follow-up question, rewrite the question to be self-contained by "
                    "replacing all pronouns and references with their actual subjects. "
                    "Return ONLY the rewritten question, nothing else."
                )
            ),
            HumanMessage(
                content=f"Conversation:\n{context}\n\nQuestion: {query}\n\nRewritten question:"
            ),
        ]
        try:
            resolved = self._invoke(messages).strip()
            return resolved if resolved else query
        except Exception:
            return query