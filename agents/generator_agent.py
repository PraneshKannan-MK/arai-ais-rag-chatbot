"""
GeneratorAgent

Generates grounded, cited answers from retrieved context.
"""
from __future__ import annotations

from typing import Any

from langchain.schema import HumanMessage, SystemMessage

from agents.base_agent import BaseAgent
from utils.logger import logger


_SYSTEM_PROMPT = """You are an expert assistant for Indian Automotive Industry Standards (AIS), published by ARAI (Automotive Research Association of India).

Your task: Answer the user's question using ONLY the provided context from AIS documents.

CRITICAL RULES:
1. Base your answer EXCLUSIVELY on the provided context. Never use prior knowledge.
2. If the context does not contain enough information, say: "The provided documents do not contain sufficient information to answer this question."
3. Always cite the source (AIS code, page number, clause) for every factual claim.
4. When quoting numerical values (limits, dimensions, tolerances) be EXACT.
5. For technical tables, present them in a clear structured format.
6. Think step-by-step before answering complex questions.

FORMAT:
- Start with a direct, concise answer (1-3 sentences).
- Then provide detailed explanation with citations if needed.
- End with: "Sources: [list of AIS codes/clauses used]"
"""


class GeneratorAgent(BaseAgent):
    name = "GeneratorAgent"
    description = "Generates grounded answers from retrieved context using local LLM"

    def run(
        self,
        query: str,
        context: str,
        sources: list[str],
        conversation_history: str = "",
    ) -> dict[str, Any]:
        logger.info(f"[{self.name}] Generating answer for: {query[:80]}...")

        if not context.strip():
            return {
                "answer": (
                    "I could not find relevant information in the AIS document corpus "
                    "for your query. Please check if the relevant AIS standard has been "
                    "loaded, or refer to https://www.araiindia.com/downloads/ais-downloads"
                ),
                "sources_used": [],
                "is_grounded": False,
                "flagged_insufficient": True,
            }

        user_content = (
            f"Context from AIS Documents:\n{context}\n\n"
            f"---\n"
            f"Conversation History:\n{conversation_history if conversation_history else 'None'}\n\n"
            f"---\n"
            f"User Question: {query}\n\n"
            f"Please answer the question based strictly on the context above. "
            f"Think step by step."
        )

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]

        try:
            answer = self._invoke(messages)
            flagged = "do not contain sufficient information" in answer.lower()

            logger.info(
                f"[{self.name}] Answer generated "
                f"({'insufficient' if flagged else 'grounded'}), len={len(answer)}"
            )
            return {
                "answer": answer,
                "sources_used": sources,
                "is_grounded": not flagged,
                "flagged_insufficient": flagged,
            }

        except Exception as e:
            logger.error(f"[{self.name}] Generation failed: {e}")
            return {
                "answer": f"Generation error: {str(e)}",
                "sources_used": [],
                "is_grounded": False,
                "flagged_insufficient": True,
            }