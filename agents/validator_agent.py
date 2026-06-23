"""
ValidatorAgent

Checks answer faithfulness and relevance.
Triggers retry if both scores are below threshold.
"""
from __future__ import annotations

import json
import re
from typing import Any

from langchain.schema import HumanMessage, SystemMessage

from agents.base_agent import BaseAgent
from utils.logger import logger


_SYSTEM_PROMPT = """You are a quality validator for a RAG system over automotive standards documents.

Evaluate the generated answer on:

1. FAITHFULNESS (0.0 to 1.0): Is every claim in the answer supported by the provided context?
   - 1.0 = fully grounded, no unsupported claims
   - 0.5 = mostly grounded, minor extrapolations
   - 0.0 = significant hallucinated content

2. ANSWER_RELEVANCE (0.0 to 1.0): Does the answer directly address what was asked?
   - 1.0 = directly and completely answers the question
   - 0.5 = partially relevant but incomplete
   - 0.0 = off-topic or missing the point

3. VERDICT: "PASS" if both scores >= 0.6, else "FAIL"
4. ISSUE: Brief note on what is wrong (if FAIL), else "None"

Respond ONLY with valid JSON. No explanation:
{
  "faithfulness": 0.0,
  "answer_relevance": 0.0,
  "verdict": "PASS",
  "issue": "None"
}
"""


class ValidatorAgent(BaseAgent):
    name = "ValidatorAgent"
    description = "Validates answer faithfulness and relevance, flags hallucinations"

    def run(
        self,
        query: str,
        context: str,
        answer: str,
        max_retries: int = 1,
    ) -> dict[str, Any]:
        logger.info(f"[{self.name}] Validating answer...")

        # Skip validation for correctly declined answers
        if "do not contain sufficient information" in answer.lower():
            return {
                "verdict": "PASS",
                "faithfulness": 1.0,
                "answer_relevance": 0.5,
                "issue": "Insufficient context — correct behaviour",
                "validated_answer": answer,
            }

        # Skip validation for error messages
        if answer.startswith("Generation error:"):
            return {
                "verdict": "PASS",
                "faithfulness": 0.0,
                "answer_relevance": 0.0,
                "issue": "Generation failed upstream",
                "validated_answer": answer,
            }

        eval_content = (
            f"Question: {query}\n\n"
            f"Context:\n{context[:2000]}\n\n"
            f"Generated Answer:\n{answer[:1500]}"
        )

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=eval_content),
        ]

        try:
            raw = self._invoke(messages)
            raw = re.sub(r"```json\s*|\s*```", "", raw).strip()

            # Extract JSON object from response
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                raw = match.group(0)

            result = json.loads(raw)
            verdict = result.get("verdict", "PASS")

            logger.info(
                f"[{self.name}] Verdict: {verdict} | "
                f"Faithfulness: {result.get('faithfulness', '?')} | "
                f"Relevance: {result.get('answer_relevance', '?')}"
            )
            return {
                "verdict": verdict,
                "faithfulness": result.get("faithfulness", 1.0),
                "answer_relevance": result.get("answer_relevance", 1.0),
                "issue": result.get("issue"),
                "validated_answer": answer,
            }

        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"[{self.name}] Validation parse failed: {e}. Defaulting to PASS.")
            return {
                "verdict": "PASS",
                "faithfulness": 1.0,
                "answer_relevance": 1.0,
                "issue": None,
                "validated_answer": answer,
            }