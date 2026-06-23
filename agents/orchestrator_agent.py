"""
OrchestratorAgent — The brain of the multi-agent system.

Implements the full workflow as a LangGraph StateGraph:

  User Query
       │
       ▼
  QueryDecomposerAgent  ──► [sub_queries]
       │
       ▼
  RetrieverAgent ──────────► [chunks, context, sources]
       │
       ▼
  GeneratorAgent ──────────► [answer]
       │
       ▼
  ValidatorAgent ──────────► [verdict]
       │
    PASS / FAIL
       │         └──► (FAIL) retry loop → RetrieverAgent (with feedback)
       ▼
  Return Response

State: Typed TypedDict passed between nodes.
"""

from __future__ import annotations

import re
import time
from typing import Any, TypedDict, Optional

from langgraph.graph import StateGraph, END

from agents.query_decomposer import QueryDecomposerAgent
from agents.retriever_agent import RetrieverAgent
from agents.generator_agent import GeneratorAgent
from agents.validator_agent import ValidatorAgent
from memory.memory_manager import get_session_memory, get_long_term_memory
from utils.logger import logger
from utils.config_loader import CONFIG

# ── AIS code regex for hinting RetrieverAgent ────────────────────────────────
_AIS_RE = re.compile(r"\b(AIS[-\s]?\d{3})\b", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"\b(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\b")


class WorkflowState(TypedDict):
    session_id: str
    original_query: str
    resolved_query: str
    sub_queries: list[str]
    is_complex: bool
    ais_code_hint: Optional[str]
    clause_hint: Optional[str]
    chunks: list[dict]
    context: str
    sources: list[str]
    answer: str
    faithfulness: float
    answer_relevance: float
    verdict: str
    retry_count: int
    final_answer: str
    latency_ms: float
    error: Optional[str]


class OrchestratorAgent:
    """
    Orchestrates the full multi-agent RAG pipeline using LangGraph.
    """

    def __init__(self):
        logger.info("Initializing OrchestratorAgent with LangGraph workflow")
        self._decomposer = QueryDecomposerAgent()
        self._retriever = RetrieverAgent()
        self._generator = GeneratorAgent()
        self._validator = ValidatorAgent()
        self._ltm = get_long_term_memory()
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        """Build LangGraph StateGraph for the pipeline."""
        workflow = StateGraph(WorkflowState)

        # ── Register nodes ────────────────────────────────────────────────
        workflow.add_node("decompose", self._node_decompose)
        workflow.add_node("retrieve", self._node_retrieve)
        workflow.add_node("generate", self._node_generate)
        workflow.add_node("validate", self._node_validate)
        workflow.add_node("finalize", self._node_finalize)

        # ── Define edges ──────────────────────────────────────────────────
        workflow.set_entry_point("decompose")
        workflow.add_edge("decompose", "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "validate")

        # Conditional: PASS → finalize, FAIL + retries left → retrieve again
        workflow.add_conditional_edges(
            "validate",
            self._route_after_validation,
            {
                "finalize": "finalize",
                "retry": "retrieve",
            },
        )
        workflow.add_edge("finalize", END)

        return workflow.compile()

    # ── Node implementations ─────────────────────────────────────────────────

    def _node_decompose(self, state: WorkflowState) -> dict:
        """Node 1: Decompose query into sub-queries."""
        session_memory = get_session_memory(state["session_id"])
        conv_context = session_memory.get_context_string()

        result = self._decomposer.run(
            query=state["original_query"],
            conversation_context=conv_context,
        )

        # Extract AIS code and clause hints from resolved query
        resolved = result.get("resolved_query", state["original_query"])
        ais_match = _AIS_RE.search(resolved)
        clause_match = _CLAUSE_RE.search(resolved)

        return {
            "resolved_query": resolved,
            "sub_queries": result["sub_queries"],
            "is_complex": result["is_complex"],
            "ais_code_hint": ais_match.group(1).upper() if ais_match else None,
            "clause_hint": clause_match.group(1) if clause_match else None,
        }

    def _node_retrieve(self, state: WorkflowState) -> dict:
        """Node 2: Retrieve relevant chunks."""
        result = self._retriever.run(
            sub_queries=state["sub_queries"],
            ais_code_hint=state.get("ais_code_hint"),
            clause_hint=state.get("clause_hint"),
        )
        return {
            "chunks": result["chunks"],
            "context": result["context"],
            "sources": result["sources"],
        }

    def _node_generate(self, state: WorkflowState) -> dict:
        """Node 3: Generate answer from context."""
        session_memory = get_session_memory(state["session_id"])
        conv_history = session_memory.get_context_string()

        result = self._generator.run(
            query=state["resolved_query"],
            context=state["context"],
            sources=state["sources"],
            conversation_history=conv_history,
        )
        return {
            "answer": result["answer"],
        }

    def _node_validate(self, state: WorkflowState) -> dict:
        """Node 4: Validate answer quality."""
        result = self._validator.run(
            query=state["resolved_query"],
            context=state["context"],
            answer=state["answer"],
        )
        return {
            "verdict": result["verdict"],
            "faithfulness": result["faithfulness"],
            "answer_relevance": result["answer_relevance"],
        }

    def _node_finalize(self, state: WorkflowState) -> dict:
        """Node 5: Finalise response, update memory, log."""
        final_answer = state["answer"]

        # Update short-term memory
        session_memory = get_session_memory(state["session_id"])
        session_memory.add_turn(
            human_msg=state["original_query"],
            ai_msg=final_answer,
        )

        # Cache in long-term memory
        self._ltm.cache_answer(
            query=state["original_query"],
            answer=final_answer,
            sources=state["sources"],
        )

        return {"final_answer": final_answer}

    def _route_after_validation(self, state: WorkflowState) -> str:
        """Route: PASS → finalize; FAIL + retries → retry retrieve."""
        if state["verdict"] == "PASS":
            return "finalize"
        if state.get("retry_count", 0) < 1:  # max 1 retry
            logger.warning(
                f"[Orchestrator] Validation FAILED. Retrying. "
                f"F={state['faithfulness']:.2f} R={state['answer_relevance']:.2f}"
            )
            return "retry"
        logger.warning("[Orchestrator] Validation failed after retry. Returning best effort.")
        return "finalize"

    # ── Public API ───────────────────────────────────────────────────────────

    def chat(self, query: str, session_id: str = "default") -> dict[str, Any]:
        """
        Main entry point. Runs the full pipeline for a user query.

        Args:
            query: User's natural language question.
            session_id: Unique session identifier for memory isolation.

        Returns:
            {
                "answer": str,
                "sources": list[str],
                "faithfulness": float,
                "answer_relevance": float,
                "latency_ms": float,
                "sub_queries": list[str],
            }
        """
        start = time.time()
        logger.info(f"[Orchestrator] Processing query: {query[:80]}...")

        # ── Check long-term cache first ───────────────────────────────────
        cached = self._ltm.get_cached_answer(query)
        if cached:
            logger.info("[Orchestrator] Cache hit — returning cached answer")
            return {
                "answer": cached["answer"],
                "sources": cached["sources"],
                "faithfulness": 1.0,
                "answer_relevance": 1.0,
                "latency_ms": (time.time() - start) * 1000,
                "sub_queries": [query],
                "from_cache": True,
            }

        # ── Run LangGraph pipeline ────────────────────────────────────────
        initial_state: WorkflowState = {
            "session_id": session_id,
            "original_query": query,
            "resolved_query": query,
            "sub_queries": [query],
            "is_complex": False,
            "ais_code_hint": None,
            "clause_hint": None,
            "chunks": [],
            "context": "",
            "sources": [],
            "answer": "",
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "verdict": "",
            "retry_count": 0,
            "final_answer": "",
            "latency_ms": 0.0,
            "error": None,
        }

        try:
            final_state = self._graph.invoke(initial_state)
        except Exception as e:
            logger.error(f"[Orchestrator] Pipeline error: {e}")
            return {
                "answer": f"System error: {str(e)}. Please try again.",
                "sources": [],
                "faithfulness": 0.0,
                "answer_relevance": 0.0,
                "latency_ms": (time.time() - start) * 1000,
                "sub_queries": [query],
                "error": str(e),
            }

        latency = (time.time() - start) * 1000
        self._ltm.log_interaction(
            session_id=session_id,
            query=query,
            answer=final_state.get("final_answer", ""),
            latency_ms=latency,
            sources=final_state.get("sources", []),
        )

        logger.info(f"[Orchestrator] Done in {latency:.0f}ms")
        return {
            "answer": final_state.get("final_answer", final_state.get("answer", "")),
            "sources": final_state.get("sources", []),
            "faithfulness": final_state.get("faithfulness", 0.0),
            "answer_relevance": final_state.get("answer_relevance", 0.0),
            "latency_ms": latency,
            "sub_queries": final_state.get("sub_queries", [query]),
            "is_complex": final_state.get("is_complex", False),
        }
