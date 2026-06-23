"""
FastAPI REST API for the ARAI AIS Multi-Agent RAG System.

Endpoints:
  POST /chat        — Main chatbot endpoint
  GET  /health      — Health check
  GET  /sessions    — List active sessions
  DELETE /sessions/{id} — Clear session memory

Run:
  uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.orchestrator_agent import OrchestratorAgent
from memory.memory_manager import get_session_memory, get_long_term_memory
from utils.logger import logger

app = FastAPI(
    title="ARAI AIS Multi-Agent RAG API",
    description="Chatbot for Automotive Industry Standards (AIS) published by ARAI",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-init orchestrator (heavy — load once)
_ORCHESTRATOR: Optional[OrchestratorAgent] = None


def get_orchestrator() -> OrchestratorAgent:
    global _ORCHESTRATOR
    if _ORCHESTRATOR is None:
        logger.info("Initializing OrchestratorAgent...")
        _ORCHESTRATOR = OrchestratorAgent()
    return _ORCHESTRATOR


# ── Request/Response Models ──────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000, description="User question")
    session_id: Optional[str] = Field(None, description="Session ID (auto-generated if not provided)")


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    session_id: str
    faithfulness: float
    answer_relevance: float
    latency_ms: float
    sub_queries: list[str]
    is_complex: bool
    from_cache: bool = False


class HealthResponse(BaseModel):
    status: str
    vectorstore_loaded: bool
    memory_ok: bool


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    try:
        ltm = get_long_term_memory()
        mem_ok = ltm._cache is not None
    except Exception:
        mem_ok = False

    return HealthResponse(
        status="ok",
        vectorstore_loaded=_ORCHESTRATOR is not None,
        memory_ok=mem_ok,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chatbot endpoint.

    Send a question about AIS standards and get a grounded, cited answer.
    Include a session_id to maintain conversation context across turns.
    """
    session_id = request.session_id or str(uuid.uuid4())
    orchestrator = get_orchestrator()

    try:
        result = orchestrator.chat(
            query=request.query,
            session_id=session_id,
        )
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(
        answer=result["answer"],
        sources=result.get("sources", []),
        session_id=session_id,
        faithfulness=result.get("faithfulness", 0.0),
        answer_relevance=result.get("answer_relevance", 0.0),
        latency_ms=result.get("latency_ms", 0.0),
        sub_queries=result.get("sub_queries", [request.query]),
        is_complex=result.get("is_complex", False),
        from_cache=result.get("from_cache", False),
    )


@app.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear conversation memory for a session."""
    memory = get_session_memory(session_id)
    memory.clear()
    return {"status": "cleared", "session_id": session_id}


@app.on_event("startup")
async def startup():
    """Pre-warm the orchestrator on startup."""
    logger.info("API startup — pre-loading orchestrator...")
    get_orchestrator()
    logger.info("API ready")
