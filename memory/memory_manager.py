"""
Memory Manager — fixed deprecation warning by removing ConversationBufferWindowMemory.
Uses a plain Python rolling message list instead.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from utils.config_loader import CONFIG
from utils.logger import logger

try:
    import diskcache
    _DISKCACHE_AVAILABLE = True
except ImportError:
    _DISKCACHE_AVAILABLE = False
    logger.warning("diskcache not installed; long-term memory disabled.")


@dataclass
class Message:
    role: str    # "human" or "ai"
    content: str


class ShortTermMemory:
    """Rolling window conversation buffer — no LangChain dependency."""

    def __init__(self, session_id: str, max_turns: int = 10):
        self.session_id = session_id
        self.max_turns = max_turns
        self._messages: list[Message] = []

    def add_turn(self, human_msg: str, ai_msg: str) -> None:
        self._messages.append(Message(role="human", content=human_msg))
        self._messages.append(Message(role="ai", content=ai_msg))
        max_msgs = self.max_turns * 2
        if len(self._messages) > max_msgs:
            self._messages = self._messages[-max_msgs:]

    def get_history(self) -> list[dict]:
        return [{"role": m.role, "content": m.content} for m in self._messages]

    def get_context_string(self) -> str:
        if not self._messages:
            return ""
        lines = []
        for m in self._messages:
            prefix = "Human" if m.role == "human" else "Assistant"
            lines.append(f"{prefix}: {m.content}")
        return "\n".join(lines)

    def clear(self) -> None:
        self._messages = []


class LongTermMemory:
    """Persistent DiskCache store — QA cache, doc summaries, interaction log."""

    def __init__(self):
        if not _DISKCACHE_AVAILABLE:
            self._cache = None
            return
        cache_dir = Path(CONFIG["_root"]) / "data" / "long_term_memory"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._default_ttl = CONFIG["memory"]["long_term"]["ttl_days"] * 86400
        self._cache = diskcache.Cache(str(cache_dir))
        logger.info(f"Long-term memory initialised at: {cache_dir}")

    def _key(self, prefix: str, identifier: str) -> str:
        return f"{prefix}:{identifier}"

    def get_cached_answer(self, query: str) -> Optional[dict]:
        if not self._cache:
            return None
        q_hash = hashlib.md5(query.strip().lower().encode()).hexdigest()
        try:
            return self._cache.get(self._key("qa_cache", q_hash))
        except Exception:
            return None

    def cache_answer(self, query: str, answer: str, sources: list[str]) -> None:
        if not self._cache:
            return
        q_hash = hashlib.md5(query.strip().lower().encode()).hexdigest()
        try:
            self._cache.set(
                self._key("qa_cache", q_hash),
                {"answer": answer, "sources": sources, "timestamp": time.time()},
                expire=self._default_ttl,
            )
        except Exception:
            pass

    def get_doc_summary(self, ais_code: str) -> Optional[str]:
        if not self._cache:
            return None
        try:
            return self._cache.get(self._key("doc_summary", ais_code))
        except Exception:
            return None

    def store_doc_summary(self, ais_code: str, summary: str) -> None:
        if not self._cache:
            return
        try:
            self._cache.set(self._key("doc_summary", ais_code), summary, expire=None)
        except Exception:
            pass

    def log_interaction(
        self, session_id: str, query: str, answer: str,
        latency_ms: float, sources: list[str],
    ) -> None:
        if not self._cache:
            return
        key = self._key("interaction_log", f"{session_id}:{int(time.time())}")
        try:
            self._cache.set(
                key,
                {
                    "session_id": session_id, "query": query, "answer": answer,
                    "sources": sources, "latency_ms": latency_ms,
                    "timestamp": time.time(),
                },
                expire=self._default_ttl,
            )
        except Exception:
            pass

    def close(self) -> None:
        if self._cache:
            self._cache.close()


_SESSIONS: dict[str, ShortTermMemory] = {}
_LONG_TERM = LongTermMemory()


def get_session_memory(session_id: str) -> ShortTermMemory:
    if session_id not in _SESSIONS:
        _SESSIONS[session_id] = ShortTermMemory(
            session_id,
            max_turns=CONFIG["memory"]["short_term"]["max_messages"] // 2,
        )
    return _SESSIONS[session_id]


def get_long_term_memory() -> LongTermMemory:
    return _LONG_TERM