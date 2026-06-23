"""
Base agent — uses llama-cpp-python for pure CPU local inference.
Zero dependency on Ollama. No GPU. No API keys.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from langchain.schema import BaseMessage, SystemMessage, HumanMessage, AIMessage
from utils.config_loader import CONFIG
from utils.logger import logger


def build_llm(temperature: float | None = None):
    cfg = CONFIG["llm"]
    temp = temperature if temperature is not None else cfg["temperature"]

    model_path = os.getenv(
        "LOCAL_MODEL_PATH",
        cfg.get("model_path", "models/mistral.gguf")
    )

    root = Path(CONFIG["_root"])
    full_path = root / model_path if not Path(model_path).is_absolute() else Path(model_path)

    if not full_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {full_path}\n"
            f"Download a GGUF model and set LOCAL_MODEL_PATH in .env\n"
            f"Example:\n"
            f"  wget -O models/mistral.gguf https://huggingface.co/TheBloke/"
            f"Mistral-7B-Instruct-v0.2-GGUF/resolve/main/"
            f"mistral-7b-instruct-v0.2.Q4_K_M.gguf"
        )

    logger.info(f"LLM: llama-cpp-python | model={full_path.name} | CPU only")

    from langchain_community.llms import LlamaCpp

    return LlamaCpp(
        model_path=str(full_path),
        temperature=temp,
        max_tokens=cfg.get("max_tokens", 1024),
        n_ctx=4096,
        n_threads=os.cpu_count() or 4,
        n_gpu_layers=0,        # ZERO GPU — pure CPU always
        verbose=False,
        callbacks=[],
    )


def _messages_to_prompt(messages: list[BaseMessage]) -> str:
    """
    Convert LangChain messages to Mistral instruct format:
    <s>[INST] system + user [/INST]
    """
    parts = []
    system_content = ""

    for msg in messages:
        if isinstance(msg, SystemMessage):
            system_content = msg.content
        elif isinstance(msg, HumanMessage):
            if system_content:
                parts.append(
                    f"<s>[INST] {system_content}\n\n{msg.content} [/INST]"
                )
                system_content = ""
            else:
                parts.append(f"<s>[INST] {msg.content} [/INST]")
        elif isinstance(msg, AIMessage):
            parts.append(f"{msg.content}</s>")

    return "\n".join(parts)


def _safe_invoke(llm, prompt: str) -> str:
    """
    Universal invoke helper.
    LlamaCpp returns plain str.
    Chat models return object with .content.
    This handles both safely.
    """
    result = llm.invoke(prompt)
    if hasattr(result, "content"):
        return result.content.strip()
    return str(result).strip()


class BaseAgent(ABC):
    name: str = "BaseAgent"
    description: str = ""

    def __init__(self, temperature: float | None = None):
        self.llm = build_llm(temperature)
        logger.debug(f"Agent initialized: {self.name}")

    @abstractmethod
    def run(self, **kwargs) -> dict[str, Any]:
        ...

    def _invoke(self, messages: list[BaseMessage]) -> str:
        """
        Convert messages to prompt string, invoke LLM, return string.
        Handles LlamaCpp (str return) and chat models (.content return).
        """
        from tenacity import retry, stop_after_attempt, wait_fixed

        prompt = _messages_to_prompt(messages)

        @retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
        def _call():
            return _safe_invoke(self.llm, prompt)

        try:
            return _call()
        except Exception as e:
            logger.error(f"{self.name} LLM call failed: {e}")
            raise