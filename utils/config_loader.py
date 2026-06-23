"""Central config loader — reads configs/config.yaml and exposes a typed dict."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

_ROOT = Path(__file__).parent.parent
_CONFIG_PATH = _ROOT / "configs" / "config.yaml"


def load_config() -> dict[str, Any]:
    with open(_CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
    # Inject env vars into llm block
    cfg["llm"]["groq_api_key"] = os.getenv("GROQ_API_KEY", "")
    cfg["llm"]["openai_api_key"] = os.getenv("OPENAI_API_KEY", "")
    cfg["_root"] = str(_ROOT)
    return cfg


CONFIG = load_config()
