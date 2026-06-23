"""Centralized logger using loguru."""
import sys
from pathlib import Path
from loguru import logger

from utils.config_loader import CONFIG

_log_file = Path(CONFIG["_root"]) / CONFIG["logging"]["log_file"]
_log_file.parent.mkdir(parents=True, exist_ok=True)

logger.remove()
logger.add(
    sys.stderr,
    level=CONFIG["logging"]["level"],
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>",
    colorize=True,
)
logger.add(
    str(_log_file),
    level="DEBUG",
    rotation="10 MB",
    retention="7 days",
    compression="gz",
)

__all__ = ["logger"]
