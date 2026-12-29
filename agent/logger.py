"""Логирование всех шагов агента: консоль + файл."""

from __future__ import annotations

import json
import logging
import os
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "agent.log"

_SECRET_PATTERNS = (
    re.compile(r"(OPENAI_API_KEY\s*[=:]\s*)\S+", re.IGNORECASE),
    re.compile(r"(TELEGRAM_BOT_TOKEN\s*[=:]\s*)\S+", re.IGNORECASE),
    re.compile(r"(api[_-]?key\s*[=:]\s*)\S+", re.IGNORECASE),
    re.compile(r"(Bearer\s+)\S+", re.IGNORECASE),
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\d{8,}:[A-Za-z0-9_-]{30,}"),
)

_CONFIGURED = False


def clip(value: Any, limit: int = 500) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except TypeError:
            text = str(value)
    else:
        text = str(value)
    text = redact(text).replace("\n", "\\n")
    if len(text) <= limit:
        return text
    return text[:limit] + f"...[{len(text)} chars]"


def redact(text: str) -> str:
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            cleaned = pattern.sub(r"\1***", cleaned)
        else:
            cleaned = pattern.sub("***", cleaned)
    return cleaned


def setup_logging() -> logging.Logger:
    """Настроить логирование один раз за процесс."""
    global _CONFIGURED
    logger = logging.getLogger("agent")
    if _CONFIGURED:
        return logger

    load_dotenv(BASE_DIR / ".env")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    level_name = (os.getenv("LOG_LEVEL") or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=2_000_000,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console)
    logger.addHandler(file_handler)
    _CONFIGURED = True
    logger.debug("Логирование включено. Файл: %s", LOG_FILE)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    setup_logging()
    if not name or name == "agent":
        return logging.getLogger("agent")
    return logging.getLogger(f"agent.{name}")
