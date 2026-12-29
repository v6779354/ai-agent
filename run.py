"""Запуск Telegram-бота из корня проекта: python run.py"""

from __future__ import annotations

import sys
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parent / "agent"
sys.path.insert(0, str(AGENT_DIR))

from bot import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
