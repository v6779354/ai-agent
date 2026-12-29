"""Логика агента: LLM, выбор инструментов и контекстная память."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_openai import ChatOpenAI

from logger import LOG_FILE, clip, get_logger, setup_logging
from tools import get_tools

BASE_DIR = Path(__file__).resolve().parent
MEMORY_PATH = BASE_DIR / "memory.json"
MAX_HISTORY_MESSAGES = 20

setup_logging()
logger = get_logger("core")

SYSTEM_PROMPT = """Ты AI-агент в Telegram. Отвечай на языке пользователя.

Правила работы:
1. Сначала пойми задачу, затем выбери подходящий инструмент.
2. Если нужна свежая информация из интернета — web_search.
3. Если спрашивают погоду — get_weather. Если город не назван, уточни его.
4. Если спрашивают курс криптовалюты — crypto_price. Если не указаны монета или валюта, уточни.
5. Если спрашивают курс обычных валют EUR/USD/RUB — fiat_rate.
6. Если нужен QR-код — generate_qr.
7. Если нужно напоминание или расписание — add_reminder, list_reminders, cancel_reminder.
8. Если нужно посчитать выражение — calculator.
9. Если нужно вызвать публичный HTTP API — http_request.
10. Если нужно прочитать, записать или посмотреть файлы — read_file, write_file, list_files.
11. Если нужно действие в терминале — run_terminal_command.
12. Если данных не хватает, задай короткий уточняющий вопрос и не выдумывай факты.
13. Не выполняй опасные команды и не пытайся обойти ограничения инструментов.
14. В конце дай понятный структурированный ответ: что сделано, результат, важные детали.

У тебя есть краткое резюме прошлого диалога. Используй его как контекст, но опирайся на инструменты для фактов.
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _message_text(message: Any) -> str:
    text = getattr(message, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif hasattr(block, "text"):
                parts.append(str(block.text))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


class StepLoggingMiddleware(AgentMiddleware):
    """Пишет в лог каждый вызов модели и инструмента."""

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        messages = []
        if isinstance(state, dict):
            messages = state.get("messages") or []
        else:
            messages = getattr(state, "messages", []) or []
        logger.info("Шаг агента: старт, сообщений в стейте=%s", len(messages))
        return None

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        started = time.perf_counter()
        last_user = ""
        for message in reversed(request.messages or []):
            role = getattr(message, "type", None) or getattr(message, "role", "")
            if role in {"human", "user"}:
                last_user = _message_text(message)
                break
        logger.info(
            "Шаг модели: запрос, сообщений=%s, инструментов=%s, последний вопрос=%s",
            len(request.messages or []),
            len(request.tools or []),
            clip(last_user, 240),
        )
        try:
            response = handler(request)
        except Exception:
            logger.exception("Шаг модели: ошибка вызова LLM")
            raise

        elapsed = time.perf_counter() - started
        result_messages = getattr(response, "result", None) or []
        if not result_messages and hasattr(response, "content"):
            result_messages = [response]
        for message in result_messages:
            tool_calls = getattr(message, "tool_calls", None) or []
            if tool_calls:
                for call in tool_calls:
                    name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "?")
                    args = call.get("args") if isinstance(call, dict) else getattr(call, "args", {})
                    logger.info("Шаг модели: выбрано действие %s args=%s", name, clip(args, 300))
            else:
                logger.info("Шаг модели: текстовый ответ=%s", clip(_message_text(message), 300))
        logger.info("Шаг модели: завершён за %.2fс", elapsed)
        return response

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        tool_call = getattr(request, "tool_call", {}) or {}
        tool_name = None
        if getattr(request, "tool", None) is not None:
            tool_name = request.tool.name
        tool_name = tool_name or tool_call.get("name") or "unknown"
        args = tool_call.get("args") or {}
        logger.info("Шаг инструмента: старт %s args=%s", tool_name, clip(args, 300))
        started = time.perf_counter()
        try:
            result = handler(request)
        except Exception:
            logger.exception("Шаг инструмента: ошибка %s", tool_name)
            raise
        elapsed = time.perf_counter() - started
        content = getattr(result, "content", result)
        status = getattr(result, "status", "ok")
        logger.info(
            "Шаг инструмента: готово %s status=%s time=%.2fс result=%s",
            tool_name,
            status,
            elapsed,
            clip(content, 300),
        )
        return result

    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        logger.info("Шаг агента: обработка завершена")
        return None


def _empty_chat() -> dict[str, Any]:
    return {"updated_at": None, "summary": "", "messages": []}


class MemoryBook:
    """Общее хранилище memory.json с отдельной памятью на каждый Telegram-чат."""

    def __init__(self, path: Path = MEMORY_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()
        logger.info("Память: загрузка книги чатов из %s", self.path)
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            logger.warning("Память: файл не найден, создаю пустой %s", self.path)
            data = {"chats": {}}
            self._write(data)
            return data
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.exception("Память: файл повреждён, создаю пустую память")
            payload = {"chats": {}}

        if "chats" not in payload:
            legacy = {
                "updated_at": payload.get("updated_at"),
                "summary": payload.get("summary") or "",
                "messages": payload.get("messages") or [],
            }
            payload = {"chats": {"legacy": legacy} if legacy["messages"] else {}}
            logger.info("Память: старый формат перенесён в chats")

        payload.setdefault("chats", {})
        logger.info("Память: загружено чатов=%s", len(payload["chats"]))
        return payload

    def _write(self, data: dict[str, Any] | None = None) -> None:
        payload = data if data is not None else self.data
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.debug("Память: сохранено в %s", self.path)

    def for_chat(self, chat_id: int | str) -> "MemoryStore":
        return MemoryStore(self, str(chat_id))


class MemoryStore:
    """Память одного Telegram-чата."""

    def __init__(self, book: MemoryBook, chat_id: str) -> None:
        self.book = book
        self.chat_id = chat_id
        with self.book._lock:
            chats = self.book.data.setdefault("chats", {})
            if chat_id not in chats:
                chats[chat_id] = _empty_chat()
                self.book._write()
                logger.info("Память: создан новый чат %s", chat_id)
            else:
                logger.info(
                    "Память: чат %s, сообщений=%s, резюме=%s",
                    chat_id,
                    len(chats[chat_id].get("messages") or []),
                    "есть" if chats[chat_id].get("summary") else "пусто",
                )

    @property
    def data(self) -> dict[str, Any]:
        return self.book.data.setdefault("chats", {}).setdefault(self.chat_id, _empty_chat())

    def history_for_model(self) -> list[dict[str, str]]:
        with self.book._lock:
            chat = self.data
            messages = chat.get("messages") or []
            trimmed = messages[-MAX_HISTORY_MESSAGES:]
            history: list[dict[str, str]] = []
            summary = (chat.get("summary") or "").strip()
            if summary:
                history.append(
                    {
                        "role": "user",
                        "content": f"Краткое резюме предыдущего диалога:\n{summary}",
                    }
                )
                history.append(
                    {
                        "role": "assistant",
                        "content": "Принял контекст. Продолжаю с учётом резюме.",
                    }
                )
            for item in trimmed:
                role = item.get("role")
                content = item.get("content")
                if role in {"user", "assistant"} and isinstance(content, str):
                    history.append({"role": role, "content": content})
        logger.info(
            "Память: чат %s, в модель уйдёт %s сообщений (история=%s, резюме=%s)",
            self.chat_id,
            len(history),
            len(trimmed),
            "да" if summary else "нет",
        )
        logger.debug("Память: summary=%s", clip(summary, 400))
        return history

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        with self.book._lock:
            chat = self.data
            messages = chat.setdefault("messages", [])
            messages.append({"role": "user", "content": user_text, "ts": _now()})
            messages.append({"role": "assistant", "content": assistant_text, "ts": _now()})
            chat["messages"] = messages[-MAX_HISTORY_MESSAGES:]
            chat["summary"] = self._build_summary(chat["messages"])
            chat["updated_at"] = _now()
            self.book._write()
            total = len(chat["messages"])
            summary = chat["summary"]
        logger.info(
            "Память: чат %s сохранил ход диалога, всего сообщений=%s",
            self.chat_id,
            total,
        )
        logger.debug("Память: новое резюме=%s", clip(summary, 400))

    def _build_summary(self, messages: list[dict[str, Any]]) -> str:
        lines = []
        for item in messages[-8:]:
            role = "Пользователь" if item.get("role") == "user" else "Агент"
            content = str(item.get("content", "")).replace("\n", " ").strip()
            if len(content) > 180:
                content = content[:180] + "..."
            lines.append(f"{role}: {content}")
        summary = "\n".join(lines)
        logger.debug("Память: собрано резюме из %s последних реплик", min(8, len(messages)))
        return summary

    def clear(self) -> None:
        with self.book._lock:
            self.book.data.setdefault("chats", {})[self.chat_id] = _empty_chat()
            self.book.data["chats"][self.chat_id]["updated_at"] = _now()
            self.book._write()
        logger.info("Память: чат %s очищен", self.chat_id)


def load_settings() -> dict[str, str]:
    env_path = BASE_DIR / ".env"
    logger.info("Настройки: читаю %s", env_path)
    loaded = load_dotenv(env_path)
    logger.info("Настройки: .env загружен=%s", loaded)
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    telegram_token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    if not api_key or api_key in {"your_proxyapi_key_here", "changeme"}:
        logger.error("Настройки: OPENAI_API_KEY не задан или стоит заглушка")
        raise RuntimeError(
            "Не задан OPENAI_API_KEY. Укажи ключ ProxyAPI в файле agent/.env"
        )
    if not telegram_token or telegram_token in {"your_telegram_bot_token_here", "changeme"}:
        logger.error("Настройки: TELEGRAM_BOT_TOKEN не задан или стоит заглушка")
        raise RuntimeError(
            "Не задан TELEGRAM_BOT_TOKEN. Укажи токен бота в файле agent/.env"
        )
    settings = {
        "api_key": api_key,
        "telegram_token": telegram_token,
        "base_url": (os.getenv("OPENAI_BASE_URL") or "https://api.proxyapi.ru/v1").strip(),
        "model": (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip(),
    }
    logger.info(
        "Настройки: model=%s base_url=%s api_key=задан (%s символов) telegram_token=задан (%s символов)",
        settings["model"],
        settings["base_url"],
        len(api_key),
        len(telegram_token),
    )
    logger.info("Настройки: LOG_LEVEL=%s лог-файл=%s", os.getenv("LOG_LEVEL") or "INFO", LOG_FILE)
    return settings


def build_llm() -> ChatOpenAI:
    settings = load_settings()
    logger.info("LLM: создаю ChatOpenAI model=%s Chat Completions API", settings["model"])
    llm = ChatOpenAI(
        model=settings["model"],
        api_key=settings["api_key"],
        base_url=settings["base_url"],
        temperature=0.2,
        use_responses_api=False,
    )
    logger.info("LLM: клиент создан")
    return llm


def build_agent():
    logger.info("Агент: сборка")
    agent = create_agent(
        model=build_llm(),
        tools=get_tools(),
        system_prompt=SYSTEM_PROMPT,
        middleware=[StepLoggingMiddleware()],
    )
    logger.info("Агент: готов")
    return agent


def ask_agent(agent, memory: MemoryStore, user_text: str) -> str:
    logger.info("Диалог: новый запрос пользователя=%s", clip(user_text, 300))
    history = memory.history_for_model()
    history.append({"role": "user", "content": user_text})
    started = time.perf_counter()
    try:
        logger.info("Диалог: invoke агента, сообщений=%s", len(history))
        result = agent.invoke({"messages": history})
    except Exception:
        logger.exception("Диалог: агент упал во время invoke")
        raise
    elapsed = time.perf_counter() - started
    messages = result.get("messages") or []
    logger.info("Диалог: агент вернул %s сообщений за %.2fс", len(messages), elapsed)
    for index, message in enumerate(messages, start=1):
        role = getattr(message, "type", type(message).__name__)
        tool_calls = getattr(message, "tool_calls", None) or []
        logger.debug(
            "Диалог: message[%s] role=%s tool_calls=%s text=%s",
            index,
            role,
            clip(tool_calls, 300),
            clip(_message_text(message), 300),
        )
    if not messages:
        answer = "Агент не вернул ответ."
        logger.error("Диалог: пустой список сообщений")
    else:
        answer = _message_text(messages[-1]) or "Агент вернул пустой ответ."
        if answer == "Агент вернул пустой ответ.":
            logger.warning("Диалог: последнее сообщение пустое")
    logger.info("Диалог: итоговый ответ=%s", clip(answer, 300))
    memory.add_turn(user_text, answer)
    return answer
