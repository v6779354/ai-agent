"""Хранение и разбор напоминаний."""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from logger import get_logger

BASE_DIR = Path(__file__).resolve().parent
REMINDERS_PATH = BASE_DIR / "reminders.json"
logger = get_logger("reminders")

_LOCK = threading.Lock()

_RELATIVE_RE = re.compile(
    r"(?:через|in)\s+(\d+)\s*"
    r"(минут[уы]?|минуты|мин|minutes?|mins?|час(?:а|ов)?|hours?|день|дня|дней|days?)",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"\b([01]?\d|2[0-3])[:.]([0-5]\d)\b")
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})\b")


def _now() -> datetime:
    return datetime.now().replace(second=0, microsecond=0)


def _empty() -> dict[str, Any]:
    return {"items": []}


def load_reminders() -> dict[str, Any]:
    if not REMINDERS_PATH.exists():
        data = _empty()
        save_reminders(data)
        return data
    try:
        payload = json.loads(REMINDERS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("Напоминания: файл повреждён, создаю пустой")
        payload = _empty()
    payload.setdefault("items", [])
    return payload


def save_reminders(data: dict[str, Any]) -> None:
    REMINDERS_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_when(when: str) -> datetime:
    raw = (when or "").strip().lower()
    if not raw:
        raise ValueError("Не указано время напоминания.")

    now = _now()
    relative = _RELATIVE_RE.search(raw)
    if relative:
        amount = int(relative.group(1))
        unit = relative.group(2)
        if unit.startswith(("мин", "min")):
            delta = timedelta(minutes=amount)
        elif unit.startswith(("час", "hour")):
            delta = timedelta(hours=amount)
        else:
            delta = timedelta(days=amount)
        target = now + delta
        logger.info("Напоминания: относительное время %s -> %s", when, target.isoformat(sep=" "))
        return target

    date_match = _DATE_RE.search(raw)
    time_match = _TIME_RE.search(raw)
    hour, minute = (now.hour, now.minute)
    if time_match:
        hour, minute = int(time_match.group(1)), int(time_match.group(2))

    if date_match:
        stamp = date_match.group(1)
        if "-" in stamp:
            year, month, day = map(int, stamp.split("-"))
        else:
            day, month, year = map(int, stamp.split("."))
        target = datetime(year, month, day, hour, minute)
    elif "послезавтра" in raw:
        target = (now + timedelta(days=2)).replace(hour=hour, minute=minute)
    elif "завтра" in raw or "tomorrow" in raw:
        target = (now + timedelta(days=1)).replace(hour=hour, minute=minute)
    elif time_match:
        target = now.replace(hour=hour, minute=minute)
        if target <= now:
            target += timedelta(days=1)
    else:
        for fmt in ("%Y-%m-%d %H:%M", "%d.%m.%Y %H:%M", "%Y-%m-%dT%H:%M"):
            try:
                target = datetime.strptime(when.strip(), fmt)
                break
            except ValueError:
                target = None
        if target is None:
            raise ValueError(
                "Не понял время. Примеры: через 10 минут, сегодня в 18:30, завтра в 09:00, 2026-12-30 12:00"
            )

    if target <= now:
        raise ValueError("Время напоминания уже прошло.")
    logger.info("Напоминания: время %s -> %s", when, target.isoformat(sep=" "))
    return target


def add_reminder(chat_id: str, text: str, when: str) -> dict[str, Any]:
    remind_at = parse_when(when)
    item = {
        "id": uuid.uuid4().hex[:8],
        "chat_id": str(chat_id),
        "text": text.strip(),
        "when": when.strip(),
        "remind_at": remind_at.isoformat(sep=" "),
        "status": "pending",
        "created_at": _now().isoformat(sep=" "),
    }
    with _LOCK:
        data = load_reminders()
        pending = [row for row in data["items"] if row.get("chat_id") == str(chat_id) and row.get("status") == "pending"]
        if len(pending) >= 20:
            raise ValueError("Слишком много активных напоминаний. Сначала отмени лишние.")
        data["items"].append(item)
        save_reminders(data)
    logger.info("Напоминания: создано id=%s chat_id=%s at=%s", item["id"], chat_id, item["remind_at"])
    return item


def list_reminders(chat_id: str) -> list[dict[str, Any]]:
    with _LOCK:
        data = load_reminders()
        items = [
            row
            for row in data["items"]
            if row.get("chat_id") == str(chat_id) and row.get("status") == "pending"
        ]
    items.sort(key=lambda row: row.get("remind_at") or "")
    logger.info("Напоминания: список chat_id=%s count=%s", chat_id, len(items))
    return items


def cancel_reminder(chat_id: str, reminder_id: str) -> dict[str, Any]:
    reminder_id = reminder_id.strip()
    with _LOCK:
        data = load_reminders()
        for row in data["items"]:
            if row.get("id") == reminder_id and row.get("chat_id") == str(chat_id):
                if row.get("status") != "pending":
                    raise ValueError("Это напоминание уже неактивно.")
                row["status"] = "cancelled"
                save_reminders(data)
                logger.info("Напоминания: отменено id=%s chat_id=%s", reminder_id, chat_id)
                return row
    raise ValueError(f"Напоминание {reminder_id} не найдено.")


def pop_due_reminders() -> list[dict[str, Any]]:
    now = _now()
    due: list[dict[str, Any]] = []
    with _LOCK:
        data = load_reminders()
        changed = False
        for row in data["items"]:
            if row.get("status") != "pending":
                continue
            try:
                remind_at = datetime.fromisoformat(row["remind_at"])
            except (KeyError, ValueError):
                logger.warning("Напоминания: пропускаю битую запись %s", row)
                continue
            if remind_at <= now:
                row["status"] = "sent"
                due.append(dict(row))
                changed = True
        if changed:
            save_reminders(data)
    if due:
        logger.info("Напоминания: к отправке %s шт.", len(due))
    return due
