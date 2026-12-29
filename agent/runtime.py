"""Контекст текущего Telegram-чата и вложения для ответа."""

from __future__ import annotations

from contextvars import ContextVar
from pathlib import Path

CURRENT_CHAT_ID: ContextVar[str | None] = ContextVar("current_chat_id", default=None)
PENDING_PHOTOS: ContextVar[list[Path] | None] = ContextVar("pending_photos", default=None)


def set_chat_context(chat_id: int | str) -> tuple[object, object]:
    chat_token = CURRENT_CHAT_ID.set(str(chat_id))
    photos_token = PENDING_PHOTOS.set([])
    return chat_token, photos_token


def reset_chat_context(tokens: tuple[object, object]) -> None:
    chat_token, photos_token = tokens
    CURRENT_CHAT_ID.reset(chat_token)
    PENDING_PHOTOS.reset(photos_token)


def get_chat_id() -> str | None:
    return CURRENT_CHAT_ID.get()


def add_pending_photo(path: Path) -> None:
    photos = PENDING_PHOTOS.get()
    if photos is not None:
        photos.append(path)


def pop_pending_photos() -> list[Path]:
    photos = PENDING_PHOTOS.get() or []
    PENDING_PHOTOS.set([])
    return list(photos)
