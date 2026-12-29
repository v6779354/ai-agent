"""Telegram-интерфейс агента на pyTelegramBotAPI (telebot)."""

from __future__ import annotations

import sys
import time
from collections import defaultdict
from threading import Lock, Thread

import telebot
from telebot.types import Message

from agent import MemoryBook, ask_agent, build_agent, load_settings
from logger import LOG_FILE, clip, get_logger, setup_logging
from reminders import pop_due_reminders
from runtime import pop_pending_photos, reset_chat_context, set_chat_context

setup_logging()
logger = get_logger("telegram")

TELEGRAM_LIMIT = 4000
HELP_TEXT = (
    "Я AI-агент. Могу искать информацию, узнавать погоду, курсы криптовалют и обычных валют, "
    "делать QR-коды, ставить напоминания, считать выражения, работать с файлами и безопасными командами.\n\n"
    "Команды:\n"
    "/start — начать\n"
    "/help — справка\n"
    "/memory — резюме диалога\n"
    "/clear — очистить память этого чата\n\n"
    "Примеры:\n"
    "Какая погода в Москве?\n"
    "Сколько стоит Bitcoin в рублях?\n"
    "Курс евро к рублю\n"
    "Сделай QR для https://example.com\n"
    "Напомни через 10 минут проверить почту\n"
    "Посчитай (12.5 * 3) ** 2 + sqrt(16)"
)

_chat_locks: dict[str, Lock] = defaultdict(Lock)


def split_text(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    text = (text or "").strip() or "Пустой ответ."
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    rest = text
    while rest:
        if len(rest) <= limit:
            chunks.append(rest)
            break
        cut = rest.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    return chunks


def send_long(bot: telebot.TeleBot, chat_id: int, text: str, reply_to: int | None = None) -> None:
    parts = split_text(text)
    logger.info("Telegram: отправка ответа chat_id=%s частей=%s", chat_id, len(parts))
    for index, part in enumerate(parts):
        if index == 0 and reply_to is not None:
            bot.send_message(chat_id, part, reply_to_message_id=reply_to)
        else:
            bot.send_message(chat_id, part)


def create_bot() -> telebot.TeleBot:
    settings = load_settings()
    logger.info("Telegram: создаю TeleBot")
    bot = telebot.TeleBot(settings["telegram_token"], parse_mode=None, threaded=True)
    agent = build_agent()
    memory_book = MemoryBook()

    @bot.message_handler(commands=["start", "help"])
    def handle_start(message: Message) -> None:
        logger.info(
            "Telegram: команда /%s chat_id=%s user_id=%s",
            (message.text or "").split()[0].lstrip("/"),
            message.chat.id,
            getattr(message.from_user, "id", None),
        )
        bot.reply_to(message, HELP_TEXT)

    @bot.message_handler(commands=["memory"])
    def handle_memory(message: Message) -> None:
        logger.info("Telegram: команда /memory chat_id=%s", message.chat.id)
        memory = memory_book.for_chat(message.chat.id)
        summary = (memory.data.get("summary") or "").strip() or "Память этого чата пока пуста."
        send_long(bot, message.chat.id, summary, reply_to=message.message_id)

    @bot.message_handler(commands=["clear"])
    def handle_clear(message: Message) -> None:
        logger.info("Telegram: команда /clear chat_id=%s", message.chat.id)
        memory_book.for_chat(message.chat.id).clear()
        bot.reply_to(message, "Память этого чата очищена.")

    @bot.message_handler(content_types=["text"])
    def handle_text(message: Message) -> None:
        user_text = (message.text or "").strip()
        chat_id = message.chat.id
        logger.info(
            "Telegram: входящее сообщение chat_id=%s text=%s",
            chat_id,
            clip(user_text, 300),
        )
        if not user_text:
            logger.debug("Telegram: пустой текст, пропускаю")
            return
        if user_text.startswith("/"):
            logger.info("Telegram: неизвестная команда %s", clip(user_text, 80))
            bot.reply_to(message, "Неизвестная команда. Напиши /help.")
            return

        lock = _chat_locks[str(chat_id)]
        if not lock.acquire(blocking=False):
            logger.warning("Telegram: чат %s уже обрабатывает запрос", chat_id)
            bot.reply_to(message, "Подожди, я ещё отвечаю на предыдущее сообщение.")
            return

        status = None
        tokens = set_chat_context(chat_id)
        try:
            bot.send_chat_action(chat_id, "typing")
            status = bot.reply_to(message, "Обрабатываю запрос...")
            memory = memory_book.for_chat(chat_id)
            answer = ask_agent(agent, memory, user_text)
            parts = split_text(answer)
            bot.edit_message_text(parts[0], chat_id, status.message_id)
            for extra in parts[1:]:
                bot.send_message(chat_id, extra)
            for photo_path in pop_pending_photos():
                logger.info("Telegram: отправка QR/фото %s chat_id=%s", photo_path, chat_id)
                with photo_path.open("rb") as photo:
                    bot.send_photo(chat_id, photo)
            logger.info("Telegram: ответ отправлен chat_id=%s", chat_id)
        except Exception as exc:
            logger.exception("Telegram: ошибка обработки chat_id=%s", chat_id)
            error_text = f"Ошибка агента: {exc}"
            try:
                if status is not None:
                    bot.edit_message_text(error_text, chat_id, status.message_id)
                else:
                    bot.reply_to(message, error_text)
            except Exception:
                logger.exception("Telegram: не удалось отправить сообщение об ошибке")
        finally:
            reset_chat_context(tokens)
            lock.release()

    @bot.message_handler(func=lambda message: True, content_types=["photo", "sticker", "voice", "audio", "video", "document"])
    def handle_unsupported(message: Message) -> None:
        logger.info(
            "Telegram: неподдерживаемый тип %s chat_id=%s",
            message.content_type,
            message.chat.id,
        )
        bot.reply_to(message, "Пока я понимаю только текстовые сообщения.")

    return bot


def start_reminder_worker(bot: telebot.TeleBot) -> None:
    def loop() -> None:
        logger.info("Напоминания: фоновый обработчик запущен")
        while True:
            try:
                for item in pop_due_reminders():
                    text = f"Напоминание: {item.get('text')}"
                    logger.info(
                        "Напоминания: отправка id=%s chat_id=%s",
                        item.get("id"),
                        item.get("chat_id"),
                    )
                    bot.send_message(int(item["chat_id"]), text)
            except Exception:
                logger.exception("Напоминания: ошибка фонового обработчика")
            time.sleep(5)

    Thread(target=loop, name="reminder-worker", daemon=True).start()


def main() -> int:
    logger.info("Telegram: запуск бота")
    print(f"Логи пишутся в {LOG_FILE}")
    try:
        bot = create_bot()
        me = bot.get_me()
        logger.info("Telegram: бот авторизован как @%s id=%s", me.username, me.id)
        print(f"Бот @{me.username} запущен. Напиши ему в Telegram.")
        start_reminder_worker(bot)
        bot.infinity_polling(skip_pending=True, timeout=20, long_polling_timeout=20)
    except KeyboardInterrupt:
        logger.info("Telegram: остановка по KeyboardInterrupt")
        print("\nБот остановлен.")
        return 0
    except Exception as exc:
        logger.exception("Telegram: бот не запустился")
        print(f"Не удалось запустить бота: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
