# AI-агент в Telegram

Агент на Python, LangChain и OpenAI (через ProxyAPI). Общение идёт через Telegram-бота на `telebot`.

## Запуск

1. Создай бота у [@BotFather](https://t.me/BotFather) и получи токен.
2. Укажи ключи в `agent/.env`:

```
OPENAI_API_KEY=ваш_ключ_proxyapi
OPENAI_BASE_URL=https://api.proxyapi.ru/v1
OPENAI_MODEL=gpt-4o-mini
TELEGRAM_BOT_TOKEN=токен_бота
LOG_LEVEL=INFO
```

3. Установи зависимости и запусти бота:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

После запуска напиши боту в Telegram. Примеры:

- `Какая погода в Москве?`
- `Сколько стоит Bitcoin в рублях?`
- `Курс евро к рублю`
- `Сделай QR для https://example.com`
- `Напомни через 10 минут проверить почту`
- `Посчитай (12.5 * 3) ** 2 + sqrt(16)`

Команды: `/start`, `/help`, `/memory`, `/clear`.

Логи шагов пишутся в терминал и в файл `agent/logs/agent.log`. Для более подробного лога поставь `LOG_LEVEL=DEBUG`.
