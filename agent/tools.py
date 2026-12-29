"""Инструменты агента: поиск, HTTP, файлы, терминал, погода, криптовалюта, валюты, QR, напоминания, калькулятор."""

from __future__ import annotations

import ast
import ipaddress
import json
import math
import operator
import shlex
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from langchain.tools import tool

from logger import clip, get_logger
from reminders import add_reminder as store_reminder
from reminders import cancel_reminder as drop_reminder
from reminders import list_reminders as fetch_reminders
from runtime import add_pending_photo, get_chat_id

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR / "workspace"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

REQUEST_TIMEOUT = 20
MAX_HTTP_CHARS = 8000
MAX_FILE_CHARS = 20000
MAX_TERMINAL_CHARS = 8000

logger = get_logger("tools")

WEATHER_CODES = {
    0: "ясно",
    1: "преимущественно ясно",
    2: "переменная облачность",
    3: "пасмурно",
    45: "туман",
    48: "изморозь",
    51: "лёгкая морось",
    53: "морось",
    55: "сильная морось",
    56: "лёгкая ледяная морось",
    57: "сильная ледяная морось",
    61: "небольшой дождь",
    63: "дождь",
    65: "сильный дождь",
    66: "лёгкий ледяной дождь",
    67: "сильный ледяной дождь",
    71: "небольшой снег",
    73: "снег",
    75: "сильный снег",
    77: "снежные зёрна",
    80: "небольшой ливень",
    81: "ливень",
    82: "сильный ливень",
    85: "небольшой снегопад",
    86: "сильный снегопад",
    95: "гроза",
    96: "гроза с небольшим градом",
    99: "гроза с сильным градом",
}

ALLOWED_COMMANDS = {
    "ls",
    "pwd",
    "date",
    "whoami",
    "uname",
    "echo",
    "cat",
    "head",
    "tail",
    "wc",
    "df",
    "du",
}

BLOCKED_TOKENS = {
    "sudo",
    "rm",
    "mv",
    "chmod",
    "chown",
    "kill",
    "pkill",
    "dd",
    "mkfs",
    "shutdown",
    "reboot",
    "curl",
    "wget",
    "ssh",
    "scp",
    "nc",
    "ncat",
    "python",
    "python3",
    "bash",
    "sh",
    "zsh",
    "osascript",
}

COIN_ALIASES = {
    "btc": "bitcoin",
    "bitcoin": "bitcoin",
    "биткоин": "bitcoin",
    "биткойн": "bitcoin",
    "eth": "ethereum",
    "ethereum": "ethereum",
    "эфир": "ethereum",
    "эфириум": "ethereum",
    "sol": "solana",
    "solana": "solana",
    "ton": "the-open-network",
    "toncoin": "the-open-network",
    "usdt": "tether",
    "tether": "tether",
    "bnb": "binancecoin",
    "xrp": "ripple",
    "doge": "dogecoin",
    "dogecoin": "dogecoin",
}

CURRENCY_ALIASES = {
    "usd": "usd",
    "доллар": "usd",
    "доллары": "usd",
    "eur": "eur",
    "евро": "eur",
    "rub": "rub",
    "руб": "rub",
    "рубль": "rub",
    "рубли": "rub",
    "рублях": "rub",
}

FIAT_ALIASES = {
    "usd": "USD",
    "доллар": "USD",
    "доллара": "USD",
    "долларов": "USD",
    "доллары": "USD",
    "eur": "EUR",
    "евро": "EUR",
    "rub": "RUB",
    "rur": "RUB",
    "руб": "RUB",
    "рубль": "RUB",
    "рубля": "RUB",
    "рублей": "RUB",
    "рубли": "RUB",
    "рублях": "RUB",
}

_CALC_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_CALC_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_CALC_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
    "degrees": math.degrees,
    "radians": math.radians,
}
_CALC_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[обрезано, всего {len(text)} символов]"


def _safe_path(path: str) -> Path:
    raw = Path(path).expanduser()
    candidate = raw if raw.is_absolute() else (WORKSPACE_DIR / raw)
    resolved = candidate.resolve()
    workspace = WORKSPACE_DIR.resolve()
    logger.debug("Проверка пути: вход=%s resolved=%s", path, resolved)
    if resolved != workspace and workspace not in resolved.parents:
        raise ValueError(
            f"Доступ разрешён только внутри {workspace}. Получен путь: {resolved}"
        )
    return resolved


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    # 198.18.0.0/15 и 2001:2::/48 используются как benchmark/fake-ip у VPN,
    # поэтому их нельзя считать локальной сетью.
    if ip in ipaddress.ip_network("198.18.0.0/15") or ip in ipaddress.ip_network("2001:2::/48"):
        return False
    return bool(ip.is_loopback or ip.is_link_local or ip.is_private or ip.is_multicast)


def _is_private_host(hostname: str) -> bool:
    host = hostname.strip("[]").lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        logger.warning("Хост заблокирован как localhost: %s", host)
        return True
    try:
        literal = ipaddress.ip_address(host)
        blocked = _is_blocked_ip(literal)
        logger.debug("Проверка IP %s blocked=%s", host, blocked)
        return blocked
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        logger.warning("Не удалось разрешить хост %s: %s", host, exc)
        return False
    resolved = [ipaddress.ip_address(info[4][0]) for info in infos]
    blocked = bool(resolved) and all(_is_blocked_ip(ip) for ip in resolved)
    logger.debug("DNS %s -> %s blocked=%s", host, [str(ip) for ip in resolved], blocked)
    return blocked


def _validate_http_url(url: str) -> str:
    parsed = urlparse(url)
    logger.debug("Проверка URL: scheme=%s host=%s", parsed.scheme, parsed.hostname)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Разрешены только URL со схемой http или https.")
    if not parsed.hostname:
        raise ValueError("В URL нет хоста.")
    if _is_private_host(parsed.hostname):
        raise ValueError("Запросы к localhost и частным адресам запрещены.")
    return url


def _ddgs_client():
    try:
        from ddgs import DDGS

        logger.debug("Используется пакет ddgs")
        return DDGS
    except ImportError:
        from duckduckgo_search import DDGS

        logger.debug("Используется пакет duckduckgo_search")
        return DDGS


def _http_get(url: str, **kwargs: Any) -> requests.Response:
    started = time.perf_counter()
    logger.info("HTTP GET %s params=%s", url, clip(kwargs.get("params"), 300))
    response = requests.get(url, timeout=REQUEST_TIMEOUT, **kwargs)
    elapsed = time.perf_counter() - started
    logger.info(
        "HTTP GET ответ status=%s time=%.2fs bytes=%s",
        response.status_code,
        elapsed,
        len(response.content),
    )
    logger.debug("HTTP GET body=%s", clip(response.text, 800))
    return response


def get_crypto_price(coin: str, currency: str) -> float:
    """Вернуть текущую цену криптовалюты как число."""
    coin_id = COIN_ALIASES.get(coin.strip().lower(), coin.strip().lower())
    vs = CURRENCY_ALIASES.get(currency.strip().lower(), currency.strip().lower())
    logger.info("Курс крипты: coin=%s -> %s, currency=%s -> %s", coin, coin_id, currency, vs)
    response = _http_get(
        "https://api.coingecko.com/api/v3/simple/price",
        params={"ids": coin_id, "vs_currencies": vs},
        headers={"Accept": "application/json"},
    )
    response.raise_for_status()
    payload = response.json()
    logger.debug("CoinGecko payload=%s", clip(payload, 400))
    if coin_id not in payload or vs not in payload[coin_id]:
        raise ValueError(
            f"CoinGecko не вернул цену для coin={coin_id}, currency={vs}. Ответ: {payload}"
        )
    price = float(payload[coin_id][vs])
    logger.info("Курс получен: %s = %s %s", coin_id, price, vs)
    return price


def _geocode_city(city: str) -> dict[str, Any]:
    logger.info("Геокодинг города: %s", city)
    response = _http_get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "ru", "format": "json"},
    )
    response.raise_for_status()
    results = response.json().get("results") or []
    if not results:
        raise ValueError(f"Город не найден: {city}")
    place = results[0]
    logger.info(
        "Город найден: %s lat=%s lon=%s",
        place.get("name"),
        place.get("latitude"),
        place.get("longitude"),
    )
    return place


@tool
def web_search(query: str) -> str:
    """Искать актуальную информацию в интернете через DuckDuckGo.

    Используй, когда нужны новости, факты, документация или сведения,
    которых нет в других инструментах.
    """
    logger.info("Инструмент web_search: query=%s", clip(query, 200))
    query = query.strip()
    if not query:
        logger.warning("web_search: пустой запрос")
        return "Пустой поисковый запрос."
    try:
        DDGS = _ddgs_client()
        results = DDGS().text(query, max_results=5, backend="duckduckgo")
    except TypeError:
        logger.debug("DDGS.text не принял backend, повтор без него")
        DDGS = _ddgs_client()
        results = DDGS().text(query, max_results=5)
    except Exception as exc:
        logger.exception("Ошибка веб-поиска")
        return f"Ошибка веб-поиска: {exc}"

    if not results:
        logger.warning("web_search: результатов нет")
        return "Поиск не вернул результатов."

    lines = []
    for index, item in enumerate(results, start=1):
        title = item.get("title") or "без названия"
        href = item.get("href") or item.get("url") or ""
        body = item.get("body") or item.get("description") or ""
        lines.append(f"{index}. {title}\n{href}\n{body}")
    output = _clip("\n\n".join(lines), MAX_HTTP_CHARS)
    logger.info("web_search: найдено %s результатов", len(results))
    logger.debug("web_search output=%s", clip(output, 800))
    return output


@tool
def http_request(url: str, method: str = "GET", body: str = "") -> str:
    """Выполнить HTTP-запрос к публичному API через requests.

    method: GET или POST. body — JSON-строка для POST.
    Не используй для погоды и криптовалюты: для них есть отдельные инструменты.
    """
    logger.info("Инструмент http_request: method=%s url=%s", method, clip(url, 300))
    try:
        safe_url = _validate_http_url(url.strip())
        verb = method.strip().upper() or "GET"
        if verb not in {"GET", "POST"}:
            logger.warning("http_request: неподдерживаемый метод %s", verb)
            return "Поддерживаются только методы GET и POST."

        kwargs: dict[str, Any] = {
            "timeout": REQUEST_TIMEOUT,
            "headers": {"User-Agent": "local-ai-agent/1.0", "Accept": "application/json, text/plain, */*"},
        }
        started = time.perf_counter()
        if verb == "POST":
            if body.strip():
                try:
                    kwargs["json"] = json.loads(body)
                    logger.debug("http_request POST json=%s", clip(kwargs["json"], 400))
                except json.JSONDecodeError:
                    kwargs["data"] = body.encode("utf-8")
                    logger.debug("http_request POST raw body=%s", clip(body, 400))
            response = requests.post(safe_url, **kwargs)
        else:
            response = requests.get(safe_url, **kwargs)
        elapsed = time.perf_counter() - started
        logger.info(
            "http_request ответ status=%s time=%.2fs bytes=%s",
            response.status_code,
            elapsed,
            len(response.content),
        )

        content_type = response.headers.get("Content-Type", "")
        text = response.text
        output = _clip(
            f"status={response.status_code}\ncontent-type={content_type}\n\n{text}",
            MAX_HTTP_CHARS,
        )
        logger.debug("http_request output=%s", clip(output, 800))
        return output
    except Exception as exc:
        logger.exception("Ошибка HTTP-запроса")
        return f"Ошибка HTTP-запроса: {exc}"


@tool
def read_file(path: str) -> str:
    """Прочитать текстовый файл из рабочей папки агента workspace/."""
    logger.info("Инструмент read_file: path=%s", path)
    try:
        target = _safe_path(path)
        if not target.exists():
            logger.warning("read_file: файл не найден %s", target)
            return f"Файл не найден: {target}"
        if not target.is_file():
            logger.warning("read_file: это не файл %s", target)
            return f"Это не файл: {target}"
        content = _clip(target.read_text(encoding="utf-8"), MAX_FILE_CHARS)
        logger.info("read_file: прочитано %s символов из %s", len(content), target)
        logger.debug("read_file content=%s", clip(content, 400))
        return content
    except Exception as exc:
        logger.exception("Ошибка чтения файла")
        return f"Ошибка чтения файла: {exc}"


@tool
def write_file(path: str, content: str) -> str:
    """Записать текст в файл внутри рабочей папки агента workspace/."""
    logger.info("Инструмент write_file: path=%s chars=%s", path, len(content))
    try:
        target = _safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        message = f"Файл записан: {target} ({len(content)} символов)"
        logger.info(message)
        return message
    except Exception as exc:
        logger.exception("Ошибка записи файла")
        return f"Ошибка записи файла: {exc}"


@tool
def list_files(path: str = ".") -> str:
    """Показать список файлов в рабочей папке агента workspace/."""
    logger.info("Инструмент list_files: path=%s", path)
    try:
        target = _safe_path(path)
        if not target.exists():
            logger.warning("list_files: путь не найден %s", target)
            return f"Путь не найден: {target}"
        if target.is_file():
            logger.info("list_files: это файл %s", target)
            return str(target)
        entries = sorted(target.iterdir(), key=lambda item: item.name.lower())
        if not entries:
            logger.info("list_files: папка пуста %s", target)
            return "Папка пуста."
        lines = []
        for entry in entries:
            kind = "dir" if entry.is_dir() else "file"
            lines.append(f"{kind}\t{entry.name}")
        output = "\n".join(lines)
        logger.info("list_files: %s элементов в %s", len(entries), target)
        logger.debug("list_files output=%s", clip(output, 400))
        return output
    except Exception as exc:
        logger.exception("Ошибка списка файлов")
        return f"Ошибка списка файлов: {exc}"


@tool
def run_terminal_command(command: str) -> str:
    """Выполнить безопасную терминальную команду без оболочки.

    Разрешены: ls, pwd, date, whoami, uname, echo, cat, head, tail, wc, df, du.
    Команды выполняются внутри workspace/. Перенаправления, пайпы и sudo запрещены.
    """
    logger.info("Инструмент run_terminal_command: command=%s", clip(command, 200))
    try:
        raw = command.strip()
        if not raw:
            logger.warning("run_terminal_command: пустая команда")
            return "Пустая команда."
        if any(token in raw for token in ["|", ";", "&&", "||", ">", "<", "`", "$(", "\n"]):
            logger.warning("run_terminal_command: запрещённые операторы в %s", raw)
            return "Пайпы, перенаправления и составные команды запрещены."

        parts = shlex.split(raw)
        binary = Path(parts[0]).name
        if binary in BLOCKED_TOKENS or binary not in ALLOWED_COMMANDS:
            allowed = ", ".join(sorted(ALLOWED_COMMANDS))
            logger.warning("run_terminal_command: команда запрещена %s", binary)
            return f"Команда '{binary}' запрещена. Разрешены: {allowed}."

        safe_args = [binary]
        for arg in parts[1:]:
            if arg.startswith("-"):
                if binary in {"ls", "head", "tail", "wc", "df", "du", "uname", "date"}:
                    safe_args.append(arg)
                    continue
                logger.warning("run_terminal_command: флаг запрещён %s", arg)
                return f"Флаг {arg} для команды {binary} запрещён."
            if binary in {"cat", "head", "tail", "wc", "ls", "du"}:
                target = _safe_path(arg)
                safe_args.append(str(target))
            else:
                safe_args.append(arg)

        logger.debug("run_terminal_command exec=%s cwd=%s", safe_args, WORKSPACE_DIR)
        completed = subprocess.run(
            safe_args,
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        output = (completed.stdout or "") + (completed.stderr or "")
        if not output.strip():
            output = f"(команда завершилась с кодом {completed.returncode}, вывода нет)"
        logger.info(
            "run_terminal_command: code=%s stdout_len=%s stderr_len=%s",
            completed.returncode,
            len(completed.stdout or ""),
            len(completed.stderr or ""),
        )
        logger.debug("run_terminal_command output=%s", clip(output, 800))
        return _clip(output, MAX_TERMINAL_CHARS)
    except Exception as exc:
        logger.exception("Ошибка выполнения команды")
        return f"Ошибка выполнения команды: {exc}"


@tool
def get_weather(city: str) -> str:
    """Узнать текущую погоду в городе: температура, ветер и условия.

    Принимает название города, находит координаты через geocoding
    и запрашивает Open-Meteo.
    """
    logger.info("Инструмент get_weather: city=%s", city)
    city = city.strip()
    if not city:
        logger.warning("get_weather: город не указан")
        return "Укажи название города."
    try:
        place = _geocode_city(city)
        latitude = place["latitude"]
        longitude = place["longitude"]
        response = _http_get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current_weather": "true",
            },
        )
        response.raise_for_status()
        current = response.json().get("current_weather") or {}
        logger.debug("Open-Meteo current_weather=%s", clip(current, 400))
        code = int(current.get("weathercode", -1))
        conditions = WEATHER_CODES.get(code, f"код погоды {code}")
        location = ", ".join(
            part
            for part in [place.get("name"), place.get("admin1"), place.get("country")]
            if part
        )
        output = (
            f"Погода: {location}\n"
            f"Координаты: {latitude}, {longitude}\n"
            f"Температура: {current.get('temperature')} °C\n"
            f"Ветер: {current.get('windspeed')} км/ч, направление {current.get('winddirection')}°\n"
            f"Условия: {conditions}\n"
            f"Время наблюдения: {current.get('time')}"
        )
        logger.info("get_weather готово: %s, %s, %s°C", location, conditions, current.get("temperature"))
        return output
    except Exception as exc:
        logger.exception("Ошибка получения погоды")
        return f"Ошибка получения погоды: {exc}"


@tool
def crypto_price(coin: str, currency: str = "usd") -> str:
    """Узнать текущий курс криптовалюты через CoinGecko.

    coin: bitcoin, ethereum и другие id CoinGecko.
    currency: usd, eur, rub и другие коды валют.
    """
    logger.info("Инструмент crypto_price: coin=%s currency=%s", coin, currency)
    try:
        price = get_crypto_price(coin, currency)
        coin_id = COIN_ALIASES.get(coin.strip().lower(), coin.strip().lower())
        vs = CURRENCY_ALIASES.get(currency.strip().lower(), currency.strip().lower())
        output = f"{coin_id} = {price} {vs.upper()}"
        logger.info("crypto_price готово: %s", output)
        return output
    except Exception as exc:
        logger.exception("Ошибка получения курса")
        return f"Ошибка получения курса: {exc}"


def _fiat_code(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        raise ValueError("Не указан код валюты.")
    alias = FIAT_ALIASES.get(raw.lower())
    if alias:
        return alias
    code = raw.upper()
    if len(code) != 3 or not code.isalpha():
        raise ValueError(f"Непонятный код валюты: {value}")
    return code


def _eval_calc(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_calc(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _CALC_UNARY:
        return _CALC_UNARY[type(node.op)](_eval_calc(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _CALC_BINOPS:
        left = _eval_calc(node.left)
        right = _eval_calc(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Слишком большая степень.")
        return _CALC_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.Name) and node.id in _CALC_CONSTS:
        return _CALC_CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CALC_FUNCS:
        if node.keywords:
            raise ValueError("Именованные аргументы в калькуляторе запрещены.")
        args = [_eval_calc(arg) for arg in node.args]
        return _CALC_FUNCS[node.func.id](*args)
    raise ValueError("В выражении есть недопустимая конструкция.")


@tool
def fiat_rate(base: str = "USD", quote: str = "", amount: float = 1.0) -> str:
    """Узнать курс обычных валют: EUR, USD, RUB и другие ISO-коды.

    base — исходная валюта, quote — целевая. Если quote пустой,
    вернуть курсы к USD, EUR и RUB. amount — сумма для пересчёта.
    """
    logger.info("Инструмент fiat_rate: base=%s quote=%s amount=%s", base, quote, amount)
    try:
        base_code = _fiat_code(base)
        amount = float(amount)
        response = _http_get(f"https://open.er-api.com/v6/latest/{base_code}")
        response.raise_for_status()
        payload = response.json()
        if payload.get("result") != "success":
            raise ValueError(f"Сервис курсов вернул ошибку: {payload}")
        rates = payload.get("rates") or {}
        updated = payload.get("time_last_update_utc") or "неизвестно"
        targets = [_fiat_code(quote)] if quote.strip() else ["USD", "EUR", "RUB"]
        lines = [f"Курсы от {base_code}, сумма {amount:g}", f"Обновлено: {updated}"]
        for code in targets:
            if code not in rates:
                raise ValueError(f"Нет курса {base_code}/{code}")
            converted = amount * float(rates[code])
            lines.append(f"{amount:g} {base_code} = {converted:.4f} {code}")
        lines.append("Источник: ExchangeRate-API")
        output = "\n".join(lines)
        logger.info("fiat_rate готово: %s", clip(output, 300))
        return output
    except Exception as exc:
        logger.exception("Ошибка получения курса валют")
        return f"Ошибка получения курса валют: {exc}"


@tool
def generate_qr(text: str) -> str:
    """Сгенерировать QR-код по тексту или ссылке и сохранить PNG в workspace."""
    logger.info("Инструмент generate_qr: text=%s", clip(text, 200))
    payload = (text or "").strip()
    if not payload:
        return "Укажи текст или ссылку для QR-кода."
    if len(payload) > 1000:
        return "Текст для QR-кода слишком длинный, максимум 1000 символов."
    try:
        import qrcode

        image = qrcode.make(payload)
        filename = f"qr_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        path = WORKSPACE_DIR / filename
        image.save(path)
        add_pending_photo(path)
        logger.info("generate_qr: файл создан %s", path)
        return f"QR-код создан и будет отправлен в чат. Файл: {path.name}"
    except Exception as exc:
        logger.exception("Ошибка генерации QR-кода")
        return f"Ошибка генерации QR-кода: {exc}"


@tool
def add_reminder(text: str, when: str) -> str:
    """Создать напоминание в текущем Telegram-чате.

    when: через 10 минут, сегодня в 18:30, завтра в 09:00, 2026-12-30 12:00.
    """
    logger.info("Инструмент add_reminder: text=%s when=%s", clip(text, 200), when)
    chat_id = get_chat_id()
    if not chat_id:
        return "Напоминания доступны только из Telegram-чата."
    if not (text or "").strip():
        return "Укажи текст напоминания."
    try:
        item = store_reminder(chat_id, text, when)
        output = (
            f"Напоминание создано.\n"
            f"ID: {item['id']}\n"
            f"Когда: {item['remind_at']}\n"
            f"Текст: {item['text']}"
        )
        logger.info("add_reminder готово: %s", item["id"])
        return output
    except Exception as exc:
        logger.exception("Ошибка создания напоминания")
        return f"Ошибка создания напоминания: {exc}"


@tool
def list_reminders() -> str:
    """Показать активные напоминания текущего Telegram-чата."""
    logger.info("Инструмент list_reminders")
    chat_id = get_chat_id()
    if not chat_id:
        return "Напоминания доступны только из Telegram-чата."
    items = fetch_reminders(chat_id)
    if not items:
        return "Активных напоминаний нет."
    lines = ["Активные напоминания:"]
    for item in items:
        lines.append(f"{item['id']}: {item['remind_at']} — {item['text']}")
    return "\n".join(lines)


@tool
def cancel_reminder(reminder_id: str) -> str:
    """Отменить напоминание по ID из списка list_reminders."""
    logger.info("Инструмент cancel_reminder: id=%s", reminder_id)
    chat_id = get_chat_id()
    if not chat_id:
        return "Напоминания доступны только из Telegram-чата."
    try:
        item = drop_reminder(chat_id, reminder_id)
        return f"Напоминание {item['id']} отменено."
    except Exception as exc:
        logger.exception("Ошибка отмены напоминания")
        return f"Ошибка отмены напоминания: {exc}"


@tool
def calculator(expression: str) -> str:
    """Посчитать сложное математическое выражение.

    Поддерживаются +, -, *, /, **, скобки, pi, e,
    sqrt, sin, cos, tan, log, log10, exp, factorial, abs, round, min, max.
    Пример: (12.5 * 3) ** 2 + sqrt(16)
    """
    logger.info("Инструмент calculator: expression=%s", clip(expression, 200))
    raw = (expression or "").strip().replace("^", "**").replace(",", ".")
    if not raw:
        return "Укажи выражение для вычисления."
    if len(raw) > 200:
        return "Выражение слишком длинное."
    try:
        tree = ast.parse(raw, mode="eval")
        result = _eval_calc(tree)
        if isinstance(result, float) and result.is_integer():
            pretty = str(int(result))
        else:
            pretty = f"{result:.10g}"
        output = f"{raw} = {pretty}"
        logger.info("calculator готово: %s", output)
        return output
    except Exception as exc:
        logger.exception("Ошибка калькулятора")
        return f"Ошибка калькулятора: {exc}"


def get_tools():
    """Вернуть список инструментов для LangChain-агента."""
    tools = [
        web_search,
        http_request,
        read_file,
        write_file,
        list_files,
        run_terminal_command,
        get_weather,
        crypto_price,
        fiat_rate,
        generate_qr,
        add_reminder,
        list_reminders,
        cancel_reminder,
        calculator,
    ]
    logger.info("Подключены инструменты: %s", ", ".join(item.name for item in tools))
    return tools
