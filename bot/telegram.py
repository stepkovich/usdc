"""Telegram-уведомления: сделки, ошибки, дневные итоги.
Модуль не блокирует торговлю — отправка в фоне, ошибки глотаются.
Настройка через .env: TELEGRAM_TOKEN, TELEGRAM_CHAT_ID"""
import asyncio
import logging
import os

import aiohttp

log = logging.getLogger("telegram")

TOKEN = None
CHAT_ID = None
ENV = "demo"


def init(token: str, chat_id: str, env: str = "demo") -> None:
    global TOKEN, CHAT_ID, ENV
    TOKEN = token
    CHAT_ID = chat_id
    ENV = env.upper()
    log.info("telegram: токен и chat_id установлены, среда %s", ENV)


async def send(text: str) -> None:
    """Отправить сообщение. Фоновая задача — не блокирует торговлю."""
    if not TOKEN or not CHAT_ID:
        log.warning("telegram: TOKEN или CHAT_ID не установлены — пропускаю")
        return
    try:
        async with aiohttp.ClientSession() as s:
            async with s.post(
                f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                json={"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML"},
                timeout=aiohttp.ClientTimeout(
                    total=int(os.environ.get(
                        "TELEGRAM_TIMEOUT_S", "10"))),
            ) as r:
                res = await r.json()
                if not res.get("ok"):
                    log.warning("telegram send failed: %s", res)
                else:
                    log.info("telegram: отправлено (%d символов)", len(text))
    except Exception as e:
        log.warning("telegram send error: %s", e)


def fire(text: str) -> None:
    """Fire-and-forget: вызвать из sync/async контекста, не ждёт ответа.
    Префикс среды добавляется автоматически к КАЖДОМУ сообщению."""
    text = f"[{ENV}] {text}"
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.ensure_future(send(text))
        else:
            loop.run_until_complete(send(text))
    except RuntimeError:
        pass


# --- Форматированные уведомления ---

