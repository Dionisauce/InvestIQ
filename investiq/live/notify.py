"""Alerts for the live engine: fills, halts, errors, daily summary and a stale heartbeat (task 3.6).

`send` on any notifier never raises, so a broken alert channel cannot stop the trading loop. The Telegram bot
token is part of the request URL, so it is redacted from every log line (ours and urllib3's), every message
and the `repr`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Literal, Protocol
from urllib.parse import quote

import requests

if TYPE_CHECKING:
    from investiq.live.types import AccountSnapshot, SubmittedOrder
    from investiq.settings import Settings

Level = Literal["info", "warning", "critical"]

log = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 4096  # Telegram's limit for one message
TRUNCATION_MARKER = "\n[truncated]"
_LOG_LEVELS = {"info": logging.INFO, "warning": logging.WARNING, "critical": logging.CRITICAL}


class Notifier(Protocol):
    def send(self, level: Level, title: str, body: str = "") -> bool: ...


class LogNotifier:
    """Writes alerts to the log only. Used when Telegram is not configured."""

    def send(self, level: Level, title: str, body: str = "") -> bool:
        log.log(_LOG_LEVELS[level], "alert [%s] %s%s", level, title, f"\n{body}" if body else "")
        return True


class _RedactFilter(logging.Filter):
    """Blanks the secrets in records of a third-party logger (urllib3 logs the request path at DEBUG)."""

    def __init__(self, secrets: tuple[str, ...]):
        super().__init__()
        self._secrets = secrets

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        for secret in self._secrets:
            message = message.replace(secret, "***")
        record.msg, record.args = message, None
        return True


class TelegramNotifier:
    def __init__(
        self,
        token: str,
        chat_id: str,
        *,
        session: requests.Session | None = None,
        timeout: float = 10.0,
        min_interval: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not token or not chat_id:
            raise ValueError("TelegramNotifier needs a token and a chat id")
        self._token = token
        self._secrets = (token, quote(token, safe=""))
        self._chat_id = chat_id
        self._session = session if session is not None else requests.Session()
        self._timeout = timeout
        self._min_interval = min_interval
        self._clock = clock
        self._sleep = sleep
        self._last_sent: float | None = None
        # requests/urllib3 log "POST /bot<token>/sendMessage" at DEBUG; keep the token out of those records.
        logging.getLogger("urllib3.connectionpool").addFilter(_RedactFilter(self._secrets))

    def __repr__(self) -> str:
        return f"TelegramNotifier(chat_id={self._chat_id!r}, timeout={self._timeout})"

    def _redact(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    def _wait_for_rate_limit(self) -> None:
        if self._last_sent is not None:
            wait = self._min_interval - (self._clock() - self._last_sent)
            if wait > 0:
                self._sleep(wait)
        self._last_sent = self._clock()

    def send(self, level: Level, title: str, body: str = "") -> bool:
        try:
            text = f"[{level.upper()}] {title}" + (f"\n{body}" if body else "")
            if len(text) > MAX_MESSAGE_CHARS:
                text = text[: MAX_MESSAGE_CHARS - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER
            self._wait_for_rate_limit()
            response = self._session.post(
                f"https://api.telegram.org/bot{self._token}/sendMessage",
                json={"chat_id": self._chat_id, "text": text, "disable_web_page_preview": True},
                timeout=self._timeout,
            )
            if not 200 <= response.status_code < 300:
                log.error("telegram send failed: HTTP %s", response.status_code)
                return False
            if response.json().get("ok") is not True:
                log.error("telegram send failed: ok=false")
                return False
            return True
        except Exception as exc:  # never raise into the trading loop; network errors carry the URL, so redact
            log.error("telegram send failed: %s: %s", type(exc).__name__, self._redact(str(exc)))
            return False


def make_notifier(settings: Settings) -> Notifier:
    """Telegram when both the bot token and the chat id are set (non-empty), else log only."""
    token = settings.telegram_bot_token.get_secret_value() if settings.telegram_bot_token else ""
    if token and settings.telegram_chat_id:
        return TelegramNotifier(token, settings.telegram_chat_id)
    return LogNotifier()


# Message builders: pure functions returning (title, body).


def fills_message(orders: Sequence[SubmittedOrder]) -> tuple[str, str]:
    lines = []
    for o in orders:
        size = f"${o.notional:,.2f}" if o.notional is not None else f"{o.qty:g} sh"
        price = f" @ {o.filled_avg_price:,.2f}" if o.filled_avg_price is not None else ""
        lines.append(f"{o.side.upper()} {o.symbol} {size} [{o.status}] filled {o.filled_qty:g}{price}")
    return f"{len(orders)} order(s) updated", "\n".join(lines)


def halt_message(reason: str) -> tuple[str, str]:
    return "Trading halted", reason


def error_message(exc: BaseException, context: str) -> tuple[str, str]:
    return f"Error: {context}", f"{type(exc).__name__}: {exc}"


def daily_summary(account: AccountSnapshot, start_equity: float, orders_count: int) -> tuple[str, str]:
    change = account.equity - start_equity
    pct = f"{change / start_equity:+.2%}" if start_equity else "n/a"
    body = (
        f"Equity {account.equity:,.2f} (start {start_equity:,.2f}, {change:+,.2f}, {pct})\n"
        f"Cash {account.cash:,.2f}, {len(account.positions)} open position(s), {orders_count} order(s) today"
    )
    return "Daily summary", body


def stale_heartbeat_message(age: timedelta | None) -> tuple[str, str]:
    if age is None:
        return "Heartbeat missing", "The trading loop has never written a heartbeat while the market is open."
    minutes = int(age.total_seconds() // 60)
    return "Heartbeat stale", f"Last heartbeat {minutes} min ago while the market is open."
