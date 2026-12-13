import logging
from datetime import UTC, datetime, timedelta

import pytest
import requests
from pydantic import SecretStr

from investiq.live.notify import (
    MAX_MESSAGE_CHARS,
    LogNotifier,
    TelegramNotifier,
    daily_summary,
    error_message,
    fills_message,
    halt_message,
    make_notifier,
    stale_heartbeat_message,
)
from investiq.live.types import AccountSnapshot, Position, SubmittedOrder
from investiq.settings import Settings

TOKEN = "123456:FAKE-token-not-real"
CHAT = "42"
NOW = datetime(2026, 3, 4, 15, 0, tzinfo=UTC)


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = {"ok": True} if payload is None else payload

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response = response or FakeResponse()
        self.error = error
        self.calls = []

    def post(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        if self.error is not None:
            raise self.error
        return self.response


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def notifier(session, **kwargs):
    return TelegramNotifier(TOKEN, CHAT, session=session, **kwargs)


def test_send_posts_url_payload_and_timeout():
    session = FakeSession()
    assert notifier(session, timeout=7.5).send("warning", "Halt", "daily loss") is True
    (call,) = session.calls
    assert call["url"] == f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    assert call["json"] == {"chat_id": CHAT, "text": "[WARNING] Halt\ndaily loss", "disable_web_page_preview": True}
    assert call["timeout"] == 7.5


def test_every_request_has_a_timeout():
    session = FakeSession()
    notifier(session).send("info", "a")
    assert session.calls[0]["timeout"] == 10.0


FAILURES = [
    pytest.param(
        FakeSession(error=requests.ConnectionError(f"Max retries exceeded with url: /bot{TOKEN}/sendMessage")),
        id="connection-error",
    ),
    pytest.param(FakeSession(FakeResponse(500, {"ok": False, "description": "boom"})), id="http-500"),
    pytest.param(FakeSession(FakeResponse(200, {"ok": False, "description": "chat not found"})), id="ok-false"),
    pytest.param(FakeSession(error=requests.Timeout(f"timed out: https://x/bot{TOKEN}/y")), id="timeout"),
    pytest.param(FakeSession(error=ValueError("bad json")), id="other-error"),
]


@pytest.mark.parametrize("session", FAILURES)
def test_failures_return_false_and_never_leak_the_token(session, caplog):
    caplog.set_level(logging.DEBUG)
    n = notifier(session)

    assert n.send("critical", "x") is False

    assert caplog.records, "a failure must be logged"
    assert TOKEN not in caplog.text
    assert all(TOKEN not in r.getMessage() for r in caplog.records)
    assert all(TOKEN not in str(r.args) and r.exc_info is None for r in caplog.records)
    assert TOKEN not in repr(n)
    assert TOKEN not in str(n)


def test_urllib3_debug_records_are_redacted(caplog):
    caplog.set_level(logging.DEBUG)
    notifier(FakeSession())
    logging.getLogger("urllib3.connectionpool").debug('https://api.telegram.org:443 "POST /bot%s/sendMessage"', TOKEN)
    assert TOKEN not in caplog.text
    assert "/bot***/sendMessage" in caplog.text


def test_long_message_is_truncated_to_the_telegram_limit():
    session = FakeSession()
    notifier(session).send("info", "t", "x" * 10_000)
    text = session.calls[0]["json"]["text"]
    assert len(text) == MAX_MESSAGE_CHARS
    assert text.endswith("[truncated]")


def test_message_at_the_limit_is_not_truncated():
    session = FakeSession()
    notifier(session).send("info", "t", "x" * (MAX_MESSAGE_CHARS - len("[INFO] t\n")))
    text = session.calls[0]["json"]["text"]
    assert len(text) == MAX_MESSAGE_CHARS
    assert "truncated" not in text


def test_rate_limit_sleeps_the_remaining_interval():
    clock = FakeClock()
    n = notifier(FakeSession(), min_interval=1.0, clock=clock, sleep=clock.sleep)
    n.send("info", "first")
    clock.now += 0.25
    n.send("info", "second")
    assert clock.slept == [pytest.approx(0.75)]
    clock.now += 5
    n.send("info", "third")
    assert clock.slept == [pytest.approx(0.75)]  # far enough apart: no wait


def test_make_notifier_needs_both_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    both = Settings(TELEGRAM_BOT_TOKEN=TOKEN, TELEGRAM_CHAT_ID=CHAT)
    assert isinstance(make_notifier(both), TelegramNotifier)
    assert isinstance(make_notifier(Settings(TELEGRAM_BOT_TOKEN=TOKEN)), LogNotifier)
    assert isinstance(make_notifier(Settings(TELEGRAM_CHAT_ID=CHAT)), LogNotifier)
    assert isinstance(make_notifier(Settings()), LogNotifier)
    assert isinstance(make_notifier(Settings(TELEGRAM_BOT_TOKEN="", TELEGRAM_CHAT_ID=CHAT)), LogNotifier)


def test_make_notifier_does_not_leak_the_secret_str():
    s = Settings.model_construct(telegram_bot_token=SecretStr(TOKEN), telegram_chat_id=CHAT)
    assert TOKEN not in repr(make_notifier(s))


def test_log_notifier_logs_and_returns_true(caplog):
    caplog.set_level(logging.INFO)
    assert LogNotifier().send("critical", "Halt", "why") is True
    assert "Halt" in caplog.text and "why" in caplog.text
    assert caplog.records[0].levelno == logging.CRITICAL


def test_constructor_rejects_empty_credentials_without_echoing_them():
    with pytest.raises(ValueError) as info:
        TelegramNotifier("", CHAT)
    assert CHAT not in str(info.value)


def order(**kw):
    base = dict(
        client_order_id="c1", broker_order_id="b1", symbol="AAPL", side="buy", status="filled",
        submitted_at=NOW, notional=100.0, filled_qty=0.5, filled_avg_price=200.0,
    )  # fmt: skip
    return SubmittedOrder(**{**base, **kw})


def test_fills_message():
    title, body = fills_message([order(), order(symbol="MSFT", side="sell", notional=None, qty=2, filled_qty=2)])
    assert title == "2 order(s) updated"
    assert body.splitlines() == [
        "BUY AAPL $100.00 [filled] filled 0.5 @ 200.00",
        "SELL MSFT 2 sh [filled] filled 2 @ 200.00",
    ]


def test_halt_and_error_messages():
    assert halt_message("daily loss 2%") == ("Trading halted", "daily loss 2%")
    assert error_message(RuntimeError("boom"), "submit AAPL") == ("Error: submit AAPL", "RuntimeError: boom")


def test_daily_summary():
    account = AccountSnapshot(
        timestamp=NOW, equity=10_100.0, cash=4_000.0, buying_power=4_000.0, last_equity=10_000.0,
        positions={"AAPL": Position("AAPL", 1.0, 100.0, 99.0)},
    )  # fmt: skip
    title, body = daily_summary(account, 10_000.0, 3)
    assert title == "Daily summary"
    assert "Equity 10,100.00 (start 10,000.00, +100.00, +1.00%)" in body
    assert "1 open position(s), 3 order(s) today" in body
    assert "n/a" in daily_summary(account, 0.0, 0)[1]


def test_stale_heartbeat_message():
    assert "125 min" in stale_heartbeat_message(timedelta(minutes=125))[1]
    assert stale_heartbeat_message(None)[0] == "Heartbeat missing"
