"""`investiq trade` and `investiq live kill|resume|status`, with a fake broker, fake data and fake notifier.

Nothing here reaches the network: `_make_broker` and `_make_data` are replaced, and the refusal tests make them raise
AssertionError so a command that gets past its refusal fails loudly instead of trying to start.
"""

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from investiq.cli import app
from investiq.live import runtime
from investiq.live.engine import DECIDED
from investiq.live.errors import BrokerUnavailable
from investiq.live.fake_broker import FakeBroker
from investiq.live.fake_data import FakeDataSource
from investiq.live.heartbeat import Heartbeat
from investiq.live.store import LiveStore
from investiq.live.types import MarketClock, OrderIntent
from investiq.settings import Settings

runner = CliRunner()

ENV_VARS = [
    "TRADING_MODE",
    "APCA_API_KEY_ID",
    "APCA_API_SECRET_KEY",
    "API_KEY",
    "SECRET_KEY",
    "INVESTIQ_DATA_DIR",
    "RISK_MAX_POSITION_PCT",
    "RISK_MAX_GROSS_EXPOSURE_PCT",
    "RISK_MAX_ORDER_NOTIONAL",
    "RISK_MAX_ORDERS_PER_DAY",
    "RISK_MAX_DAILY_LOSS_PCT",
    "RISK_ALLOWED_SYMBOLS",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
]
RISK_ENV = {
    "RISK_MAX_POSITION_PCT": "60",
    "RISK_MAX_GROSS_EXPOSURE_PCT": "100",
    "RISK_MAX_ORDER_NOTIONAL": "100000",
    "RISK_MAX_ORDERS_PER_DAY": "20",
    "RISK_MAX_DAILY_LOSS_PCT": "5",
    "RISK_ALLOWED_SYMBOLS": "AAA, BBB",
}
KEYS = {"APCA_API_KEY_ID": "test-key-id-not-real", "APCA_API_SECRET_KEY": "test-secret-value-not-real"}


class Notes:
    def __init__(self):
        self.sent: list[tuple[str, str, str]] = []

    def send(self, level, title, body=""):
        self.sent.append((level, title, body))
        return True


class Probe:
    """Heartbeat/store/STOP locations of the isolated data dir."""

    def __init__(self, data_dir):
        self.store = data_dir / "live" / "investiq.sqlite"
        self.stop = data_dir / "live" / "STOP"
        self.heartbeat = data_dir / "live" / "heartbeat"

    def halted(self):
        store = LiveStore(self.store)
        try:
            return store.halted()
        finally:
            store.close()


def _unreachable(*args, **kwargs):
    raise AssertionError("the command went past its refusal and tried to build a broker or data source")


@pytest.fixture
def env(monkeypatch, tmp_path):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # no .env in the working directory
    data_dir = tmp_path / "data"
    monkeypatch.setenv("INVESTIQ_DATA_DIR", str(data_dir))
    monkeypatch.setattr(runtime, "_make_broker", _unreachable)
    monkeypatch.setattr(runtime, "_make_data", _unreachable)
    return Probe(data_dir)


def set_env(monkeypatch, *groups):
    for group in groups:
        for name, value in group.items():
            monkeypatch.setenv(name, value)


def invoke(*args):
    return runner.invoke(app, list(args))


# --- trade refuses ---------------------------------------------------------------------------------------------


def test_trade_refuses_without_keys(env, monkeypatch):
    set_env(monkeypatch, RISK_ENV)
    result = invoke("trade", "--symbols", "AAA")
    assert result.exit_code == 3
    assert "APCA_API_KEY_ID" in result.output


def test_trade_refuses_without_risk_limits_in_paper_mode(env, monkeypatch):
    set_env(monkeypatch, KEYS)
    result = invoke("trade", "--symbols", "AAA")
    assert result.exit_code == 3, result.output
    for name in RISK_ENV:
        assert name in result.output
    assert not env.store.exists()


def test_trade_refuses_a_symbol_outside_the_allowlist(env, monkeypatch):
    set_env(monkeypatch, KEYS, RISK_ENV)
    result = invoke("trade", "--symbols", "AAA,TSLA")
    assert result.exit_code == 3, result.output
    assert "TSLA" in result.output and "RISK_ALLOWED_SYMBOLS" in result.output


def test_trade_refuses_ppo_with_mismatched_model_symbols(env, monkeypatch, tmp_path):
    set_env(monkeypatch, KEYS, RISK_ENV)
    monkeypatch.setattr(runtime, "_load_ppo", lambda path: SimpleNamespace(symbols=["BBB", "AAA"]))
    result = invoke("trade", "--strategy", "ppo", "--model-dir", str(tmp_path), "--symbols", "AAA,BBB")
    assert result.exit_code == 3, result.output
    assert "trained on BBB, AAA" in result.output


def test_trade_ppo_needs_a_model_dir(env, monkeypatch):
    set_env(monkeypatch, KEYS, RISK_ENV)
    result = invoke("trade", "--strategy", "ppo", "--symbols", "AAA")
    assert result.exit_code == 3
    assert "--model-dir" in result.output


@pytest.mark.parametrize(
    "args, fragment",
    [
        (["--symbols", "AAA,BBB", "--weights", "AAA=0.7,BBB=0.7"], "sum to at most 1"),
        (["--symbols", "AAA,BBB", "--weights", "AAA=x"], "--weights"),
        (["--symbols", "AAA,BBB", "--weights", "CCC=0.5"], "not in --symbols"),
        (["--symbols", "AAA,AAA"], "twice"),
        ([], "--symbols is required"),
    ],
)
def test_trade_refuses_bad_symbols_or_weights(env, monkeypatch, args, fragment):
    set_env(monkeypatch, KEYS, RISK_ENV)
    result = invoke("trade", *args)
    assert result.exit_code == 3, result.output
    assert fragment in result.output


def test_trade_refuses_while_the_stop_file_exists(env, monkeypatch):
    set_env(monkeypatch, KEYS, RISK_ENV)
    env.stop.parent.mkdir(parents=True)
    env.stop.write_text("stop")
    result = invoke("trade", "--symbols", "AAA")
    assert result.exit_code == 3
    assert "live resume" in result.output


def test_trade_rejects_unknown_strategy_and_bad_poll_interval(env, monkeypatch):
    set_env(monkeypatch, KEYS, RISK_ENV)
    assert invoke("trade", "--strategy", "magic", "--symbols", "AAA").exit_code == 2
    assert invoke("trade", "--symbols", "AAA", "--poll-interval", "0").exit_code == 2


# --- trade starts ----------------------------------------------------------------------------------------------


class StubEngine:
    def __init__(self, started=True, interrupt=False):
        self.started, self.interrupt, self.ran = started, interrupt, False

    def startup(self):
        return self.started

    def run(self):
        self.ran = True
        if self.interrupt:
            raise KeyboardInterrupt


@pytest.mark.parametrize("dry", [False, True])
def test_trade_prints_its_setup_and_stops_cleanly_on_ctrl_c(env, monkeypatch, dry):
    set_env(monkeypatch, KEYS, RISK_ENV)
    seen = {}
    engine = StubEngine(interrupt=True)

    def fake_build(settings, **kwargs):
        seen.update(kwargs)
        return engine

    monkeypatch.setattr(runtime, "build_engine", fake_build)
    result = invoke("trade", "--symbols", "aaa,bbb", "--weights", "AAA=0.3", *(["--dry-run"] if dry else []))
    assert result.exit_code == 0, result.output
    assert engine.ran
    assert "PAPER" in result.output and "strategy rebalance" in result.output and "symbols AAA,BBB" in result.output
    assert str(env.store) in result.output
    assert ("DRY RUN" in result.output) is dry
    assert "No kill, no halt" in result.output
    assert seen["symbols"] == ["AAA", "BBB"] and seen["weights"] == {"AAA": 0.3} and seen["dry_run"] is dry
    assert seen["confirm_live"] is False and seen["poll_interval"] == 60.0


def test_trade_does_not_run_a_halted_engine(env, monkeypatch):
    set_env(monkeypatch, KEYS, RISK_ENV)
    store = LiveStore(env.store)
    store.set_halted("reconcile mismatch: x")
    store.close()
    engine = StubEngine(started=False)
    monkeypatch.setattr(runtime, "build_engine", lambda settings, **kwargs: engine)
    result = invoke("trade", "--symbols", "AAA")
    assert result.exit_code == 3
    assert "reconcile mismatch: x" in result.output
    assert not engine.ran


# --- build_engine ----------------------------------------------------------------------------------------------

FRIDAY, MONDAY = date(2025, 1, 3), date(2025, 1, 6)


def utc(day, hour, minute=0):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)


def market_clock(now):
    """Weekdays 14:30-21:00 UTC, no holidays."""
    day = now.date()
    if day.weekday() < 5 and now < utc(day, 21):
        is_open = now >= utc(day, 14, 30)
        later = day + timedelta(days=3 if day.weekday() == 4 else 1)
        return MarketClock(now, is_open, utc(later if is_open else day, 14, 30), utc(day, 21))
    later = day + timedelta(days=1)
    while later.weekday() >= 5:
        later += timedelta(days=1)
    return MarketClock(now, False, utc(later, 14, 30), utc(later, 21))


class World:
    def __init__(self, cash=10_000.0):
        days = [d for d in pd.bdate_range("2024-12-02", "2025-02-28") if d != pd.Timestamp("2025-01-01")]
        index = pd.to_datetime([f"{d:%Y-%m-%d} 14:30" for d in days], utc=True)
        closes = pd.DataFrame(
            {"AAA": 100 + 0.5 * np.arange(len(index)), "BBB": 50 + 0.2 * np.arange(len(index))}, index=index
        )
        self.prices = {"AAA": 100.0, "BBB": 50.0}
        self.now = utc(FRIDAY, 14)
        self.broker = FakeBroker(cash, self.prices.__getitem__, lambda: market_clock(self.now))
        self.data = FakeDataSource(closes, self.prices.__getitem__)
        self.notes = Notes()


@pytest.fixture
def world():
    return World()


def test_build_engine_dry_run_decides_once_per_session_and_submits_nothing(env, monkeypatch, world):
    set_env(monkeypatch, RISK_ENV)
    engine = runtime.build_engine(
        Settings(_env_file=None),
        strategy_name="rebalance",
        symbols=["AAA", "BBB"],
        dry_run=True,
        broker=world.broker,
        data=world.data,
        notifier=world.notes,
    )
    assert engine.startup()
    for now in [
        utc(FRIDAY, 14),  # closed: the engine learns the open time
        utc(FRIDAY, 14, 36),
        utc(FRIDAY, 14, 40),  # same session again: no second decision
        utc(FRIDAY, 22),  # closed
        utc(MONDAY, 14),
        utc(MONDAY, 14, 36),
        utc(MONDAY, 14, 41),
    ]:
        world.now = now
        assert engine.tick()
    store = LiveStore(env.store)
    try:
        assert [e["message"] for e in store.events(DECIDED)] == ["2025-01-03", "2025-01-06"]
        assert store._conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 2
        assert store.known_client_ids() == set()
    finally:
        store.close()
    assert world.broker.list_open_orders() == [] and world.broker.get_account().positions == {}
    dry_notes = [t for level, t, _ in world.notes.sent if t.startswith("Dry run")]
    assert len(dry_notes) == 2 and "2 planned order(s)" in dry_notes[0]


def test_build_engine_uses_the_live_folder_under_the_data_dir(env, monkeypatch, world):
    set_env(monkeypatch, RISK_ENV)
    runtime.build_engine(
        Settings(_env_file=None),
        strategy_name="buy-hold",
        symbols=["AAA"],
        broker=world.broker,
        data=world.data,
        notifier=world.notes,
    )
    assert env.store.exists()


def test_make_strategy_accepts_matching_ppo_symbols(tmp_path, monkeypatch):
    model = SimpleNamespace(symbols=["AAA", "BBB"])
    monkeypatch.setattr(runtime, "_load_ppo", lambda path: model)
    assert runtime.make_strategy("ppo", ["AAA", "BBB"], None, tmp_path) is model


# --- live kill -------------------------------------------------------------------------------------------------


@pytest.fixture
def injected(env, monkeypatch, world):
    """A broker with one open order and one held position, a recording notifier, no engine running."""
    set_env(monkeypatch, RISK_ENV)
    world.now = utc(FRIDAY, 15)
    world.broker.submit(OrderIntent("AAA", "buy", "held", qty=2))
    world.broker.fill_pending()
    world.broker.submit(OrderIntent("BBB", "buy", "open", notional=500.0))
    monkeypatch.setattr(runtime, "_make_broker", lambda settings, confirm_live: world.broker)
    monkeypatch.setattr(runtime, "make_notifier", lambda settings: world.notes)
    return world


def test_kill_with_no_engine_running(env, injected):
    result = invoke("live", "kill")
    assert result.exit_code == 0, result.output
    assert env.stop.read_text() == "stop"
    assert injected.broker.list_open_orders() == []
    assert injected.broker.get_order("open").status == "canceled"
    assert "AAA" in injected.broker.get_account().positions  # no flatten: the position stays
    assert env.halted() == "kill switch: stop"
    assert [(level, title) for level, title, _ in injected.notes.sent] == [("critical", "Trading halted")]


def test_kill_flatten_closes_positions(env, injected):
    result = invoke("live", "kill", "--flatten")
    assert result.exit_code == 0, result.output
    assert env.stop.read_text() == "flatten"
    assert injected.broker.list_open_orders()[0].side == "sell"  # the close order for AAA; the buy was cancelled
    assert injected.broker.get_order("open").status == "canceled"
    assert env.halted() == "kill switch: flatten"
    assert injected.notes.sent[0][0] == "critical"


def test_kill_still_halts_and_alerts_when_the_broker_is_unreachable(env, monkeypatch, injected):
    def down(settings, confirm_live):
        raise BrokerUnavailable("no route")

    monkeypatch.setattr(runtime, "_make_broker", down)
    result = invoke("live", "kill")
    assert result.exit_code == 1
    assert "NOT DONE" in result.output
    assert env.stop.exists() and env.halted() == "kill switch: stop"
    assert "NOT DONE" in injected.notes.sent[0][2]


# --- live resume -----------------------------------------------------------------------------------------------


def test_resume_needs_yes_then_clears_stop_and_halt(env, injected):
    invoke("live", "kill")
    refused = invoke("live", "resume")
    assert refused.exit_code == 1 and "--yes" in refused.output
    assert env.stop.exists() and env.halted() is not None

    result = invoke("live", "resume", "--yes")
    assert result.exit_code == 0, result.output
    assert not env.stop.exists() and env.halted() is None
    assert "removed STOP file" in result.output and "cleared halt: kill switch: stop" in result.output
    assert "not started" in result.output


def test_resume_with_nothing_to_clear(env):
    result = invoke("live", "resume", "--yes")
    assert result.exit_code == 0 and "nothing to clear" in result.output
    assert not env.store.exists()


# --- live status -----------------------------------------------------------------------------------------------


def test_status_is_read_only_and_never_calls_the_broker(env, monkeypatch):
    store = LiveStore(env.store)
    store.set_halted("boom")
    store.close()
    env.stop.write_text("flatten")
    Heartbeat(env.heartbeat).beat(datetime.now(UTC) - timedelta(minutes=5, seconds=30))
    before = env.store.stat().st_mtime_ns
    result = invoke("live", "status")  # _make_broker raises if anything asks for it
    assert result.exit_code == 0, result.output
    assert "mode: PAPER" in result.output
    assert "halted: YES, boom" in result.output
    assert "STOP file: present (flatten)" in result.output
    assert "heartbeat: 5 min ago" in result.output
    assert "pending orders: 0" in result.output
    assert env.stop.read_text() == "flatten" and env.halted() == "boom"
    assert env.store.stat().st_mtime_ns == before


def test_status_without_a_store_creates_nothing(env):
    result = invoke("live", "status")
    assert result.exit_code == 0
    assert "halted: no" in result.output and "heartbeat: none" in result.output
    assert not env.store.exists()


def test_status_with_broker_shows_account_and_open_orders(env, injected):
    result = invoke("live", "status", "--broker")
    assert result.exit_code == 0, result.output
    assert "broker account: equity" in result.output and "1 position(s)" in result.output
    assert "broker open orders: 1" in result.output and "BUY BBB" in result.output
