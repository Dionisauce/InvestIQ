from collections import Counter
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from investiq.live.engine import DECIDED, SUMMARISED, Engine
from investiq.live.errors import BrokerUnavailable, OrderRejected
from investiq.live.fake_broker import FakeBroker
from investiq.live.fake_data import FakeDataSource
from investiq.live.heartbeat import Heartbeat
from investiq.live.store import LiveStore
from investiq.live.types import MarketClock, OrderIntent
from investiq.risk.manager import RiskLimits, RiskManager
from investiq.strategies.baselines import PeriodicRebalance

OPEN_UTC = (14, 30)  # 09:30 New York in winter
CLOSE_UTC = (21, 0)
FRIDAY = date(2025, 1, 3)  # the session before it, Thursday Jan 2, is the first bar of January
MONDAY = date(2025, 1, 6)


def utc(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)


def next_trading_day(day: date) -> date:
    day += timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def market_clock(now: datetime) -> MarketClock:
    """Fake NYSE clock: weekdays 14:30-21:00 UTC (no holidays)."""
    day = now.date()
    if day.weekday() < 5 and now < utc(day, *CLOSE_UTC):
        is_open = now >= utc(day, *OPEN_UTC)
        later = next_trading_day(day)
        return MarketClock(
            now,
            is_open,
            utc(later if is_open else day, *OPEN_UTC),
            utc(day, *CLOSE_UTC),
        )
    later = next_trading_day(day)
    return MarketClock(now, False, utc(later, *OPEN_UTC), utc(later, *CLOSE_UTC))


class Notes:
    def __init__(self):
        self.sent: list[tuple[str, str, str]] = []

    def send(self, level, title, body=""):
        self.sent.append((level, title, body))
        return True

    def titles(self, level=None):
        return [t for lv, t, _ in self.sent if level in (None, lv)]


class Crash(BaseException):
    """Stands for the process dying: not an Exception, so the engine's error handling cannot swallow it."""


class CrashingBroker:
    """Wraps a broker, counts submit calls per client id and kills the process once at the first submit."""

    def __init__(self, inner, mode=None):
        self.inner = inner
        self.mode = mode  # None | "before" (request never leaves) | "after" (broker created the order, then death)
        self.submits = Counter()

    def submit(self, intent):
        self.submits[intent.client_order_id] += 1
        mode, self.mode = self.mode, None
        if mode == "before":
            raise Crash
        order = self.inner.submit(intent)
        if mode == "after":
            raise Crash
        return order

    def __getattr__(self, name):
        return getattr(self.inner, name)


class World:
    def __init__(self, tmp_path, cash=10_000.0):
        days = [d for d in pd.bdate_range("2024-12-02", "2025-02-28") if d != pd.Timestamp("2025-01-01")]
        index = pd.to_datetime([f"{d:%Y-%m-%d} 14:30" for d in days], utc=True)
        n = len(index)
        self.closes = pd.DataFrame({"AAA": 100 + 0.5 * np.arange(n), "BBB": 50 + 0.2 * np.arange(n)}, index=index)
        self.now = utc(FRIDAY, 14, 0)
        self.prices: dict[str, float] = {}
        self.set_prices(FRIDAY)
        self.broker = FakeBroker(cash, self.prices.__getitem__, lambda: market_clock(self.now))
        self.data = FakeDataSource(self.closes, self.prices.__getitem__)
        self.notes = Notes()
        self.path = tmp_path / "live.sqlite"
        self.stop_file = tmp_path / "STOP"
        self.heartbeat = Heartbeat(tmp_path / "heartbeat")
        self.risk = RiskManager(RiskLimits(100, 100, 1e9, 100, 5, ("AAA", "BBB")))
        self.stores: list[LiveStore] = []

    def set_prices(self, day: date):
        row = self.closes[self.closes.index.date == day].iloc[0]
        self.prices.update(row.to_dict())

    def store(self) -> LiveStore:
        store = LiveStore(self.path, lambda: self.now)
        self.stores.append(store)
        return store

    def engine(self, store=None, broker=None, strategy=None, data=None, primed=True, **kwargs) -> Engine:
        """`primed`: the engine has already seen the market closed before Friday's open, as in a normal run."""
        engine = Engine(
            broker or self.broker,
            data or self.data,
            strategy or PeriodicRebalance(freq="ME"),
            self.risk,
            store or self.store(),
            self.notes,
            self.heartbeat,
            symbols=["AAA", "BBB"],
            stop_file=self.stop_file,
            clock=lambda: self.now,
            sleep=lambda s: None,
            **kwargs,
        )
        if primed:
            engine._next_open = utc(FRIDAY, *OPEN_UTC)
        return engine

    def at(self, hour, minute=0, day=FRIDAY):
        self.now = utc(day, hour, minute)


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    yield w
    for store in w.stores:
        store.close()


def decisions(store):
    return store._conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]


def decided_sessions(store):
    return [e["message"] for e in store.events(DECIDED)]


class Spy:
    """Strategy wrapper recording the frames it is given."""

    def __init__(self, inner):
        self.inner, self.name, self.seen = inner, inner.name, []

    def target_weights(self, close):
        self.seen.append(close)
        return self.inner.target_weights(close)


# --- decision timing -------------------------------------------------------------------------------------------


def test_nothing_before_open_plus_delay_then_exactly_one_decision(world):
    store = world.store()
    engine = world.engine(store)
    for hour, minute in [(14, 0), (14, 30), (14, 34)]:
        world.at(hour, minute)
        assert engine.tick()
    assert decided_sessions(store) == [] and decisions(store) == 0
    assert world.broker.get_order("iq-20250103-AAA-buy") is None

    world.at(14, 35)
    for _ in range(5):
        assert engine.tick()
        world.now += timedelta(minutes=1)
    assert decided_sessions(store) == ["2025-01-03"]
    assert decisions(store) == 1
    assert len(world.broker.list_open_orders()) == 2


def test_decision_waits_from_the_real_open_not_from_the_first_tick(world):
    store = world.store()
    engine = world.engine(store)
    world.at(14, 0)
    engine.tick()  # closed: the engine learns that the next open is 14:30
    world.at(14, 36)  # the first tick that sees the market open is already past open + delay
    engine.tick()
    assert decided_sessions(store) == ["2025-01-03"]


def test_strategy_only_sees_completed_sessions(world):
    spy = Spy(PeriodicRebalance(freq="ME"))
    store = world.store()
    engine = world.engine(store, strategy=spy)
    world.at(14, 40)
    engine.tick()
    (frame,) = spy.seen
    assert frame.index[-1] == pd.Timestamp("2025-01-02 14:30", tz="UTC")
    assert not (frame.index.date >= FRIDAY).any()
    assert len(frame) <= 260


def test_targets_are_the_last_row_of_the_strategy_on_the_same_closes(world):
    strategy = PeriodicRebalance({"AAA": 0.6, "BBB": 0.2}, freq="ME")
    store = world.store()
    engine = world.engine(store, strategy=strategy)
    world.at(14, 40)
    engine.tick()
    closes = world.data.daily_closes(["AAA", "BBB"], world.now, 260)
    expected = strategy.target_weights(closes).iloc[-1]
    assert expected.notna().all() and expected["AAA"] == pytest.approx(0.6)
    account = world.broker.get_account()
    orders = {o.symbol: o for o in world.broker.list_open_orders()}
    assert orders["AAA"].notional == pytest.approx(expected["AAA"] * account.equity)
    assert orders["BBB"].notional == pytest.approx(expected["BBB"] * account.equity)


def test_nan_target_keeps_positions_and_still_counts_as_the_decision(world):
    store = world.store()
    engine = world.engine(store)
    world.set_prices(MONDAY)
    world.at(14, 0, MONDAY)
    engine.tick()
    world.at(14, 40, MONDAY)  # last closed bar is Friday, not a first-of-month bar: all NaN
    engine.tick()
    assert decided_sessions(store) == ["2025-01-06"]
    assert world.broker.list_open_orders() == []


def test_restart_in_mid_session_waits_the_delay_from_the_first_tick(world):
    store = world.store()
    engine = world.engine(store, primed=False)  # the open time is unknown, so the first open tick stands in for it
    world.at(14, 40)
    engine.tick()
    world.at(14, 44)
    engine.tick()
    assert decided_sessions(store) == []
    world.at(14, 45)
    engine.tick()
    assert decided_sessions(store) == ["2025-01-03"]


# --- restart idempotency ---------------------------------------------------------------------------------------


def run_crash_and_restart(world, mode):
    broker = CrashingBroker(world.broker, mode)
    first_store = world.store()
    first = world.engine(first_store, broker=broker)
    world.at(14, 40)
    with pytest.raises(Crash):
        first.tick()
    first_store.close()

    second_store = world.store()  # restart: a new engine on the same sqlite file
    second = world.engine(second_store, broker=broker)
    world.at(14, 41)
    assert second.tick()
    return broker, second_store


def test_crash_after_the_broker_created_the_order_is_resolved_once(world):
    broker, store = run_crash_and_restart(world, "after")
    assert store.get_order("iq-20250103-AAA-buy").state == "submitted"
    assert store.get_order("iq-20250103-BBB-buy").state == "submitted"
    assert store.halted() is None
    assert broker.submits == {"iq-20250103-AAA-buy": 1, "iq-20250103-BBB-buy": 1}
    assert sorted(o.client_order_id for o in world.broker.list_open_orders()) == [
        "iq-20250103-AAA-buy",
        "iq-20250103-BBB-buy",
    ]
    assert decided_sessions(store) == ["2025-01-03"]


def test_crash_between_write_ahead_and_submit_is_never_sent_twice(world):
    broker, store = run_crash_and_restart(world, "before")
    # The intent is on disk, the broker never saw it: reconcile closes it and the id is not reused today.
    assert store.get_order("iq-20250103-AAA-buy").state == "never_submitted"
    assert world.broker.get_order("iq-20250103-AAA-buy") is None
    assert world.notes.titles("warning") == ["Order iq-20250103-AAA-buy not sent"]
    # The other order of the same decision still goes out, exactly once.
    assert store.get_order("iq-20250103-BBB-buy").state == "submitted"
    assert broker.submits == {"iq-20250103-AAA-buy": 1, "iq-20250103-BBB-buy": 1}
    assert [o.client_order_id for o in world.broker.list_open_orders()] == ["iq-20250103-BBB-buy"]


# --- submit failures -------------------------------------------------------------------------------------------


def test_timeout_after_creation_is_found_by_client_id(world):
    world.broker.fail_next_submit(BrokerUnavailable("timeout"), after_create=True)
    store = world.store()
    engine = world.engine(store)
    world.at(14, 40)
    engine.tick()
    stored = store.get_order("iq-20250103-AAA-buy")
    assert stored.state == "submitted" and stored.broker_order_id == "fake-1"
    assert sorted(o.client_order_id for o in world.broker.list_open_orders()) == [
        "iq-20250103-AAA-buy",
        "iq-20250103-BBB-buy",
    ]
    assert world.notes.titles("warning") == []


def test_timeout_before_creation_leaves_the_intent_for_reconcile(world):
    world.broker.fail_next_submit(BrokerUnavailable("down"))
    store = world.store()
    engine = world.engine(store)
    world.at(14, 40)
    engine.tick()
    assert store.get_order("iq-20250103-AAA-buy").state == "intent"
    assert world.notes.titles("warning") == ["Order iq-20250103-AAA-buy unconfirmed"]
    assert store.get_order("iq-20250103-BBB-buy").state == "submitted"  # the loop went on

    restarted = world.engine(world.store())
    world.at(14, 41)
    restarted.tick()
    assert world.stores[-1].get_order("iq-20250103-AAA-buy").state == "never_submitted"
    assert world.broker.get_order("iq-20250103-AAA-buy") is None


def test_rejected_order_is_recorded_notified_and_the_next_one_still_goes(world):
    world.broker.fail_next_submit(OrderRejected("insufficient"))
    store = world.store()
    engine = world.engine(store)
    world.at(14, 40)
    assert engine.tick()
    assert store.get_order("iq-20250103-AAA-buy").state == "never_submitted"
    assert [e["message"] for e in store.events("order_rejected")] == ["iq-20250103-AAA-buy: insufficient"]
    assert world.notes.titles("warning") == ["Order iq-20250103-AAA-buy rejected"]
    assert store.get_order("iq-20250103-BBB-buy").state == "submitted"
    assert store.halted() is None


# --- risk, dry run, halts ---------------------------------------------------------------------------------------


def test_risk_halt_stops_trading_and_notifies_critical(world):
    world.broker.last_equity = 20_000.0  # equity 10000 is -50% against last_equity
    store = world.store()
    engine = world.engine(store)
    world.at(14, 40)
    assert engine.tick()
    assert "daily loss halt" in store.halted()
    assert world.notes.titles("critical") == ["Trading halted"]
    assert world.broker.list_open_orders() == [] and store.known_client_ids() == set()
    assert decisions(store) == 1 and decided_sessions(store) == ["2025-01-03"]
    world.at(14, 45)
    assert engine.tick()  # keeps running (heartbeat alive), but never decides again
    assert decisions(store) == 1 and world.notes.titles("critical") == ["Trading halted"]


def test_blocked_intents_are_recorded_as_events(world):
    world.risk = RiskManager(RiskLimits(100, 100, 1e9, 100, 5, ("AAA",)))  # BBB is not allowed
    store = world.store()
    engine = world.engine(store)
    world.at(14, 40)
    engine.tick()
    (event,) = store.events("risk_block")
    assert event["message"].startswith("iq-20250103-BBB-buy: symbol BBB is not in the allowed symbols")
    assert store.known_client_ids() == {"iq-20250103-AAA-buy"}


def test_dry_run_decides_and_notifies_but_submits_nothing(world):
    submitting = CrashingBroker(world.broker)
    store = world.store()
    engine = world.engine(store, broker=submitting, dry_run=True)
    world.at(14, 40)
    engine.tick()
    assert submitting.submits == {} and world.broker.list_open_orders() == []
    assert store.known_client_ids() == set()
    assert decisions(store) == 1 and decided_sessions(store) == ["2025-01-03"]
    (level, title, body) = world.notes.sent[-1]
    assert (level, title) == ("info", "Dry run 2025-01-03: 2 planned order(s)")
    assert "BUY AAA $5,000.00 [iq-20250103-AAA-buy]" in body


def test_halted_store_at_startup_blocks_trading_until_cleared(world):
    store = world.store()
    store.set_halted("manual hold")
    engine = world.engine(store)
    world.at(14, 40)
    assert engine.startup() is False
    assert engine.tick()
    assert world.broker.list_open_orders() == [] and decided_sessions(store) == []
    assert world.notes.titles("critical") == ["Trading halted"]  # once, not on every tick

    store.clear_halted()
    world.at(14, 41)
    engine.tick()
    assert decided_sessions(store) == ["2025-01-03"]
    assert len(world.broker.list_open_orders()) == 2


def test_reconcile_mismatch_halts_at_startup(world):
    world.broker.submit(OrderIntent("AAA", "buy", "foreign-1", notional=100.0))  # the store knows nothing of it
    store = world.store()
    engine = world.engine(store)
    assert engine.startup() is False
    assert "foreign-1" in store.halted()
    assert world.notes.titles("critical") == ["Trading halted"]
    world.at(14, 40)
    engine.tick()
    assert decided_sessions(store) == []


# --- errors ----------------------------------------------------------------------------------------------------


class FlakyData:
    def __init__(self, inner, failures):
        self.inner, self.failures = inner, failures

    def daily_closes(self, symbols, now, lookback):
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("data down")
        return self.inner.daily_closes(symbols, now, lookback)

    def latest_prices(self, symbols):
        return self.inner.latest_prices(symbols)


def test_consecutive_errors_halt_and_stop_the_loop(world):
    store = world.store()
    engine = world.engine(store, data=FlakyData(world.data, 99), max_consecutive_errors=3)
    world.at(14, 40)
    assert [engine.tick() for _ in range(3)] == [True, True, False]
    assert "3 consecutive errors" in store.halted()
    assert len(store.events("tick_error")) == 3
    assert world.notes.titles("critical") == ["Trading halted"]


def test_a_success_resets_the_error_count(world):
    store = world.store()
    engine = world.engine(store, data=FlakyData(world.data, 2), max_consecutive_errors=3)
    world.at(14, 40)
    assert [engine.tick() for _ in range(3)] == [True, True, True]  # third call succeeds
    assert store.halted() is None and decided_sessions(store) == ["2025-01-03"]
    engine._data = FlakyData(world.data, 2)
    world.at(14, 41)
    engine.tick()  # already decided: no data call, still fine
    assert store.halted() is None


# --- kill switch -----------------------------------------------------------------------------------------------


def test_stop_file_cancels_orders_halts_and_stops_the_loop(world):
    store = world.store()
    engine = world.engine(store)
    world.at(14, 40)
    engine.tick()
    assert len(world.broker.list_open_orders()) == 2

    world.stop_file.write_text("stop\n")
    world.at(14, 41)
    assert engine.tick() is False
    assert world.broker.list_open_orders() == []
    assert world.broker.get_account().positions == {}
    assert store.halted() == "kill switch: stop"
    assert world.notes.titles("critical") == ["Trading halted"]


def test_stop_file_with_flatten_closes_positions_too(world):
    store = world.store()
    engine = world.engine(store)
    world.at(14, 40)
    engine.tick()
    world.broker.fill_pending()
    assert set(world.broker.get_account().positions) == {"AAA", "BBB"}

    world.stop_file.write_text("flatten")
    world.at(14, 41)
    assert engine.tick() is False
    world.broker.fill_pending()
    assert world.broker.get_account().positions == {}
    assert store.halted() == "kill switch: flatten"


def test_run_stops_when_the_stop_file_appears(world):
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        assert len(sleeps) <= 10, "the loop does not stop"
        world.now += timedelta(seconds=seconds)
        if len(sleeps) == 3:
            world.stop_file.write_text("stop")

    store = world.store()
    engine = world.engine(store, poll_interval=60)
    engine._sleep = sleep
    world.at(14, 0)
    engine.run()
    assert sleeps == [60, 60, 60]
    assert store.halted() == "kill switch: stop"


def test_kill_method_works_without_a_stop_file(world):
    store = world.store()
    engine = world.engine(store)
    engine.kill(flatten=False)
    assert store.halted() == "kill switch: stop"
    assert world.notes.titles("critical") == ["Trading halted"]


# --- heartbeat, fills, end of day -------------------------------------------------------------------------------


def test_heartbeat_is_written_every_tick(world):
    engine = world.engine()
    world.at(10, 0)  # market closed
    engine.tick()
    assert world.heartbeat.last() == world.now


def test_fills_are_reported_once_when_all_orders_are_terminal(world):
    store = world.store()
    engine = world.engine(store)
    world.at(14, 40)
    engine.tick()
    assert world.notes.titles("info") == []
    world.broker.fill_pending()
    world.at(14, 41)
    engine.tick()
    engine.tick()
    assert world.notes.titles("info") == ["2 order(s) updated"]
    assert store.pending_orders() == []
    assert store.get_order("iq-20250103-AAA-buy").state == "terminal"


def test_unfilled_orders_are_reported_after_the_fill_timeout(world):
    engine = world.engine(fill_timeout=timedelta(minutes=15))
    world.at(14, 40)
    engine.tick()
    world.at(14, 50)
    engine.tick()
    assert world.notes.titles("warning") == []
    world.at(14, 56)
    engine.tick()
    assert world.notes.titles("warning") == ["2 order(s) updated, 2 still open"]


def test_after_the_close_one_equity_snapshot_and_one_summary(world):
    store = world.store()
    engine = world.engine(store)
    world.at(14, 40)
    engine.tick()
    world.broker.fill_pending()
    world.at(21, 5)
    for _ in range(3):
        engine.tick()
    assert world.notes.titles("info").count("Daily summary") == 1
    assert [e["message"] for e in store.events(SUMMARISED)] == ["2025-01-03"]
    assert store._conn.execute("SELECT COUNT(*) FROM equity").fetchone()[0] == 1
    world.at(9, 0, MONDAY)
    engine.tick()
    assert world.notes.titles("info").count("Daily summary") == 1


# --- several sessions ------------------------------------------------------------------------------------------


class DayWeights:
    """AAA weight depends on the day of the month of the bar, BBB is fixed. Causal: each row uses only itself."""

    name = "day_weights"

    def target_weights(self, close):
        out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
        out["AAA"] = 0.1 * (1 + close.index.day % 4)
        out["BBB"] = 0.3
        return out


def test_twenty_sessions_one_decision_each_and_positions_follow_the_targets(world):
    store = world.store()
    engine = world.engine(store, strategy=DayWeights())
    sessions = list(pd.bdate_range("2025-01-03", periods=20).date)
    previous = list(pd.bdate_range("2025-01-02", periods=20).date)
    for session, prev in zip(sessions, previous, strict=True):
        world.set_prices(session)
        world.at(14, 0, session)
        engine.tick()
        world.at(14, 36, session)
        engine.tick()
        world.broker.fill_pending()
        world.at(15, 0, session)
        engine.tick()
        world.at(21, 5, session)
        engine.tick()

        account = world.broker.get_account()
        expected = {"AAA": 0.1 * (1 + prev.day % 4), "BBB": 0.3}
        for symbol, weight in expected.items():
            held = account.positions[symbol].market_value / account.equity
            assert held == pytest.approx(weight, abs=2e-4), (session, symbol)

    assert decided_sessions(store) == [s.isoformat() for s in sessions]
    assert decisions(store) == 20
    assert world.notes.titles("info").count("Daily summary") == 20
    assert store.halted() is None
    assert store.pending_orders() == []
