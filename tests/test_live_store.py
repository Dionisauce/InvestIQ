import json
import sqlite3
from datetime import UTC, date, datetime

import pytest

from investiq.live.store import LiveStore, default_store_path
from investiq.live.types import AccountSnapshot, OrderIntent, SubmittedOrder


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


@pytest.fixture
def clock():
    return Clock(utc(2025, 1, 6, 15, 0))


@pytest.fixture
def store(tmp_path, clock):
    s = LiveStore(tmp_path / "live" / "investiq.sqlite", clock)
    yield s
    s.close()


def submitted(cid="c1", status="accepted", **kw) -> SubmittedOrder:
    return SubmittedOrder(cid, f"b-{cid}", "AAPL", "buy", status, utc(2025, 1, 6, 15, 0), notional=100.0, **kw)


def test_schema_created_with_version_1_and_all_tables(tmp_path):
    path = tmp_path / "x" / "db.sqlite"
    LiveStore(path).close()
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"decisions", "orders", "equity", "events", "state"} <= tables


def test_default_store_path(tmp_path):
    assert default_store_path(tmp_path) == tmp_path / "live" / "investiq.sqlite"


def test_newer_schema_is_refused(tmp_path):
    path = tmp_path / "db.sqlite"
    LiveStore(path).close()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA user_version = 2")
    conn.close()
    with pytest.raises(RuntimeError, match="newer"):
        LiveStore(path)


def test_reopening_keeps_data(tmp_path, clock):
    path = tmp_path / "db.sqlite"
    first = LiveStore(path, clock)
    decision = first.record_decision(utc(2025, 1, 6, 14, 30), "sma", {"AAPL": 0.5}, {"AAPL": 100.0})
    first.record_intent(OrderIntent("AAPL", "buy", "c1", notional=50.0), decision)
    first.record_equity(AccountSnapshot(utc(2025, 1, 6, 15, 0), 1000.0, 900.0, 950.0, 990.0))
    first.close()

    second = LiveStore(path, clock)
    order = second.get_order("c1")
    assert order.state == "intent" and order.decision_id == decision and order.notional == 50.0 and order.qty is None
    row = second._conn.execute("SELECT * FROM decisions WHERE id = ?", (decision,)).fetchone()
    assert json.loads(row["target_weights"]) == {"AAPL": 0.5} and row["strategy"] == "sma"
    assert second._conn.execute("SELECT equity, cash, last_equity FROM equity").fetchone()[:] == (1000.0, 900.0, 990.0)
    second.close()


def test_duplicate_record_intent_raises(store):
    intent = OrderIntent("AAPL", "buy", "c1", notional=50.0)
    store.record_intent(intent)
    with pytest.raises(sqlite3.IntegrityError):
        store.record_intent(intent)


def test_order_lifecycle_intent_submitted_terminal(store):
    store.record_intent(OrderIntent("AAPL", "buy", "c1", notional=100.0))
    assert [o.client_order_id for o in store.pending_orders()] == ["c1"]

    store.mark_submitted(submitted())
    order = store.get_order("c1")
    assert order.state == "submitted" and order.broker_order_id == "b-c1" and order.status == "accepted"
    assert [o.client_order_id for o in store.pending_orders()] == ["c1"]

    store.update_order(submitted(status="filled", filled_qty=1.0, filled_avg_price=100.0))
    order = store.get_order("c1")
    assert order.state == "terminal" and order.filled_qty == 1.0 and order.filled_avg_price == 100.0
    assert store.pending_orders() == []


def test_partial_fill_stays_submitted(store):
    store.record_intent(OrderIntent("AAPL", "buy", "c1", notional=100.0))
    store.mark_submitted(submitted())
    store.update_order(submitted(status="partially_filled", filled_qty=0.4, filled_avg_price=99.0))
    order = store.get_order("c1")
    assert order.state == "submitted" and order.filled_qty == 0.4


def test_mark_never_submitted_only_from_intent(store):
    store.record_intent(OrderIntent("AAPL", "buy", "c1", notional=100.0))
    store.mark_never_submitted("c1")
    assert store.get_order("c1").state == "never_submitted"
    assert store.pending_orders() == []
    with pytest.raises(KeyError):
        store.mark_never_submitted("c1")
    with pytest.raises(KeyError):
        store.mark_never_submitted("unknown")


def test_mark_submitted_requires_a_known_intent(store):
    with pytest.raises(KeyError):
        store.mark_submitted(submitted("ghost"))


def test_halted_flag_survives_reopening(tmp_path, clock):
    path = tmp_path / "db.sqlite"
    first = LiveStore(path, clock)
    assert first.halted() is None
    first.set_halted("daily loss limit")
    first.close()

    second = LiveStore(path, clock)
    assert second.halted() == "daily loss limit"
    assert [e["kind"] for e in second.events()] == ["halt"]
    second.clear_halted()
    assert second.halted() is None
    second.close()
    assert LiveStore(path, clock).halted() is None


def test_events_are_recorded_with_utc_timestamps(store):
    store.record_event("warning", "kill_switch", "stopped by file")
    (event,) = store.events("kill_switch")
    assert event["level"] == "warning" and event["message"] == "stopped by file"
    assert event["timestamp"] == "2025-01-06T15:00:00.000000+00:00"


@pytest.mark.parametrize(
    ("created", "ny_date"),
    [
        # Winter, EST = UTC-5: 23:30 UTC on Jan 6 is 18:30 on Jan 6, 00:30 UTC on Jan 7 is 19:30 on Jan 6.
        (utc(2025, 1, 6, 23, 30), date(2025, 1, 6)),
        (utc(2025, 1, 7, 0, 30), date(2025, 1, 6)),
        # Summer, EDT = UTC-4: same two instants straddling the UTC midnight, still one New York day.
        (utc(2025, 7, 7, 23, 30), date(2025, 7, 7)),
        (utc(2025, 7, 8, 0, 30), date(2025, 7, 7)),
    ],
)
def test_orders_submitted_on_uses_the_new_york_date(store, clock, created, ny_date):
    clock.now = created
    store.record_intent(OrderIntent("AAPL", "buy", "c-near-midnight", notional=10.0))
    assert store.orders_submitted_on(ny_date) == 1
    assert store.orders_submitted_on(date(ny_date.year, ny_date.month, ny_date.day + 1)) == 0


def test_orders_submitted_on_counts_a_new_york_day_across_two_utc_dates(store, clock):
    for i, moment in enumerate([utc(2025, 1, 6, 23, 30), utc(2025, 1, 7, 0, 30), utc(2025, 1, 7, 6, 0)]):
        clock.now = moment
        store.record_intent(OrderIntent("AAPL", "buy", f"c{i}", notional=10.0))
    assert store.orders_submitted_on(date(2025, 1, 6)) == 2  # the 06:00 UTC order is 01:00 on Jan 7 in New York
    assert store.orders_submitted_on(date(2025, 1, 7)) == 1


def test_orders_submitted_on_boundaries_follow_dst(store, clock):
    # New York midnight is 05:00 UTC in winter and 04:00 UTC in summer.
    for cid, moment in [("w1", utc(2025, 1, 7, 4, 59)), ("w2", utc(2025, 1, 7, 5, 0))]:
        clock.now = moment
        store.record_intent(OrderIntent("AAPL", "buy", cid, notional=10.0))
    assert store.orders_submitted_on(date(2025, 1, 6)) == 1
    assert store.orders_submitted_on(date(2025, 1, 7)) == 1
    for cid, moment in [("s1", utc(2025, 7, 8, 3, 59)), ("s2", utc(2025, 7, 8, 4, 0))]:
        clock.now = moment
        store.record_intent(OrderIntent("AAPL", "buy", cid, notional=10.0))
    assert store.orders_submitted_on(date(2025, 7, 7)) == 1
    assert store.orders_submitted_on(date(2025, 7, 8)) == 1


def test_orders_submitted_on_ignores_never_submitted(store):
    store.record_intent(OrderIntent("AAPL", "buy", "c1", notional=10.0))
    store.record_intent(OrderIntent("AAPL", "buy", "c2", notional=10.0))
    store.mark_never_submitted("c2")
    assert store.orders_submitted_on(date(2025, 1, 6)) == 1


def test_naive_timestamps_are_refused(store):
    with pytest.raises(ValueError):
        store.record_decision(datetime(2025, 1, 6, 14, 30), "sma", {}, {})
