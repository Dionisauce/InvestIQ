from datetime import UTC, datetime

import pytest

from investiq.live.fake_broker import FakeBroker
from investiq.live.reconcile import reconcile
from investiq.live.store import LiveStore
from investiq.live.types import MarketClock, OrderIntent

NOW = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)
CLOCK = MarketClock(NOW, True, datetime(2025, 1, 7, 14, 30, tzinfo=UTC), datetime(2025, 1, 6, 21, 0, tzinfo=UTC))


@pytest.fixture
def broker():
    return FakeBroker(1000.0, {"AAPL": 100.0}.__getitem__, lambda: CLOCK)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "live.sqlite"


@pytest.fixture
def store(path):
    s = LiveStore(path, lambda: NOW)
    yield s
    s.close()


def intent(cid="c1", notional=100.0):
    return OrderIntent("AAPL", "buy", cid, notional=notional)


def test_nothing_to_do_is_ok_and_recorded(store, broker):
    result = reconcile(store, broker)
    assert result.ok and result.resolved == [] and result.mismatches == []
    (event,) = store.events("reconcile")
    assert event["level"] == "info"


def test_intent_the_broker_never_saw_becomes_never_submitted(path, broker):
    crashed = LiveStore(path, lambda: NOW)
    crashed.record_intent(intent())
    crashed.close()  # crash between write-ahead and submit

    store = LiveStore(path, lambda: NOW)
    result = reconcile(store, broker)
    assert result.ok and result.resolved == ["c1"]
    assert store.get_order("c1").state == "never_submitted"
    assert broker.get_order("c1") is None
    store.close()


def test_intent_the_broker_has_becomes_submitted(path, broker):
    crashed = LiveStore(path, lambda: NOW)
    crashed.record_intent(intent())
    crashed.close()
    broker.submit(intent())  # the request reached the broker, then the process died

    store = LiveStore(path, lambda: NOW)
    result = reconcile(store, broker)
    assert result.ok and result.resolved == ["c1"]
    order = store.get_order("c1")
    assert order.state == "submitted" and order.broker_order_id == "fake-1" and order.status == "accepted"
    store.close()


def test_intent_already_filled_at_the_broker_becomes_terminal(store, broker):
    store.record_intent(intent())
    broker.submit(intent())
    broker.fill_pending()
    assert reconcile(store, broker).ok
    order = store.get_order("c1")
    assert order.state == "terminal" and order.filled_qty == 1.0 and order.filled_avg_price == 100.0


def test_submitted_order_filled_at_the_broker_becomes_terminal(store, broker):
    store.record_intent(intent())
    store.mark_submitted(broker.submit(intent()))
    broker.fill_pending()

    result = reconcile(store, broker)
    assert result.ok and result.resolved == ["c1"]
    order = store.get_order("c1")
    assert order.state == "terminal" and order.status == "filled"
    assert order.filled_qty == 1.0 and order.filled_avg_price == 100.0


def test_submitted_order_still_open_stays_submitted(store, broker):
    store.record_intent(intent())
    store.mark_submitted(broker.submit(intent()))
    result = reconcile(store, broker)
    assert result.ok and result.resolved == []
    assert store.get_order("c1").state == "submitted"


def test_unknown_broker_order_is_a_mismatch(store, broker):
    broker.submit(intent("someone-else"))
    result = reconcile(store, broker)
    assert not result.ok and result.resolved == []
    assert len(result.mismatches) == 1 and "someone-else" in result.mismatches[0]
    (event,) = store.events("reconcile")
    assert event["level"] == "error" and "someone-else" in event["message"]


def test_submitted_order_missing_at_the_broker_is_a_mismatch(store, broker):
    store.record_intent(intent())
    store.mark_submitted(broker.submit(intent()))
    empty_broker = FakeBroker(1000.0, {"AAPL": 100.0}.__getitem__, lambda: CLOCK)
    result = reconcile(store, empty_broker)
    assert not result.ok and "c1" in result.mismatches[0]
    assert store.get_order("c1").state == "submitted"  # left as is, a human decides


def test_a_known_open_order_is_not_a_mismatch(store, broker):
    store.record_intent(intent())
    store.mark_submitted(broker.submit(intent()))
    assert reconcile(store, broker).ok
