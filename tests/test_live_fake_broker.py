from datetime import UTC, datetime

import pytest

from investiq.live.errors import BrokerUnavailable, OrderRejected
from investiq.live.fake_broker import FakeBroker
from investiq.live.types import MarketClock, OrderIntent

NOW = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)
CLOCK = MarketClock(NOW, True, datetime(2025, 1, 7, 14, 30, tzinfo=UTC), datetime(2025, 1, 6, 21, 0, tzinfo=UTC))


@pytest.fixture
def prices():
    return {"AAPL": 100.0, "MSFT": 50.0}


@pytest.fixture
def broker(prices):
    return FakeBroker(1000.0, prices.__getitem__, lambda: CLOCK)


def test_submit_records_an_accepted_order_that_is_not_filled_yet(broker):
    order = broker.submit(OrderIntent("AAPL", "buy", "c1", notional=250.0))
    assert order.status == "accepted" and order.submitted_at == NOW
    assert broker.list_open_orders() == [order]
    assert broker.get_order("c1") == order
    assert broker.get_account().cash == 1000.0


def test_get_order_unknown_is_none(broker):
    assert broker.get_order("nope") is None


def test_submit_is_idempotent_by_client_order_id(broker):
    first = broker.submit(OrderIntent("AAPL", "buy", "c1", notional=100.0))
    second = broker.submit(OrderIntent("AAPL", "buy", "c1", notional=100.0))
    assert first == second
    assert len(broker.list_open_orders()) == 1


def test_fill_buy_by_notional_is_fractional_and_updates_cash_and_positions(broker):
    broker.submit(OrderIntent("AAPL", "buy", "c1", notional=250.0))
    filled = broker.fill_pending()
    assert filled[0].status == "filled" and filled[0].filled_qty == 2.5 and filled[0].filled_avg_price == 100.0
    account = broker.get_account()
    assert account.cash == 750.0
    assert account.positions["AAPL"].qty == 2.5 and account.positions["AAPL"].avg_entry_price == 100.0
    assert account.positions["AAPL"].market_value == 250.0
    assert account.equity == 1000.0
    assert broker.list_open_orders() == []


def test_equity_marks_positions_at_the_current_price(broker, prices):
    broker.submit(OrderIntent("AAPL", "buy", "c1", qty=4))
    broker.fill_pending()
    prices["AAPL"] = 110.0
    account = broker.get_account()
    assert account.cash == 600.0
    assert account.equity == 600.0 + 4 * 110.0


def test_last_equity_is_settable(broker):
    assert broker.get_account().last_equity == 1000.0
    broker.last_equity = 1200.0
    assert broker.get_account().last_equity == 1200.0


def test_second_buy_averages_the_entry_price(broker, prices):
    broker.submit(OrderIntent("AAPL", "buy", "c1", qty=1))
    broker.fill_pending()
    prices["AAPL"] = 120.0
    broker.submit(OrderIntent("AAPL", "buy", "c2", qty=1))
    broker.fill_pending()
    position = broker.get_account().positions["AAPL"]
    assert position.qty == 2.0 and position.avg_entry_price == 110.0


def test_sell_reduces_then_removes_the_position(broker):
    broker.submit(OrderIntent("AAPL", "buy", "c1", qty=4))
    broker.fill_pending()
    broker.submit(OrderIntent("AAPL", "sell", "c2", qty=1))
    broker.fill_pending()
    assert broker.get_account().positions["AAPL"].qty == 3.0
    broker.submit(OrderIntent("AAPL", "sell", "c3", qty=3))
    broker.fill_pending()
    account = broker.get_account()
    assert account.positions == {} and account.cash == 1000.0


def test_oversell_and_overspend_are_rejected_at_fill(broker):
    broker.submit(OrderIntent("AAPL", "sell", "s", qty=1))
    broker.submit(OrderIntent("AAPL", "buy", "b", notional=5000.0))
    broker.fill_pending()
    assert broker.get_order("s").status == "rejected"
    assert broker.get_order("b").status == "rejected"
    assert broker.get_account().cash == 1000.0 and broker.get_account().positions == {}


def test_filled_orders_are_not_filled_twice(broker):
    broker.submit(OrderIntent("AAPL", "buy", "c1", qty=1))
    broker.fill_pending()
    assert broker.fill_pending() == []
    assert broker.get_account().cash == 900.0


def test_cancel_all_orders_cancels_open_orders_only(broker):
    broker.submit(OrderIntent("AAPL", "buy", "c1", qty=1))
    broker.fill_pending()
    broker.submit(OrderIntent("MSFT", "buy", "c2", qty=1))
    broker.cancel_all_orders()
    assert broker.get_order("c2").status == "canceled"
    assert broker.get_order("c1").status == "filled"
    assert broker.list_open_orders() == []


def test_close_all_positions_cancels_then_sells_everything_on_the_next_fill(broker):
    broker.submit(OrderIntent("AAPL", "buy", "c1", qty=2))
    broker.fill_pending()
    broker.submit(OrderIntent("MSFT", "buy", "c2", qty=1))
    broker.close_all_positions()
    assert broker.get_order("c2").status == "canceled"
    assert [o.side for o in broker.list_open_orders()] == ["sell"]
    broker.fill_pending()
    account = broker.get_account()
    assert account.positions == {} and account.cash == 1000.0


def test_clock_comes_from_the_injected_callable(broker):
    assert broker.get_clock() == CLOCK


def test_failure_before_creation_creates_nothing(broker):
    broker.fail_next_submit(OrderRejected("no"))
    with pytest.raises(OrderRejected):
        broker.submit(OrderIntent("AAPL", "buy", "c1", qty=1))
    assert broker.get_order("c1") is None
    assert broker.submit(OrderIntent("AAPL", "buy", "c1", qty=1)).status == "accepted"


def test_failure_after_creation_leaves_the_order_and_the_retry_finds_it(broker):
    broker.fail_next_submit(BrokerUnavailable("timeout"), after_create=True)
    with pytest.raises(BrokerUnavailable):
        broker.submit(OrderIntent("AAPL", "buy", "c1", qty=1))
    assert broker.get_order("c1") is not None
    broker.submit(OrderIntent("AAPL", "buy", "c1", qty=1))
    assert len(broker.list_open_orders()) == 1


def test_failures_are_consumed_in_order_and_only_once(broker):
    broker.fail_next_submit(BrokerUnavailable("1"))
    broker.fail_next_submit(OrderRejected("2"))
    with pytest.raises(BrokerUnavailable):
        broker.submit(OrderIntent("AAPL", "buy", "a", qty=1))
    with pytest.raises(OrderRejected):
        broker.submit(OrderIntent("AAPL", "buy", "a", qty=1))
    broker.submit(OrderIntent("AAPL", "buy", "a", qty=1))
