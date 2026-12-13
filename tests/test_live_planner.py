from datetime import UTC, date, datetime

from investiq.live.planner import client_order_id, plan_orders
from investiq.live.types import AccountSnapshot, OrderIntent, Position

DAY = date(2025, 1, 6)
PRICES = {"AAPL": 100.0, "MSFT": 200.0, "SPY": 50.0, "NVDA": 400.0}


def account(positions, cash, last_equity=10_000.0):
    equity = cash + sum(p.market_value for p in positions.values())
    return AccountSnapshot(datetime(2025, 1, 6, 15, tzinfo=UTC), equity, cash, cash, last_equity, positions)


def held(symbol, qty):
    return Position(symbol, qty, qty * PRICES[symbol], PRICES[symbol])


def test_buy_partial_sell_full_exit_skip_and_missing_price():
    acct = account({"AAPL": held("AAPL", 20), "MSFT": held("MSFT", 10)}, cash=6000.0)  # equity 10000
    targets = {
        "AAPL": 0.10,  # worth 2000, wants 1000: sell 10 sh
        "MSFT": 0.0,  # full exit: sell all 10 sh
        "SPY": 0.30,  # buy 3000 notional
        "NVDA": 0.00005,  # wants 0.50: below the 1.0 minimum
        "XYZ": 0.20,  # no price
    }
    orders = plan_orders(targets, acct, PRICES, DAY)
    assert orders == [
        OrderIntent("AAPL", "sell", "iq-20250106-AAPL-sell", qty=10.0),
        OrderIntent("MSFT", "sell", "iq-20250106-MSFT-sell", qty=10.0),
        OrderIntent("SPY", "buy", "iq-20250106-SPY-buy", notional=3000.0),
    ]


def test_sells_come_first_even_when_listed_last():
    acct = account({"AAPL": held("AAPL", 50)}, cash=5000.0)  # equity 10000
    orders = plan_orders({"SPY": 0.2, "AAPL": 0.1}, acct, PRICES, DAY)
    assert [o.side for o in orders] == ["sell", "buy"]


def test_sell_is_capped_at_the_held_quantity():
    # A target far below the current value cannot sell more than is held (no short).
    acct = account({"AAPL": held("AAPL", 5)}, cash=9500.0)
    (sell,) = plan_orders({"AAPL": 0.0}, acct, PRICES, DAY)
    assert sell.qty == 5.0
    # Same-sized request for a symbol that is not held: nothing to sell.
    assert plan_orders({"MSFT": 0.0}, acct, PRICES, DAY) == []


def test_no_trade_when_already_on_target():
    acct = account({"AAPL": held("AAPL", 50)}, cash=5000.0)
    assert plan_orders({"AAPL": 0.5}, acct, PRICES, DAY) == []


def test_ids_are_deterministic_and_unique_per_side():
    acct = account({}, cash=10_000.0)
    first = plan_orders({"AAPL": 0.5, "SPY": 0.5}, acct, PRICES, DAY)
    second = plan_orders({"SPY": 0.5, "AAPL": 0.5}, acct, PRICES, DAY)
    assert first == second
    assert [o.client_order_id for o in first] == ["iq-20250106-AAPL-buy", "iq-20250106-SPY-buy"]
    assert client_order_id(date(2025, 1, 7), "AAPL", "sell") == "iq-20250107-AAPL-sell"


def test_min_trade_notional_is_configurable():
    acct = account({}, cash=10_000.0)
    assert plan_orders({"AAPL": 0.0005}, acct, PRICES, DAY, min_trade_notional=10.0) == []
    assert len(plan_orders({"AAPL": 0.0005}, acct, PRICES, DAY, min_trade_notional=1.0)) == 1
