import copy
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from investiq.live.types import AccountSnapshot, OrderIntent, Position
from investiq.risk import RiskLimits, RiskManager
from investiq.settings import Settings

PRICES = {"AAA": 100.0, "BBB": 50.0, "CCC": 10.0}


def limits(**overrides) -> RiskLimits:
    base = dict(
        max_position_pct=10.0,
        max_gross_exposure_pct=50.0,
        max_order_notional=20_000.0,
        max_orders_per_day=10,
        max_daily_loss_pct=5.0,
        allowed_symbols=("AAA", "BBB", "CCC"),
    )
    base.update(overrides)
    return RiskLimits(**base)


def account(equity=100_000.0, cash=100_000.0, last_equity=100_000.0, positions=None) -> AccountSnapshot:
    return AccountSnapshot(
        timestamp=datetime(2026, 1, 5, 15, 0, tzinfo=timezone.utc),
        equity=equity,
        cash=cash,
        buying_power=cash,
        last_equity=last_equity,
        positions=positions or {},
    )


def pos(symbol: str, qty: float, price: float) -> Position:
    return Position(symbol=symbol, qty=qty, market_value=qty * price, avg_entry_price=price)


def buy(symbol="AAA", notional=None, qty=None, cid="b1") -> OrderIntent:
    if notional is None and qty is None:
        notional = 1000.0
    return OrderIntent(symbol, "buy", cid, notional=notional, qty=qty)


def sell(symbol="AAA", notional=None, qty=None, cid="s1") -> OrderIntent:
    if notional is None and qty is None:
        notional = 1000.0
    return OrderIntent(symbol, "sell", cid, notional=notional, qty=qty)


def run(intents, acct=None, lim=None, prices=None, orders_today=0):
    return RiskManager(lim or limits()).check(intents, acct or account(), prices or PRICES, orders_today)


def reasons(decision) -> list[str]:
    return [r for _, r in decision.blocked]


def test_allowlist_blocks_unknown_symbol():
    d = run([buy("ZZZ", 1000.0)], prices={**PRICES, "ZZZ": 10.0})
    assert d.approved == []
    assert "ZZZ" in reasons(d)[0] and "allowed symbols" in reasons(d)[0]
    assert run([buy("AAA", 1000.0)]).approved


def test_allowlist_is_case_insensitive():
    assert run([buy("aaa", 1000.0)], prices={"aaa": 100.0}).approved


@pytest.mark.parametrize("price", [None, 0.0, -1.0, float("nan")])
def test_missing_or_bad_price_blocks_only_that_intent(price):
    prices = {"BBB": 50.0}
    if price is not None:
        prices["AAA"] = price
    d = run([buy("AAA", 1000.0, cid="a"), buy("BBB", 1000.0, cid="b")], prices=prices)
    assert [i.client_order_id for i in d.approved] == ["b"]
    assert [i.client_order_id for i, _ in d.blocked] == ["a"]
    assert "no positive price" in reasons(d)[0]


def test_max_order_notional_boundary():
    lim = limits(max_order_notional=5000.0)
    assert run([buy(notional=5000.0)], lim=lim).approved
    d = run([buy(notional=5000.01)], lim=lim)
    assert d.approved == [] and "max order notional 5000.00" in reasons(d)[0]
    assert "5000.01" in reasons(d)[0]


def test_max_order_notional_uses_qty_times_price():
    lim = limits(max_order_notional=5000.0)
    assert run([buy(qty=50.0)], lim=lim).approved  # 50 * 100 = 5000
    assert run([buy(qty=50.0001)], lim=lim).approved == []


def test_sell_more_than_held_blocked():
    acct = account(positions={"AAA": pos("AAA", 10.0, 100.0)})
    assert run([sell(qty=10.0)], acct=acct).approved
    assert run([sell(notional=1000.0)], acct=acct).approved
    d = run([sell(notional=1000.01)], acct=acct)
    assert d.approved == [] and "exceeds held position" in reasons(d)[0]
    assert run([sell(qty=10.01)], acct=acct).approved == []


def test_sell_without_position_blocked_unless_allow_short():
    assert run([sell(notional=1000.0)]).approved == []
    d = run([sell(notional=1000.0)], lim=limits(allow_short=True))
    assert len(d.approved) == 1


def test_sell_twice_cannot_exceed_held_position():
    acct = account(positions={"AAA": pos("AAA", 10.0, 100.0)})
    d = run([sell(notional=600.0, cid="s1"), sell(notional=600.0, cid="s2")], acct=acct)
    assert [i.client_order_id for i in d.approved] == ["s1"]
    assert [i.client_order_id for i, _ in d.blocked] == ["s2"]


def test_max_position_pct_boundary():
    assert run([buy(notional=10_000.0)]).approved  # exactly 10% of 100k
    d = run([buy(notional=10_000.01)])
    assert d.approved == []
    assert "max position 10%" in reasons(d)[0] and "10000.01" in reasons(d)[0]


def test_max_position_pct_counts_existing_holding():
    acct = account(cash=95_000.0, positions={"AAA": pos("AAA", 50.0, 100.0)})  # 5000 held
    assert run([buy(notional=5000.0)], acct=acct).approved
    assert run([buy(notional=5000.01)], acct=acct).approved == []


def test_max_gross_exposure_pct_boundary():
    # Two held positions of 10000 each = 20% gross; limit 30% leaves exactly 10000 of room.
    held = {"AAA": pos("AAA", 100.0, 100.0), "BBB": pos("BBB", 200.0, 50.0)}
    acct = account(cash=80_000.0, positions=held)
    lim = limits(max_gross_exposure_pct=30.0, max_position_pct=20.0)
    assert run([buy("CCC", 10_000.0)], acct=acct, lim=lim).approved  # gross 30% exactly
    d = run([buy("CCC", 10_000.01)], acct=acct, lim=lim)
    assert d.approved == [] and "max gross exposure 30%" in reasons(d)[0]


def test_buy_above_cash_blocked():
    acct = account(equity=100_000.0, cash=5000.0)
    assert run([buy(notional=5000.0)], acct=acct).approved
    d = run([buy(notional=5000.01)], acct=acct)
    assert d.approved == [] and "projected cash 5000.00" in reasons(d)[0]


def test_max_orders_per_day_boundary():
    lim = limits(max_orders_per_day=3)
    assert run([buy()], lim=lim, orders_today=2).approved
    d = run([buy()], lim=lim, orders_today=3)
    assert d.approved == [] and "max orders per day 3" in reasons(d)[0]


def test_max_orders_per_day_counts_approvals_in_batch():
    lim = limits(max_orders_per_day=3)
    d = run([buy("AAA", cid="1"), buy("BBB", cid="2"), buy("CCC", cid="3")], lim=lim, orders_today=1)
    assert [i.client_order_id for i in d.approved] == ["1", "2"]
    assert [i.client_order_id for i, _ in d.blocked] == ["3"]


def test_blocked_intents_do_not_count_against_order_limit():
    lim = limits(max_orders_per_day=1, max_order_notional=1000.0)
    d = run([buy("AAA", 5000.0, cid="big"), buy("BBB", 1000.0, cid="ok")], lim=lim)
    assert [i.client_order_id for i in d.approved] == ["ok"]


def test_daily_loss_halt_boundary():
    # -5% exactly halts; just above does not.
    d = run([buy()], acct=account(equity=95_000.0, cash=95_000.0))
    assert d.halt
    d = run([buy()], acct=account(equity=95_000.01, cash=95_000.0))
    assert not d.halt and d.approved


def test_daily_loss_halt_blocks_everything_including_sells():
    acct = account(equity=90_000.0, cash=80_000.0, positions={"AAA": pos("AAA", 100.0, 100.0)})
    d = run([sell(notional=500.0), buy("BBB", 500.0)], acct=acct)
    assert d.halt and d.approved == []
    assert len(d.blocked) == 2
    assert d.halt_reason and "daily loss halt" in d.halt_reason and "-10.00%" in d.halt_reason
    assert all(r == d.halt_reason for r in reasons(d))


def test_halt_with_no_intents_still_reports_halt():
    d = run([], acct=account(equity=90_000.0))
    assert d.halt and d.halt_reason


def test_gain_or_unknown_last_equity_does_not_halt():
    assert not run([buy()], acct=account(equity=120_000.0, cash=120_000.0)).halt
    assert not run([buy()], acct=account(last_equity=0.0)).halt


def test_sells_first_frees_room_for_buy():
    # 45% gross held; max 50%. A 10% buy alone breaches gross, but selling 10% first makes room.
    held = {"AAA": pos("AAA", 300.0, 100.0), "BBB": pos("BBB", 300.0, 50.0)}  # 30000 + 15000
    acct = account(cash=55_000.0, positions=held)
    lim = limits(max_position_pct=40.0, max_order_notional=50_000.0)
    big_buy = buy("CCC", 10_000.0, cid="buy")
    alone = run([big_buy], acct=acct, lim=lim)
    assert alone.approved == [] and "gross exposure" in reasons(alone)[0]

    # buy listed BEFORE the sell in the input; the sell is still processed first.
    d = run([big_buy, sell("AAA", 10_000.0, cid="sell")], acct=acct, lim=lim)
    assert [i.client_order_id for i in d.approved] == ["sell", "buy"]
    assert d.blocked == []


def test_sells_free_cash_for_buy():
    acct = account(cash=0.0, positions={"AAA": pos("AAA", 100.0, 100.0)})
    assert run([buy("BBB", 5000.0)], acct=acct).approved == []
    d = run([buy("BBB", 5000.0, cid="b"), sell("AAA", 5000.0, cid="s")], acct=acct)
    assert [i.client_order_id for i in d.approved] == ["s", "b"]


def test_cumulative_exposure_second_buy_blocked():
    # Each buy fits (10% position, 6% + ... gross), together they exceed 15% gross.
    lim = limits(max_gross_exposure_pct=15.0)
    first, second = buy("AAA", 8000.0, cid="1"), buy("BBB", 8000.0, cid="2")
    assert run([first], lim=lim).approved and run([second], lim=lim).approved
    d = run([first, second], lim=lim)
    assert [i.client_order_id for i in d.approved] == ["1"]
    assert [i.client_order_id for i, _ in d.blocked] == ["2"]
    assert "projected gross exposure 16000.00" in reasons(d)[0]


def test_cumulative_position_and_cash():
    d = run([buy("AAA", 6000.0, cid="1"), buy("AAA", 6000.0, cid="2")])
    assert [i.client_order_id for i in d.approved] == ["1"]
    assert "max position" in reasons(d)[0]

    acct = account(equity=100_000.0, cash=8000.0)
    d = run([buy("AAA", 5000.0, cid="1"), buy("BBB", 5000.0, cid="2")], acct=acct)
    assert [i.client_order_id for i in d.approved] == ["1"]
    assert "projected cash 3000.00" in reasons(d)[0]


def test_blocked_intents_are_not_resized():
    d = run([buy(notional=25_000.0)])
    assert d.approved == []
    assert d.blocked[0][0].notional == 25_000.0


def test_from_settings_builds_limits():
    s = Settings(
        _env_file=None,
        RISK_MAX_POSITION_PCT=10,
        RISK_MAX_GROSS_EXPOSURE_PCT=50,
        RISK_MAX_ORDER_NOTIONAL=2000,
        RISK_MAX_ORDERS_PER_DAY=20,
        RISK_MAX_DAILY_LOSS_PCT=3,
        RISK_ALLOWED_SYMBOLS="spy, qqq",
    )
    lim = RiskLimits.from_settings(s)
    assert lim == RiskLimits(10, 50, 2000, 20, 3, ("SPY", "QQQ"), allow_short=False)


def test_from_settings_names_every_unset_limit(monkeypatch):
    for name in (
        "RISK_MAX_POSITION_PCT",
        "RISK_MAX_GROSS_EXPOSURE_PCT",
        "RISK_MAX_ORDER_NOTIONAL",
        "RISK_MAX_ORDERS_PER_DAY",
        "RISK_MAX_DAILY_LOSS_PCT",
        "RISK_ALLOWED_SYMBOLS",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError) as exc:
        RiskLimits.from_settings(Settings(_env_file=None, RISK_MAX_ORDER_NOTIONAL=2000))
    msg = str(exc.value)
    for name in (
        "RISK_MAX_POSITION_PCT",
        "RISK_MAX_GROSS_EXPOSURE_PCT",
        "RISK_MAX_ORDERS_PER_DAY",
        "RISK_MAX_DAILY_LOSS_PCT",
        "RISK_ALLOWED_SYMBOLS",
    ):
        assert name in msg
    assert "RISK_MAX_ORDER_NOTIONAL" not in msg


def test_check_is_pure_and_does_not_mutate_inputs():
    acct = account(positions={"AAA": pos("AAA", 10.0, 100.0)})
    intents = [buy("BBB", 1000.0, cid="b"), sell("AAA", 500.0, cid="s")]
    prices = dict(PRICES)
    snapshot = copy.deepcopy((acct, intents, prices))
    manager = RiskManager(limits())
    first = manager.check(intents, acct, prices, 0)
    second = manager.check(intents, acct, prices, 0)
    assert first == second
    assert (acct, intents, prices) == snapshot
    assert manager.limits == limits()


def test_limits_are_frozen():
    with pytest.raises(Exception):
        replace(limits(), max_position_pct=1.0).max_position_pct = 2.0
