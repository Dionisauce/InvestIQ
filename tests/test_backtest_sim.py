"""Tests for the shared execution simulator. Expected values are hand-computed."""

import numpy as np
import pandas as pd
import pytest

from investiq.backtest import CostModel, simulate

NAN = np.nan


def frame(rows, cols=("A",)):
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="D")
    return pd.DataFrame(rows, index=idx, columns=list(cols), dtype=float)


def col(values, name="A"):
    return frame([[v] for v in values], (name,))


def set_first(w, value):
    w = w.copy()
    w.iloc[0, 0] = value
    return w


def approx(x):
    return pytest.approx(x, rel=1e-9, abs=1e-9)


def test_all_nan_weights_keep_cash():
    o, c = col([10, 11, 12]), col([10, 11, 12])
    res = simulate(o, c, col([NAN, NAN, NAN]), 1000.0)
    assert (res.equity == 1000.0).all()
    assert (res.cash == 1000.0).all()
    assert (res.positions == 0).all().all()
    assert res.trades.empty
    assert list(res.trades.columns) == ["time", "symbol", "side", "shares", "fill_price", "notional", "cost"]


def test_buy_and_hold_no_commission():
    o, c = col([10, 20, 22, 24]), col([10, 21, 23, 25])
    res = simulate(o, c, col([1.0, NAN, NAN, NAN]), 1000.0, CostModel(0.0, 5.0))
    fill = 20 * 1.0005
    assert res.equity.iloc[-1] == approx(1000.0 * 25 / fill)
    assert res.positions["A"].iloc[-1] == approx(1000.0 / fill)
    assert res.cash.iloc[-1] == approx(0.0)
    assert res.equity.iloc[0] == 1000.0  # nothing filled on the decision bar


def test_buy_and_hold_with_commission_scales_buy_to_zero_cash():
    o, c = col([10, 20, 22, 24]), col([10, 21, 23, 25])
    res = simulate(o, c, col([1.0, NAN, NAN, NAN]), 1000.0, CostModel(10.0, 5.0))
    fill = 20 * 1.0005
    shares = 1000.0 / (fill * 1.001)
    assert res.positions["A"].iloc[-1] == approx(shares)
    assert res.cash.iloc[-1] >= 0.0
    assert res.cash.iloc[-1] == approx(0.0)
    assert res.equity.iloc[-1] == approx(shares * 25)
    t = res.trades.iloc[0]
    assert t["cost"] == approx(shares * (fill - 20) + shares * fill * 0.001)


def test_fill_uses_next_open_not_same_bar_close():
    o = col([10, 50, 50])
    c = col([10, 10, 10])  # close far from the next open
    res = simulate(o, c, col([1.0, NAN, NAN]), 1000.0, CostModel(0.0, 100.0))
    t = res.trades.iloc[0]
    assert t["time"] == o.index[1]
    assert t["fill_price"] == approx(50 * 1.01)
    assert t["shares"] == approx(1000.0 / (50 * 1.01))


def test_last_row_weights_are_never_executed():
    o, c = col([10, 11, 12]), col([10, 11, 12])
    res = simulate(o, c, col([NAN, NAN, 1.0]), 1000.0)
    assert res.trades.empty
    assert (res.equity == 1000.0).all()
    # the second-to-last row is executed at the last bar's open
    res = simulate(o, c, col([NAN, 1.0, NAN]), 1000.0, CostModel(0.0, 0.0))
    assert len(res.trades) == 1 and res.trades.iloc[0]["time"] == o.index[2]


def test_rebalance_two_symbols():
    cols = ("A", "B")
    o = frame([[10, 20], [10, 20], [12, 22], [12, 25]], cols)
    c = frame([[10, 20], [11, 21], [12, 23], [13, 26]], cols)
    w = frame([[0.5, 0.4], [0.2, 0.6], [NAN, NAN], [1.0, 0.0]], cols)
    res = simulate(o, c, w, 1000.0, CostModel(100.0, 0.0))  # 1% commission, no slippage

    # bar 1: E=1000, A 50 sh (500), B 20 sh (400), commission 9 -> cash 91
    assert res.cash.iloc[1] == approx(91.0)
    assert res.positions.iloc[1].tolist() == [50.0, 20.0]
    assert res.equity.iloc[1] == approx(91 + 50 * 11 + 20 * 21)

    # bar 2: E = 91 + 600 + 440 = 1131; A -> 0.2*1131/12 = 18.85 (sell 31.15 sh = 373.8, fee 3.738)
    # B -> 0.6*1131/22 (buy 238.6, fee 2.386)
    b_shares = 678.6 / 22
    assert res.positions.iloc[2]["A"] == approx(18.85)
    assert res.positions.iloc[2]["B"] == approx(b_shares)
    assert res.cash.iloc[2] == approx(91 + 373.8 - 3.738 - 238.6 - 2.386)
    assert res.equity.iloc[2] == approx(220.076 + 18.85 * 12 + b_shares * 23)

    # bar 3: last-row weights are not executed
    assert len(res.trades) == 4
    assert res.trades["side"].tolist() == ["buy", "buy", "sell", "buy"]
    assert res.equity.iloc[3] == approx(res.cash.iloc[2] + 18.85 * 13 + b_shares * 26)


def test_sells_execute_before_buys_when_cash_is_short():
    cols = ("A", "B")
    o = frame([[10, 20], [10, 20], [12, 20], [12, 20]], cols)
    c = o.copy()
    w = frame([[1.0, 0.0], [0.0, 1.0], [NAN, NAN], [NAN, NAN]], cols)
    res = simulate(o, c, w, 1000.0, CostModel(100.0, 0.0))
    # bar 1 buys A with all cash; bar 2: sell A first, then B buy is scaled to the proceeds.
    a_shares = 1000.0 / (10 * 1.01)  # 1% commission, no slippage: cash-scaled buy
    assert res.positions.iloc[1]["A"] == approx(a_shares)
    proceeds = a_shares * 12
    cash_after_sell = proceeds * 0.99
    e_open = proceeds  # cash 0 + A at open 12
    b_target = e_open / 20
    scale = cash_after_sell / (b_target * 20 * 1.01)
    assert res.positions.iloc[2]["A"] == 0.0
    assert res.positions.iloc[2]["B"] == approx(b_target * scale)
    assert res.cash.min() >= 0.0
    assert res.cash.iloc[2] == approx(0.0)
    assert res.trades[res.trades["time"] == o.index[2]]["side"].tolist() == ["sell", "buy"]


def test_trades_smaller_than_min_notional_are_skipped():
    o, c = col([10, 10, 10]), col([10, 10, 10])
    res = simulate(o, c, col([0.0005, NAN, NAN]), 1000.0, CostModel(0.0, 0.0), min_trade_notional=1.0)
    assert res.trades.empty
    res = simulate(o, c, col([0.0005, NAN, NAN]), 1000.0, CostModel(0.0, 0.0), min_trade_notional=0.1)
    assert len(res.trades) == 1


def test_nan_open_defers_trade_and_nan_close_marks_at_last_close():
    cols = ("A", "B")
    o = frame([[10, 20], [10, NAN], [10, 20], [10, 20]], cols)
    c = frame([[10, 20], [10, 20], [10, NAN], [10, 20]], cols)
    w = frame([[NAN, 0.5], [NAN, NAN], [NAN, NAN], [NAN, NAN]], cols)
    res = simulate(o, c, w, 1000.0, CostModel(0.0, 0.0))
    assert res.trades["time"].tolist() == [o.index[2]]  # bar 1 open is NaN -> carried to bar 2
    assert res.positions["B"].tolist() == [0.0, 0.0, 25.0, 25.0]
    assert res.equity.iloc[2] == approx(1000.0)  # B marked at last known close (20), not NaN
    assert res.equity.isna().sum() == 0


def test_short_selling_requires_flag_and_works():
    o, c = col([10, 10, 8]), col([10, 10, 8])
    w = col([-0.5, NAN, NAN])
    with pytest.raises(ValueError, match="allow_short"):
        simulate(o, c, w, 1000.0)
    res = simulate(o, c, w, 1000.0, CostModel(0.0, 0.0), allow_short=True)
    assert res.positions["A"].iloc[-1] == approx(-50.0)
    assert res.cash.iloc[-1] == approx(1500.0)
    assert res.equity.iloc[-1] == approx(1500.0 - 50 * 8)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda o, c, w: (o.iloc[:-1], c, w), "index"),
        (lambda o, c, w: (o, c, w.rename(columns={"A": "Z"})), "columns"),
        (lambda o, c, w: (o, c, w.iloc[::-1]), "index"),
        (lambda o, c, w: (o, c, set_first(w, -0.1)), "allow_short"),
        (lambda o, c, w: (o, c, set_first(w, 1.2)), "more than 1"),
    ],
)
def test_validation_errors(mutate, match):
    o, c, w = col([10, 11, 12]), col([10, 11, 12]), col([0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match=match):
        simulate(*mutate(o, c, w), 1000.0)


def test_validation_rejects_row_sum_above_one_across_symbols():
    cols = ("A", "B")
    o = frame([[10, 10]] * 3, cols)
    w = frame([[0.6, 0.6], [0, 0], [0, 0]], cols)
    with pytest.raises(ValueError, match="more than 1"):
        simulate(o, o, w, 1000.0)


def test_cash_identity_and_trade_costs_on_random_fixture():
    rng = np.random.default_rng(7)
    n, cols = 60, ("A", "B", "C")
    base = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, 3)), axis=0))
    o = frame(base * (1 + rng.normal(0, 0.005, (n, 3))), cols)
    c = frame(base * (1 + rng.normal(0, 0.005, (n, 3))), cols)
    raw = rng.dirichlet(np.ones(4), size=n)[:, :3]  # row sums <= 1
    raw[rng.random((n, 3)) < 0.4] = NAN
    w = frame(raw, cols)
    costs = CostModel(commission_bps=10.0, slippage_bps=5.0, min_commission=0.5)
    res = simulate(o, c, w, 10_000.0, costs)

    tr = res.trades
    assert len(tr) > 20 and {"buy", "sell"} <= set(tr["side"])
    buys, sells = tr[tr["side"] == "buy"], tr[tr["side"] == "sell"]
    raw_open = np.array([o.at[t, s] for t, s in zip(tr["time"], tr["symbol"])])
    slip_cost = tr["shares"].to_numpy() * np.abs(tr["fill_price"].to_numpy() - raw_open)
    commission = np.maximum(0.5, tr["notional"].to_numpy() * 10 / 1e4)
    assert tr["cost"].to_numpy() == pytest.approx(slip_cost + commission, rel=1e-9)
    assert (tr["fill_price"][tr["side"] == "buy"].to_numpy()
            == pytest.approx(raw_open[(tr["side"] == "buy").to_numpy()] * 1.0005, rel=1e-12))

    expected_cash = 10_000.0 - buys["notional"].sum() + sells["notional"].sum() - commission.sum()
    assert res.cash.iloc[-1] == pytest.approx(expected_cash, rel=1e-9)
    assert (res.cash >= 0).all()
    last_close = c.iloc[-1]
    held = (res.positions.iloc[-1] * last_close).sum()
    assert res.equity.iloc[-1] == pytest.approx(res.cash.iloc[-1] + held, rel=1e-9)
