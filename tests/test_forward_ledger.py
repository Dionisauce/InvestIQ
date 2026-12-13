"""Tests for the forward-test paper ledger. Offline, synthetic panels only."""

import dataclasses
from datetime import date

import numpy as np
import pandas as pd
import pytest

from investiq.backtest import CostModel, simulate
from investiq.forward import BotState, catch_up, index_bot, new_bot, step_day

SYMBOLS = ("AAA", "BBB", "CCC")
COSTS = CostModel(commission_bps=2.0, slippage_bps=5.0, min_commission=0.01)


def panel(n=60, seed=7):
    """Random-walk closes; each open is the previous close plus a small gap."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 3)), axis=0)), index=idx, columns=list(SYMBOLS))
    open_ = close.shift(1).fillna(close.iloc[0]) * (1 + rng.normal(0, 0.003, (n, 3)))
    return open_, close


def weights_path(index, seed=11):
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(4), size=len(index))[:, :3]  # 4th component = cash, so row sums <= 1
    return pd.DataFrame(w, index=index, columns=list(SYMBOLS))


def lookup(weights):
    return lambda history: weights.loc[history.index[-1]].to_dict()


def approx(x):
    return pytest.approx(x, rel=1e-9, abs=1e-9)


def test_parity_with_simulate():
    # Alignment: simulate's bar 0 only marks and holds the first weights row; the ledger's first day does the same
    # (records initial_cash, decides). Both then fill row t-1 at bar t's open, so bar k matches bar k exactly.
    open_, close = panel()
    weights = weights_path(close.index)
    ref = simulate(open_, close, weights, 10_000.0, COSTS)
    state = catch_up(new_bot("p", SYMBOLS, 10_000.0, COSTS), open_, close, lookup(weights))
    assert [d for d, _ in state.history] == [t.date() for t in close.index]
    assert np.array([e for _, e in state.history]) == approx(ref.equity.to_numpy())
    assert state.cash == approx(ref.cash.iloc[-1])
    assert [state.shares[s] for s in SYMBOLS] == approx(ref.positions.iloc[-1].to_numpy())
    assert (ref.trades["symbol"].nunique() == 3) and len(ref.trades) > 30  # the comparison really traded


def test_parity_with_simulate_when_most_days_keep_positions():
    """NaN rows (no decision) and NaN cells (keep that symbol) must mean "keep", exactly as in `simulate`."""
    open_, close = panel()
    rng = np.random.default_rng(3)
    weights = weights_path(close.index)
    weights[rng.random(len(weights)) < 0.7] = np.nan  # most days: no decision at all
    partial = rng.random(weights.shape) < 0.15
    weights = weights.mask(partial)  # some days: keep one symbol, re-target the others
    ref = simulate(open_, close, weights, 10_000.0, COSTS)
    keep = lambda history: weights.loc[history.index[-1]].dropna().to_dict()  # noqa: E731
    state = catch_up(new_bot("k", SYMBOLS, 10_000.0, COSTS), open_, close, keep)
    assert np.array([e for _, e in state.history]) == approx(ref.equity.to_numpy())
    assert [state.shares[s] for s in SYMBOLS] == approx(ref.positions.iloc[-1].to_numpy())


def test_idempotent():
    open_, close = panel(20)
    weights = weights_path(close.index)
    once = catch_up(new_bot("i", SYMBOLS, 10_000.0, COSTS), open_, close, lookup(weights))
    assert catch_up(once, open_, close, lookup(weights)) == once
    day = once.history[3][0]
    assert step_day(once, day, {}, {}, {}, lambda: pytest.fail("decide must not run")) is once
    assert step_day(once, once.last_date, {}, {}, {}, lambda: pytest.fail("decide must not run")) is once


def test_catch_up_equals_daily_stepping():
    open_, close = panel(25)
    weights = weights_path(close.index)
    decide = lookup(weights)
    base = catch_up(new_bot("c", SYMBOLS, 10_000.0, COSTS), open_.iloc[:20], close.iloc[:20], decide)
    caught = catch_up(base, open_, close, decide)
    daily = base
    for k in range(20, 25):
        daily = step_day(
            daily,
            close.index[k].date(),
            open_.iloc[k].to_dict(),
            close.iloc[k].to_dict(),
            close.iloc[k - 1].to_dict(),
            lambda k=k: decide(close.iloc[: k + 1]),
        )
    assert len(caught.history) == 25
    assert caught == daily


def _run_with_readjustment(factor_hist, split_pos=30):
    """Run to `split_pos - 1`, then re-download with the past of AAA divided by `factor_hist`; run on to the end."""
    open_, close = panel(40)
    decide = lambda history: {"AAA": 0.6, "BBB": 0.2}  # noqa: E731
    plain = catch_up(new_bot("s", SYMBOLS, 10_000.0, COSTS), open_, close, decide)
    early = catch_up(new_bot("s", SYMBOLS, 10_000.0, COSTS), open_.iloc[:split_pos], close.iloc[:split_pos], decide)
    open_b, close_b = open_.copy(), close.copy()
    open_b.loc[:, "AAA"] /= factor_hist
    close_b.loc[:, "AAA"] /= factor_hist
    return plain, early, catch_up(early, open_b, close_b, decide)


def test_split_rescale_keeps_equity_continuous():
    # AAA splits 2:1 on day 30: the re-downloaded history halves ALL past AAA prices. Post-split raw prices stay
    # "halved too" in this frame, so the whole AAA column is halved; the no-split run is the reference.
    plain, early, split = _run_with_readjustment(2.0)
    assert early.shares["AAA"] > 0
    assert split.shares["AAA"] > 0
    eq_plain = np.array([e for _, e in plain.history])
    eq_split = np.array([e for _, e in split.history])
    assert eq_split == approx(eq_plain)  # equal everywhere, hence no jump on the split day
    assert split.history[:30] == early.history  # the past is never rewritten


def test_dividend_rescale_factor_and_continuity():
    # A 1% dividend back-adjusts past prices by 0.99: factor = 1 / 0.99 = 1.010101..., value of the position unchanged.
    state = dataclasses.replace(
        new_bot("d", ("AAA",), 10_000.0, CostModel(slippage_bps=0.0)),
        last_date=date(2024, 3, 1),
        cash=0.0,
        shares={"AAA": 100.0},
        pending={"AAA": 1.0},
        last_close={"AAA": 100.0},
        history=((date(2024, 3, 1), 10_000.0),),
    )
    nxt = step_day(state, date(2024, 3, 4), {"AAA": 99.0}, {"AAA": 99.0}, {"AAA": 99.0}, lambda: {"AAA": 1.0})
    assert nxt.shares["AAA"] == approx(100.0 / 0.99)
    assert nxt.shares["AAA"] / 100.0 == pytest.approx(1.0101, abs=1e-4)
    assert nxt.history[-1][1] == approx(10_000.0)  # flat day, no jump


def test_tiny_adjustment_is_not_rescaled():
    state = catch_up(new_bot("t", ("AAA",), 1_000.0), *_single(), lambda h: {"AAA": 1.0})
    shares = state.shares["AAA"]
    nxt = step_day(
        state, date(2030, 1, 1), {"AAA": 100.0}, {"AAA": 100.0}, {"AAA": state.last_close["AAA"] * (1 + 1e-8)},
        lambda: {"AAA": 1.0},
    )  # fmt: skip
    assert nxt.shares["AAA"] == shares


def _single():
    idx = pd.bdate_range("2024-01-02", periods=5)
    frame = pd.DataFrame({"AAA": [100.0, 101.0, 102.0, 101.5, 103.0]}, index=idx)
    return frame, frame


def test_nan_close_keeps_last_price():
    open_, close = panel(10)
    decide = lambda history: {"AAA": 0.5, "BBB": 0.5}  # noqa: E731
    before = catch_up(new_bot("n", SYMBOLS, 10_000.0, COSTS), open_.iloc[:9], close.iloc[:9], decide)
    nan_close = close.iloc[9].copy()
    nan_close["AAA"] = np.nan
    nan_open = open_.iloc[9].copy()
    nan_open["AAA"] = np.nan
    after = step_day(
        before, close.index[9].date(), nan_open.to_dict(), nan_close.to_dict(), close.iloc[8].to_dict(), lambda: {}
    )
    # AAA is not traded (NaN open) and marked at its last price; the others still trade
    assert after.shares["AAA"] == before.shares["AAA"]
    assert after.last_close["AAA"] == before.last_close["AAA"]
    expected = after.cash + sum(after.shares[s] * after.last_close[s] for s in SYMBOLS)
    assert after.history[-1][1] == approx(expected)
    assert after.pending == {}  # {} = no trade tomorrow (keep every position)


@pytest.mark.parametrize("decision", [{"AAA": -0.1}, {"AAA": 0.7, "BBB": 0.5}, {"ZZZ": 0.5}, {"AAA": float("nan")}])
def test_invalid_decisions_raise(decision):
    open_, close = panel(3)
    bot = new_bot("v", SYMBOLS)
    with pytest.raises(ValueError):
        catch_up(bot, open_, close, lambda history: decision)


def test_json_round_trip_exact():
    open_, close = panel(15)
    weights = weights_path(close.index)
    costs = CostModel(commission_bps=0.1 + 0.2, slippage_bps=1 / 3, min_commission=0.01)
    state = catch_up(new_bot("j", SYMBOLS, 12_345.678901234567, costs), open_, close, lookup(weights))
    text = state.to_json()
    back = BotState.from_json(text)
    assert back == state
    assert back.to_json() == text
    assert BotState.from_json(new_bot("e", ("X",)).to_json()) == new_bot("e", ("X",))


def test_index_bot_holds_dia_after_second_day():
    idx = pd.bdate_range("2024-01-02", periods=3)
    close = pd.DataFrame({"DIA": [100.0, 102.0, 101.0]}, index=idx)
    open_ = pd.DataFrame({"DIA": [100.0, 100.5, 102.0]}, index=idx)
    bot, decide = index_bot("idx")
    day1 = catch_up(bot, open_.iloc[:1], close.iloc[:1], decide)
    assert day1.shares["DIA"] == 0 and day1.pending == {"DIA": 1.0}  # deployed day: nothing filled yet
    day2 = catch_up(day1, open_.iloc[:2], close.iloc[:2], decide)
    assert day2.shares["DIA"] > 0 and day2.cash < 1e-6
    assert day2.shares["DIA"] * 102.0 == pytest.approx(day2.history[-1][1], rel=1e-9)
    assert day2.pending == {"DIA": 1.0}
