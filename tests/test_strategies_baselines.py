import numpy as np
import pandas as pd
import pytest

from investiq.backtest.sim import simulate
from investiq.strategies import BuyAndHold, PeriodicRebalance, Strategy, TrendFilter

INDEX = pd.bdate_range("2024-01-29", "2024-03-29")  # Jan 29 is a Monday; Feb 1 and Mar 1 start new months


def pos(date: str) -> int:
    return INDEX.get_loc(pd.Timestamp(date))


def prices(**starts: str | None) -> pd.DataFrame:
    """Rising closes per symbol; NaN before the given start date (None = from the first row)."""
    close = pd.DataFrame({s: np.linspace(100, 120, len(INDEX)) for s in starts}, index=INDEX)
    for symbol, start in starts.items():
        if start:
            close.loc[close.index < pd.Timestamp(start), symbol] = np.nan
    return close


def non_nan_rows(weights: pd.DataFrame) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in weights.index[weights.notna().any(axis=1)]]


def test_strategies_satisfy_protocol():
    for s in (BuyAndHold({"A": 1.0}), PeriodicRebalance(), TrendFilter({"A": 1.0})):
        assert isinstance(s.name, str) and s.name
        strategy: Strategy = s  # noqa: F841  (structural typing check)


def test_buy_and_hold_waits_for_every_symbol_then_goes_quiet():
    close = prices(A=None, B=None, C="2024-02-12")
    w = BuyAndHold({"A": 0.5, "C": 0.5}).target_weights(close)
    assert w.index.equals(close.index) and w.columns.equals(close.columns)
    assert non_nan_rows(w) == ["2024-02-12"]
    assert w.loc["2024-02-12"].tolist() == [0.5, 0.0, 0.5]  # B is not listed: weight 0
    assert w.drop(index=pd.Timestamp("2024-02-12")).isna().all().all()


def test_buy_and_hold_never_ready_is_all_nan():
    close = prices(A=None, C="2024-06-01")  # C never has a price in range
    assert BuyAndHold({"A": 0.5, "C": 0.5}).target_weights(close).isna().all().all()


def test_periodic_rebalance_equal_weight_with_late_symbol():
    close = prices(A=None, B=None, C="2024-02-12")
    w = PeriodicRebalance().target_weights(close)
    assert non_nan_rows(w) == ["2024-01-29", "2024-02-01", "2024-03-01"]
    assert w.loc["2024-01-29"].tolist() == [0.5, 0.5, 0.0]  # C has no price yet: renormalised over A, B
    assert w.loc["2024-02-01"].tolist() == [0.5, 0.5, 0.0]
    assert w.loc["2024-03-01"].tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    assert w.drop(index=w.index[w.notna().any(axis=1)]).isna().all().all()


def test_periodic_rebalance_custom_weights_keep_their_total():
    close = prices(A=None, B="2024-02-12", C=None)
    w = PeriodicRebalance({"A": 0.5, "B": 0.3}).target_weights(close)
    assert w.loc["2024-01-29"].tolist() == pytest.approx([0.8, 0.0, 0.0])  # B missing: A takes the 0.8 total
    assert w.loc["2024-03-01"].tolist() == pytest.approx([0.5, 0.3, 0.0])


def test_periodic_rebalance_before_any_price_is_zero_weights():
    close = prices(A="2024-02-12")
    w = PeriodicRebalance().target_weights(close)
    assert w.loc["2024-01-29"].tolist() == [0.0]
    assert w.loc["2024-03-01"].tolist() == [1.0]


def test_periodic_rebalance_quarterly():
    w = PeriodicRebalance(freq="QE").target_weights(random_close())
    assert non_nan_rows(w) == ["2023-01-02", "2023-04-03", "2023-07-03", "2023-10-02", "2024-01-01"]


def test_trend_filter_switches_on_and_off_at_the_right_bar():
    close = prices(A=None, B=None)
    close["B"] = np.linspace(120, 100, len(INDEX))  # always below its SMA...
    close.iloc[pos("2024-02-27") : pos("2024-03-01") + 1, 0] = [100.0, 102.0, 99.0, 95.0]  # A: peak, then falls
    close.iloc[pos("2024-03-01"), 1] = 200.0  # ...until B jumps above it on Mar 1
    w = TrendFilter({"A": 0.6, "B": 0.4}, lookback_bars=3).target_weights(close)
    assert non_nan_rows(w) == ["2024-01-29", "2024-02-01", "2024-03-01"]
    assert w.loc["2024-01-29"].tolist() == [0.0, 0.0]  # SMA undefined on row 0: cash
    assert w.loc["2024-02-01"].tolist() == [0.6, 0.0]  # A rising: on; B falling: off
    # Mar 1: A close 95 < mean(102, 99, 95) = 98.67 -> off; B 200 > mean(.., .., 200) -> on
    assert w.loc["2024-03-01"].tolist() == [0.0, 0.4]


def test_trend_filter_uses_strictly_above_and_includes_current_bar():
    flat = pd.DataFrame({"A": 100.0}, index=INDEX)
    assert (TrendFilter({"A": 1.0}, lookback_bars=5).target_weights(flat).dropna() == 0.0).all().all()
    rising = prices(A=None)
    # lookback 1: SMA is the close itself, never strictly above
    assert (TrendFilter({"A": 1.0}, lookback_bars=1).target_weights(rising).dropna() == 0.0).all().all()


def test_trend_filter_waits_for_a_full_window_per_symbol():
    close = prices(A=None, B="2024-02-20")
    w = TrendFilter(lookback_bars=3).target_weights(close)  # equal weight 0.5
    assert w.loc["2024-03-01"].tolist() == [0.5, 0.5]  # B has had 3 closes by Mar 1
    assert w.loc["2024-02-01"].tolist() == [0.5, 0.0]  # B: no close yet -> cash


@pytest.mark.parametrize("bad", [{}, {"Z": 1.0}, {"A": -0.1}, {"A": 0.7, "B": 0.4}])
@pytest.mark.parametrize("cls", [BuyAndHold, PeriodicRebalance, TrendFilter])
def test_weight_validation(cls, bad):
    with pytest.raises(ValueError):
        cls(bad).target_weights(prices(A=None, B=None))


def test_bad_parameters():
    with pytest.raises(ValueError, match="freq"):
        PeriodicRebalance(freq="D")
    with pytest.raises(ValueError, match="lookback"):
        TrendFilter(lookback_bars=0)


def random_close(n=300, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2023-01-02", periods=n)
    close = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (n, 3)), axis=0), index=index, columns=["A", "B", "C"]
    )
    close.iloc[:50, 2] = np.nan  # C lists late
    return close


STRATEGIES = {
    "buy_and_hold": lambda: BuyAndHold({"A": 0.4, "B": 0.3, "C": 0.3}),
    "rebalance": lambda: PeriodicRebalance(),
    "rebalance_custom": lambda: PeriodicRebalance({"A": 0.5, "C": 0.3}),
    "trend": lambda: TrendFilter({"A": 0.4, "B": 0.3, "C": 0.3}, lookback_bars=20),
}


@pytest.mark.parametrize("make", STRATEGIES.values(), ids=STRATEGIES.keys())
def test_no_lookahead_cutting_the_frame_never_changes_earlier_rows(make):
    strategy, close = make(), random_close()
    full = strategy.target_weights(close)
    rng = np.random.default_rng(11)
    cuts = set(rng.integers(1, len(close) + 1, size=10).tolist())
    cuts |= {i + 1 for i in np.flatnonzero(full.notna().any(axis=1))}  # cut right after every decision row
    for cut in sorted(cuts):
        part = strategy.target_weights(close.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut])


@pytest.mark.parametrize("make", STRATEGIES.values(), ids=STRATEGIES.keys())
def test_weights_are_valid_and_run_through_the_simulator(make):
    close = random_close()
    weights = make().target_weights(close)
    assert weights.index.equals(close.index) and weights.columns.equals(close.columns)
    assert (weights.dropna(how="all").fillna(0.0) >= 0).all().all()
    assert (weights.sum(axis=1) <= 1 + 1e-9).all()
    result = simulate(close, close, weights, 10_000.0)
    assert (result.equity > 0).all()
