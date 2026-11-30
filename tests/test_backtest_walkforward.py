import numpy as np
import pandas as pd
import pytest

from investiq.backtest.sim import CostModel
from investiq.backtest.walkforward import (
    BASELINES,
    Fold,
    folds_markdown,
    make_folds,
    run_walk_forward,
)
from investiq.data.dataset import Panel

SYMBOLS = ["AAA", "BBB", "SPY"]


def make_panel(start="2020-01-01", end="2023-12-29", seed=0) -> Panel:
    index = pd.bdate_range(start, end, name="t")
    rng = np.random.default_rng(seed)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (len(index), len(SYMBOLS))), axis=0)),
        index=index,
        columns=SYMBOLS,
    )
    open_ = close.shift(1).fillna(close.iloc[0]) * (1 + rng.normal(0, 0.002, close.shape))
    fields = {"open": open_, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": close * 0 + 1000}
    return Panel("1D", fields)


COSTS = CostModel(commission_bps=0.0, slippage_bps=5.0)


def run(factories, panel=None, initial_cash=10_000.0, benchmark=None):
    panel = panel or make_panel()
    folds = make_folds(panel.index)
    return run_walk_forward(factories, panel, folds, COSTS, initial_cash, 252, benchmark)


# ---- make_folds -----------------------------------------------------------------------------------------------


def test_make_folds_exact_boundaries_on_five_years():
    folds = make_folds(pd.bdate_range("2020-01-01", "2024-12-31"))
    ts = pd.Timestamp
    assert folds == [
        Fold(ts("2020-01-01"), ts("2022-01-01"), ts("2022-01-01"), ts("2022-07-01")),
        Fold(ts("2020-07-01"), ts("2022-07-01"), ts("2022-07-01"), ts("2023-01-01")),
        Fold(ts("2021-01-01"), ts("2023-01-01"), ts("2023-01-01"), ts("2023-07-01")),
        Fold(ts("2021-07-01"), ts("2023-07-01"), ts("2023-07-01"), ts("2024-01-01")),
        Fold(ts("2022-01-01"), ts("2024-01-01"), ts("2024-01-01"), ts("2024-07-01")),
        Fold(ts("2022-07-01"), ts("2024-07-01"), ts("2024-07-01"), ts("2025-01-01")),
    ]


def test_test_windows_do_not_overlap_and_train_precedes_test():
    folds = make_folds(pd.bdate_range("2020-01-01", "2024-12-31"))
    for fold in folds:
        assert fold.train_start < fold.train_end <= fold.test_start < fold.test_end
    for a, b in zip(folds, folds[1:], strict=False):
        assert a.test_end <= b.test_start


def test_make_folds_drops_a_final_window_with_too_few_bars():
    folds = make_folds(pd.bdate_range("2020-01-01", "2024-07-10"))  # only 8 bars in the last window
    assert len(folds) == 5
    assert folds[-1].test_end == pd.Timestamp("2024-07-01")


def test_make_folds_short_index_gives_no_folds_and_bad_steps_raise():
    assert make_folds(pd.bdate_range("2020-01-01", "2021-12-31")) == []
    with pytest.raises(ValueError, match="overlap"):
        make_folds(pd.bdate_range("2020-01-01", "2024-12-31"), test_months=6, step_months=3)


# ---- factory isolation ----------------------------------------------------------------------------------------


def test_factory_never_sees_rows_at_or_after_test_start():
    seen = []

    def spy(train: Panel):
        seen.append(train)
        return BASELINES["buy-hold"](train)

    panel = make_panel()
    result = run({"spy": spy}, panel)
    assert len(seen) == len(result.folds) >= 3
    for train, fold in zip(seen, result.folds, strict=True):
        for name, frame in train.fields.items():
            assert len(frame) > 0, name
            assert frame.index.max() < fold.test_start, name
            assert frame.index.min() >= fold.train_start, name
        assert train.index.equals(panel.index[(panel.index >= fold.train_start) & (panel.index < fold.train_end)])


# ---- warm-up --------------------------------------------------------------------------------------------------


class Sma50:
    """Equal weights from the 50th bar of the frame it is given on; NaN before that."""

    name = "sma50"

    def target_weights(self, close):
        defined = close.rolling(50).mean().notna()
        return defined.astype(float).where(defined) / close.shape[1]


def test_lookback_strategy_has_weights_from_the_first_test_bar():
    result = run({"sma": lambda train: Sma50()})
    for sim in result.fold_results["sma"]:
        # weights decided on bar 0 fill at bar 1: invested immediately, not after 50 bars of warm-up
        assert sim.positions.iloc[1].sum() > 0


def test_buy_and_hold_is_invested_in_every_fold():
    result = run({"bh": BASELINES["buy-hold"]})
    for sim in result.fold_results["bh"]:
        assert (sim.positions.iloc[-1] > 0).all()


# ---- fresh cash and stitching ---------------------------------------------------------------------------------


def test_each_fold_starts_with_initial_cash():
    result = run(dict(BASELINES), initial_cash=5_000.0)
    assert len(result.table) == len(result.folds) * len(BASELINES)
    for sims in result.fold_results.values():
        for sim in sims:
            assert sim.equity.iloc[0] == 5_000.0
            assert sim.cash.iloc[0] == 5_000.0


def test_stitched_equity_is_the_chained_fold_returns():
    initial = 5_000.0
    result = run({"rebalance": BASELINES["rebalance"]}, initial_cash=initial)
    parts = result.fold_results["rebalance"]
    stitched = result.stitched["rebalance"].equity
    level = initial
    for sim in parts:
        expected = sim.equity / initial * level
        pd.testing.assert_series_equal(stitched.loc[sim.equity.index], expected, check_names=False, rtol=1e-12)
        level *= sim.equity.iloc[-1] / initial
    assert stitched.iloc[0] == initial
    assert stitched.iloc[-1] == pytest.approx(level, rel=1e-12)
    assert stitched.index.is_unique and stitched.index.is_monotonic_increasing
    # an equity curve that restarted at initial_cash each fold would be different
    assert not np.isclose(parts[1].equity.iloc[0], stitched.loc[parts[1].equity.index[0]])


def test_stitched_trades_and_cash_are_scaled_like_equity():
    result = run({"trend": BASELINES["trend"]})
    stitched = result.stitched["trend"]
    assert len(stitched.trades) == sum(len(s.trades) for s in result.fold_results["trend"])
    assert len(stitched.cash) == len(stitched.equity) == len(stitched.positions)
    assert (stitched.cash <= stitched.equity + 1e-9).all()


def test_benchmark_columns_and_stitched_benchmark():
    result = run({"rebalance": BASELINES["rebalance"]}, benchmark="SPY")
    assert "excess_cagr" in result.table.columns
    assert "excess_cagr" in result.stitched_metrics["rebalance"]
    bench = result.stitched_benchmark
    assert bench.index.equals(result.stitched["rebalance"].equity.index)
    assert bench.iloc[0] == 1.0


def test_run_walk_forward_rejects_empty_inputs():
    panel = make_panel()
    with pytest.raises(ValueError, match="no folds"):
        run_walk_forward({"bh": BASELINES["buy-hold"]}, panel, [], COSTS, 1000.0, 252)
    with pytest.raises(ValueError, match="no strategies"):
        run_walk_forward({}, panel, make_folds(panel.index), COSTS, 1000.0, 252)


def test_folds_markdown_has_a_row_per_fold_and_strategy():
    result = run(dict(BASELINES))
    lines = folds_markdown(result).strip().splitlines()
    assert len(lines) == 2 + len(result.folds) * len(BASELINES)
    assert lines[0].startswith("| fold | strategy |")
