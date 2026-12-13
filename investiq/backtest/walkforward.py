"""Walk-forward evaluation (task 2.3).

Folds are rolling: each trains on `train_years` and tests on the next `test_months`, then everything moves forward
by `step_months`. Windows are half-open, `[start, end)`.

A strategy enters as a factory `Callable[[Panel], Strategy]`. The factory gets ONLY the training window, so a
trainable strategy (PPO, task 2.5) cannot fit on test data. Rule-based baselines ignore the panel, apart from the
list of symbols that have data in it.

Per fold the strategy's weights are computed on closes from `train_start` to `test_end` (so look-back indicators
are warm at the first test bar; the strategies are causal, so this uses no future bar), cut to the test window,
and simulated with fresh `initial_cash`.
shortcut: the target decided before `test_start` is carried onto the first test bar only when that bar has no
decision of its own; the fill that a continuous run would make on the first test bar is lost, so every fold starts
flat and invests from the second test bar. Upgrade by simulating from `train_start` if that edge ever matters.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from investiq.backtest.metrics import compute_metrics
from investiq.backtest.sim import CostModel, SimResult, simulate
from investiq.data.dataset import Panel
from investiq.strategies.base import Strategy
from investiq.strategies.baselines import BuyAndHold, PeriodicRebalance, TrendFilter

StrategyFactory = Callable[[Panel], Strategy]

_MIN_TEST_BARS = 20  # a shorter window gives a Sharpe that means nothing


@dataclass(frozen=True)
class Fold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp  # exclusive; equals test_start
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # exclusive


@dataclass
class WalkForwardResult:
    folds: list[Fold]
    table: pd.DataFrame  # one row per fold x strategy: fold, strategy, then the `compute_metrics` keys
    fold_results: dict[str, list[SimResult]]  # per strategy, one fresh-cash simulation per fold
    stitched: dict[str, SimResult]  # per strategy, the test windows chained into one curve
    stitched_metrics: dict[str, dict]
    stitched_benchmark: pd.Series | None


def make_folds(
    index: pd.DatetimeIndex,
    train_years: int = 2,
    test_months: int = 6,
    step_months: int = 6,
    min_test_bars: int = _MIN_TEST_BARS,
) -> list[Fold]:
    """Rolling folds anchored on the first bar. Test windows are consecutive and never overlap.

    Fold k trains on `[first + k*step, first + k*step + train_years)` and tests on the `test_months` after it.
    A final window with fewer than `min_test_bars` bars (data ends inside it) is dropped.
    """
    if min(train_years, test_months, step_months) < 1:
        raise ValueError("train_years, test_months and step_months must be >= 1")
    if step_months < test_months:
        raise ValueError("step_months must be >= test_months, or test windows would overlap")
    if len(index) == 0:
        return []
    if not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError("index must be sorted ascending and unique")
    first, last = index[0], index[-1]
    folds = []
    k = 0
    while True:
        start = k * step_months
        test_start = first + pd.DateOffset(months=start + 12 * train_years)
        if test_start > last:
            return folds
        test_end = first + pd.DateOffset(months=start + 12 * train_years + test_months)
        if ((index >= test_start) & (index < test_end)).sum() >= min_test_bars:
            folds.append(Fold(first + pd.DateOffset(months=start), test_start, test_start, test_end))
        k += 1


def _window(frame, start: pd.Timestamp, end: pd.Timestamp):
    return frame.loc[(frame.index >= start) & (frame.index < end)]


def _train_panel(panel: Panel, fold: Fold) -> Panel:
    fields = {name: _window(f, fold.train_start, fold.train_end) for name, f in panel.fields.items()}
    return Panel(panel.timeframe, fields)


def _test_weights(strategy: Strategy, close: pd.DataFrame, fold: Fold) -> pd.DataFrame:
    span = _window(close, fold.train_start, fold.test_end)
    weights = strategy.target_weights(span)
    if not weights.index.equals(span.index) or not weights.columns.equals(span.columns):
        raise ValueError(f"{strategy.name}: target_weights must keep the index and columns of close")
    in_test = weights.index >= fold.test_start
    test = weights[in_test].copy()
    if len(test) and test.iloc[0].isna().all() and (~in_test).any():
        test.iloc[0] = weights[~in_test].ffill().iloc[-1]  # the last decision made before the test window
    return test


def _stitch(parts: list[SimResult], initial_cash: float) -> SimResult:
    """Chain fold curves: each fold's equity is rescaled so it starts where the previous fold ended."""
    equity, cash, positions, trades = [], [], [], []
    level = initial_cash
    for part in parts:
        scale = level / initial_cash
        equity.append(part.equity * scale)
        cash.append(part.cash * scale)
        positions.append(part.positions * scale)
        if len(part.trades):
            scaled = part.trades.copy()
            scaled[["shares", "notional", "cost"]] *= scale
            trades.append(scaled)
        level = float(equity[-1].iloc[-1])
    return SimResult(
        equity=pd.concat(equity),
        cash=pd.concat(cash),
        positions=pd.concat(positions),
        trades=pd.concat(trades, ignore_index=True) if trades else parts[0].trades,
    )


def _stitch_benchmark(windows: list[pd.Series]) -> pd.Series:
    level, out = 1.0, []
    for window in windows:
        out.append(window / window.iloc[0] * level)
        level = float(out[-1].iloc[-1])
    return pd.concat(out)


def _run_window(
    weights: pd.DataFrame,
    test_open: pd.DataFrame,
    test_close: pd.DataFrame,
    initial_cash: float,
    costs: CostModel,
    bars_per_year: float,
    benchmark: pd.Series | None = None,
) -> tuple[SimResult, dict]:
    """Weights -> simulation with fresh cash -> metrics for one window. Shared by `run_walk_forward` and `run_fold`."""
    result = simulate(test_open, test_close, weights, initial_cash, costs)
    return result, compute_metrics(result, bars_per_year, benchmark)


def run_walk_forward(
    factories: dict[str, StrategyFactory],
    panel: Panel,
    folds: list[Fold],
    costs: CostModel,
    initial_cash: float,
    bars_per_year: float,
    benchmark: str | pd.Series | None = None,
) -> WalkForwardResult:
    """Run every strategy over every fold. `benchmark` is a symbol of the panel or a price series."""
    if not factories:
        raise ValueError("no strategies given")
    if not folds:
        raise ValueError("no folds: the panel is shorter than one training window plus one test window")
    open_, close = panel.fields["open"], panel.fields["close"]
    bench = close[benchmark] if isinstance(benchmark, str) else benchmark

    rows, fold_results = [], {name: [] for name in factories}
    bench_windows = []
    for i, fold in enumerate(folds):
        test_open = _window(open_, fold.test_start, fold.test_end)
        test_close = _window(close, fold.test_start, fold.test_end)
        train = _train_panel(panel, fold)
        bench_window = None if bench is None else _window(bench, fold.test_start, fold.test_end)
        bench_windows.append(bench_window)
        for name, factory in factories.items():
            weights = _test_weights(factory(train), close, fold)
            result, metrics = _run_window(
                weights, test_open, test_close, initial_cash, costs, bars_per_year, bench_window
            )
            fold_results[name].append(result)
            rows.append({"fold": i, "strategy": name, **metrics})

    stitched = {name: _stitch(parts, initial_cash) for name, parts in fold_results.items()}
    stitched_bench = None if bench is None else _stitch_benchmark(bench_windows)
    return WalkForwardResult(
        folds=folds,
        table=pd.DataFrame(rows),
        fold_results=fold_results,
        stitched=stitched,
        stitched_metrics={n: compute_metrics(r, bars_per_year, stitched_bench) for n, r in stitched.items()},
        stitched_benchmark=stitched_bench,
    )


def _investable(train: Panel) -> list[str]:
    """Symbols with at least one close in the training window (a later listing cannot be known yet)."""
    has_data = train.fields["close"].notna().any()
    return [s for s in train.symbols if has_data[s]]


def _equal(train: Panel) -> dict[str, float]:
    symbols = _investable(train)
    if not symbols:
        raise ValueError("the training window has no prices")
    return {s: 1.0 / len(symbols) for s in symbols}


# Baselines by command-line name. Equal weights over the symbols present in the training window.
BASELINES: dict[str, StrategyFactory] = {
    "buy-hold": lambda train: BuyAndHold(_equal(train)),
    "rebalance": lambda train: PeriodicRebalance(_equal(train)),
    "trend": lambda train: TrendFilter(_equal(train)),
}

STRATEGY_NAMES = [*BASELINES, "ppo"]


def make_factories(
    names: list[str], costs: CostModel, initial_cash: float, ppo_timesteps: int = 200_000, seed: int = 0
) -> dict[str, StrategyFactory]:
    """Factories by command-line name. `ppo` trains on each fold's training window (imported lazily: torch)."""
    unknown = sorted(set(names) - set(STRATEGY_NAMES))
    if unknown:
        raise ValueError(f"unknown strategies: {', '.join(unknown)}")
    factories = {}
    for name in names:
        if name == "ppo":
            from investiq.strategies.ppo import PPOConfig, ppo_factory

            config = PPOConfig(total_timesteps=ppo_timesteps, seed=seed, costs=costs, initial_cash=initial_cash)
            factories[name] = ppo_factory(config)
        else:
            factories[name] = BASELINES[name]
    return factories


def _cell(column: str, value) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "n/a"
    if column in {"total_return", "max_drawdown"}:
        return f"{value:.2%}"
    if column == "sharpe":
        return f"{value:.2f}"
    return str(value)


def folds_markdown(result: WalkForwardResult) -> str:
    """Per-fold results as a Markdown table (one row per fold x strategy)."""
    columns = ["fold", "strategy", "start", "end", "bars", "total_return", "sharpe", "max_drawdown", "trades"]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in result.table[columns].to_dict("records"):
        lines.append("| " + " | ".join(_cell(c, row[c]) for c in columns) + " |")
    return "\n".join(lines) + "\n"
