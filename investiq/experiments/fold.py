"""Fold API: plan the walk-forward windows of a spec, and run one window (or the final fit) on its own.

`plan_folds` gives JSON-serialisable `FoldTask`s, `run_fold` turns one into a JSON-serialisable `FoldResult`, and
`investiq.experiments.aggregate.aggregate` folds the results into a report. The CLI runs the tasks one after the
other; the cloud can run each on its own worker with the same code.

Every strategy of a test window, the candidate and the baselines alike, is held to the same rules before it is
simulated: a stock that was not in the Dow Jones index on a row gets weight 0 there (it is sold), and no weight
exceeds `spec.max_weight` (the excess stays in cash). The index ETF (DIA) is bought on the first bar and held,
through the same simulator and costs.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from investiq.backtest.metrics import BARS_PER_YEAR, compute_metrics
from investiq.backtest.sim import CostModel, SimResult
from investiq.backtest.walkforward import (
    BASELINES,
    Fold,
    _run_window,
    _test_weights,
    _train_panel,
    _window,
    make_folds,
)
from investiq.data.dataset import Panel
from investiq.data.universe import SESSION_TZ, membership_mask
from investiq.experiments.spec import ExperimentSpec
from investiq.experiments.templates import INDEX_ETF, TEMPLATES, align, traded_symbols

INITIAL_CASH = 10_000.0
STRATEGIES = ("candidate", "buy_hold", "rebalance", "trend", "index_etf")
_BASELINE_FACTORIES = {
    "buy_hold": BASELINES["buy-hold"],
    "rebalance": BASELINES["rebalance"],
    "trend": BASELINES["trend"],
}
_FILL_COLUMNS = ["time", "symbol", "side", "shares", "fill_price", "notional", "cost"]


class FoldTask(BaseModel):
    """One unit of work. `train_end` and `test_end` are exclusive; a `final` task has no test window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    spec: ExperimentSpec
    k: int
    kind: Literal["test", "final"]
    train_start: datetime
    train_end: datetime
    test_start: datetime  # a final task: equal to train_end
    test_end: datetime | None
    data_snapshot: str


class StrategyResult(BaseModel):
    """What one strategy did in one test window. `fills` and `cash` let the windows be chained exactly."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dates: list[str]  # ISO-8601, one per bar
    values: list[float]  # equity after each bar, starting at the initial cash
    cash: list[float]
    metrics: dict[str, float | int | str | None]  # NaN is stored as None
    trades: int
    costs: float  # slippage + commission paid, in currency
    fills: list[dict[str, Any]]


class FoldResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    k: int
    kind: Literal["test", "final"]
    strategies: dict[str, StrategyResult] = {}
    model_path: str | None = None  # final only


def _day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The New York calendar day of each bar."""
    index = index.tz_localize("UTC") if index.tz is None else index
    return index.tz_convert(SESSION_TZ).tz_localize(None).normalize()


def plan_folds(spec: ExperimentSpec, panel: Panel, run_id: str, data_snapshot: str) -> list[FoldTask]:
    """The test windows of `spec` over `panel` (restricted to `[spec.start, spec.end]`), then one `final` task."""
    days = _day(panel.index)
    keep = days >= pd.Timestamp(spec.start)
    if spec.end is not None:
        keep &= days <= pd.Timestamp(spec.end)  # `end` is the last day included
    index = panel.index[keep]
    folds = make_folds(index, spec.train_years, spec.test_months, step_months=spec.test_months)
    if not folds:
        raise ValueError("no folds: the data is shorter than one training window plus one test window")

    def task(k: int, kind: str, start, end, test_start, test_end) -> FoldTask:
        return FoldTask(
            run_id=run_id, spec=spec, k=k, kind=kind, train_start=start.to_pydatetime(),
            train_end=end.to_pydatetime(), test_start=test_start.to_pydatetime(),
            test_end=None if test_end is None else test_end.to_pydatetime(), data_snapshot=data_snapshot,
        )  # fmt: skip

    tasks = [task(k, "test", f.train_start, f.train_end, f.test_start, f.test_end) for k, f in enumerate(folds)]
    last = index[-1]
    end = last + pd.DateOffset(days=1)
    start = max(index[0], last - pd.DateOffset(years=spec.train_years))
    return [*tasks, task(len(folds), "final", start, end, end, None)]


def constrain(weights: pd.DataFrame, member: pd.DataFrame, max_weight: float) -> pd.DataFrame:
    """Zero the weight of a non-member (overriding NaN, so a held position is sold), then cap each weight."""
    member = member.reindex(index=weights.index, columns=weights.columns).fillna(False).astype(bool)
    return weights.where(member, 0.0).clip(upper=max_weight)


def _strategy_result(result: SimResult, metrics: dict) -> StrategyResult:
    trades = result.trades
    fills = [{**row, "time": pd.Timestamp(row["time"]).isoformat()} for row in trades[_FILL_COLUMNS].to_dict("records")]
    return StrategyResult(
        dates=[t.isoformat() for t in result.equity.index],
        values=result.equity.tolist(),
        cash=result.cash.tolist(),
        metrics={k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in metrics.items()},
        trades=int(len(trades)),
        costs=float(trades["cost"].sum()),
        fills=fills,
    )


def members_at(symbols: list[str], row: pd.Timestamp, membership: pd.DataFrame | None = None) -> list[str]:
    """Point-in-time universe: the symbols that were Dow members on `row`.

    A window trades only these, so strategies spread their weight over the real index of the day (equal weight =
    1/30, not 1/41 with the non-members zeroed into cash), and a stock that joined later is never picked.
    A custom `membership` that does not cover `row` (tests pass one for the test rows only) leaves `symbols` as is.
    """
    if membership is None:
        mask = membership_mask(pd.DatetimeIndex([row]), symbols).iloc[0]
    elif row in membership.index:
        mask = membership.reindex(columns=symbols).loc[row].fillna(False).astype(bool)
    else:
        return list(symbols)
    keep = [s for s in symbols if bool(mask[s])]
    if not keep:
        raise ValueError(f"no Dow member among the traded symbols on {row}")
    return keep


def run_fold(task: FoldTask, panel: Panel, artifacts_dir: Path, membership: pd.DataFrame | None = None) -> FoldResult:
    """Run one task. `membership` (index x symbols, True = in the Dow on that row) defaults to the real table.

    The traded universe is the members on the first test bar (on the last session for `final`); a member leaving
    during the window is zeroed from that row by `constrain`.
    """
    spec, template = task.spec, TEMPLATES[task.spec.template]
    index = panel.index
    train_start, train_end = align(task.train_start, index), align(task.train_end, index)
    test_start = align(task.test_start, index)
    if train_end > test_start:
        raise ValueError(f"training window ends after the test window starts ({train_end} > {test_start})")
    symbols = traded_symbols(panel, spec)
    if task.kind == "final":
        symbols = members_at(symbols, index[index < train_end][-1], membership)
    else:
        first_test = index[index >= test_start]
        if len(first_test):
            symbols = members_at(symbols, first_test[0], membership)
    traded = Panel(panel.timeframe, {name: frame[symbols] for name, frame in panel.fields.items()})

    if task.kind == "final":
        train = _train_panel(traded, Fold(train_start, train_end, test_start, train_end))
        strategy = template.fit(train, spec, train_end)
        path = Path(artifacts_dir) / task.run_id / "model"
        template.save(strategy, path)
        return FoldResult(k=task.k, kind="final", model_path=str(path))

    if task.test_end is None:
        raise ValueError("a test task needs test_end")
    if INDEX_ETF not in panel.symbols:
        raise ValueError(f"the panel needs {INDEX_ETF}, the index ETF")
    fold = Fold(train_start, train_end, test_start, align(task.test_end, index))
    train = _train_panel(traded, fold)
    if len(train.index) and train.index.max() >= test_start:
        raise ValueError("the training data reaches the test window")
    close, open_ = traded.fields["close"], traded.fields["open"]
    test_open, test_close = _window(open_, test_start, fold.test_end), _window(close, test_start, fold.test_end)
    member = membership_mask(test_close.index, symbols) if membership is None else membership
    costs = CostModel(commission_bps=spec.commission_bps, slippage_bps=spec.slippage_bps)
    bpy = BARS_PER_YEAR["1D"]

    # index ETF: 100% DIA decided on the first test bar (NaN afterwards = hold), through the same simulator
    etf_open, etf_close = (_window(panel.fields[f][[INDEX_ETF]], test_start, fold.test_end) for f in ("open", "close"))
    etf_weights = pd.DataFrame(np.nan, index=etf_close.index, columns=etf_close.columns)
    etf_weights.iloc[0] = 1.0
    etf, _ = _run_window(etf_weights, etf_open, etf_close, INITIAL_CASH, costs, bpy)
    etf_metrics = compute_metrics(etf, bpy, etf.equity)  # against itself, so every strategy has the same keys

    candidate = template.fit(train, spec, train_end)
    strategies = {"candidate": candidate, **{name: make(train) for name, make in _BASELINE_FACTORIES.items()}}
    results = {}
    for name, strategy in strategies.items():
        weights = constrain(_test_weights(strategy, close, fold), member, spec.max_weight)
        result, metrics = _run_window(weights, test_open, test_close, INITIAL_CASH, costs, bpy, etf.equity)
        results[name] = _strategy_result(result, metrics)
    results["index_etf"] = _strategy_result(etf, etf_metrics)
    return FoldResult(k=task.k, kind="test", strategies=results)
