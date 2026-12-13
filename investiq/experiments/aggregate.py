"""Fold the results of every test window of a run into a `ReportV1`.

Each strategy's windows are chained with `walkforward._stitch` (fresh cash per window, every window rescaled to
start where the last one ended). The honesty numbers come from `investiq.backtest.honesty`.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from investiq.backtest.honesty import deflated_sharpe, psr, verdict
from investiq.backtest.metrics import BARS_PER_YEAR, compute_metrics
from investiq.backtest.sim import SimResult
from investiq.backtest.walkforward import _stitch
from investiq.experiments.fold import INITIAL_CASH, STRATEGIES, FoldResult, StrategyResult
from investiq.experiments.report_v1 import (
    Chained,
    FoldSummary,
    ReportV1,
    VerdictV1,
    WarningV1,
    normalised_curves,
)
from investiq.experiments.spec import ExperimentSpec, engine_version, spec_hash

_FILL_NUMBERS = ["shares", "fill_price", "notional", "cost"]
_FILL_COLUMNS = ["time", "symbol", "side", *_FILL_NUMBERS]


def _utc(values: list[str]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True))


def to_sim_result(part: StrategyResult) -> SimResult:
    """Rebuild a `SimResult` from a stored window (positions are not stored: an empty frame stands in)."""
    index = _utc(part.dates)
    trades = pd.DataFrame(part.fills, columns=_FILL_COLUMNS)
    trades = trades.astype({c: float for c in _FILL_NUMBERS})
    return SimResult(
        equity=pd.Series(part.values, index=index),
        cash=pd.Series(part.cash, index=index),
        positions=pd.DataFrame(index=index),
        trades=trades,
    )


def chain(results: list[FoldResult]) -> dict[str, SimResult]:
    """Each strategy's test windows (in order of `k`) chained into one curve."""
    tests = sorted((r for r in results if r.kind == "test"), key=lambda r: r.k)
    return {name: _stitch([to_sim_result(r.strategies[name]) for r in tests], INITIAL_CASH) for name in STRATEGIES}


def _nan_to_none(value):
    return None if isinstance(value, float) and not math.isfinite(value) else value


def aggregate(
    spec: ExperimentSpec,
    results: list[FoldResult],
    run_id: str,
    data_snapshot: str,
    tries: int = 1,
    sharpe_variance: float | None = None,
) -> ReportV1:
    """The full-resolution report (daily curves); call `.compact()` for the one the web app reads."""
    tests = sorted((r for r in results if r.kind == "test"), key=lambda r: r.k)
    if not tests:
        raise ValueError("no test windows to aggregate")
    stitched = chain(tests)
    bars = BARS_PER_YEAR["1D"]
    chained_metrics = {
        name: {k: _nan_to_none(v) for k, v in compute_metrics(r, bars, stitched["index_etf"].equity).items()}
        for name, r in stitched.items()
    }
    windows = [{name: r.strategies[name].metrics for name in STRATEGIES} for r in tests]
    # daily returns inside each window: the bar that joins two windows is not a trading day of either
    returns = np.concatenate(
        [to_sim_result(r.strategies["candidate"]).equity.pct_change().iloc[1:].to_numpy() for r in tests]
    )
    psr_value = psr(returns)
    dsr_value = deflated_sharpe(returns, tries, sharpe_variance)
    nan = float("nan")
    verdict_ = verdict(
        [{n: {k: nan if v is None else v for k, v in m.items()} for n, m in w.items()} for w in windows],
        {n: {k: nan if v is None else v for k, v in m.items()} for n, m in chained_metrics.items()},
        tries,
        dsr_value,
    )
    version = engine_version()
    summaries = [
        FoldSummary(
            k=r.k,
            test_start=r.strategies["candidate"].dates[0],
            test_end=r.strategies["candidate"].dates[-1],
            metrics={name: r.strategies[name].metrics for name in STRATEGIES},
        )
        for r in tests
    ]
    return ReportV1(
        run_id=run_id,
        spec=spec.model_dump(mode="json"),
        spec_hash=spec_hash(spec, version, data_snapshot),
        engine_version=version,
        data_snapshot=data_snapshot,
        folds=summaries,
        chained=Chained(metrics=chained_metrics, curves=normalised_curves({n: r.equity for n, r in stitched.items()})),
        verdict=VerdictV1(
            headline=verdict_.headline,
            beats_index_windows=verdict_.beats_index_windows,
            beats_best_baseline_windows=verdict_.beats_best_baseline_windows,
            n_windows=verdict_.n_windows,
            psr=_nan_to_none(psr_value),
            dsr=_nan_to_none(dsr_value),
            tries=tries,
            luck_reading=verdict_.luck_reading,
            luck_sentence=verdict_.luck_sentence,
        ),
        warnings=[WarningV1(code=w.code, text=w.text) for w in verdict_.warnings],
    )
