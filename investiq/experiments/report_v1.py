"""Report v1: the JSON document a run produces (design 3.4), in a full-resolution and a compact form.

`ReportV1` holds daily curves and every metric. `compact()` is what the web app reads: weekly curve points
(at most `MAX_POINTS` per series, the first at the start of the test period) normalised to 100, and a short list
of metrics per window.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict

MAX_POINTS = 600
CURVE_DECIMALS = 2
METRIC_DECIMALS = 5
# Metrics kept per window and strategy in the compact report; the chained metrics keep everything.
FOLD_METRICS = ("total_return", "cagr", "sharpe", "max_drawdown", "turnover", "trades", "total_costs")
DISCLAIMER = "Simulated results on past data. Not investment advice."


class FoldSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: int
    test_start: str
    test_end: str
    metrics: dict[str, dict[str, Any]]  # strategy -> metrics


class Chained(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metrics: dict[str, dict[str, Any]]
    curves: dict[str, list]  # "dates" plus one list of values per strategy, each starting at 100


class VerdictV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    headline: str
    beats_index_windows: int
    beats_best_baseline_windows: int
    n_windows: int
    psr: float | None
    dsr: float | None
    tries: int
    luck_reading: str
    luck_sentence: str  # fixed sentence from honesty.verdict, so the web app never rebuilds wording


class WarningV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    text: str


class ReportV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_version: int = 1
    run_id: str
    spec: dict[str, Any]
    spec_hash: str
    engine_version: str
    data_snapshot: str
    folds: list[FoldSummary]
    chained: Chained
    verdict: VerdictV1
    warnings: list[WarningV1]
    disclaimer: str = DISCLAIMER

    def to_json(self) -> str:
        """Compact JSON, NaN and infinity stored as null."""
        return self.model_dump_json()

    def compact(self) -> ReportV1:
        """The small form: weekly curves, rounded numbers, a short metric list per window."""
        folds = [
            f.model_copy(
                update={
                    "metrics": {
                        name: {k: _round(m[k], METRIC_DECIMALS) for k in FOLD_METRICS if k in m}
                        for name, m in f.metrics.items()
                    }
                }
            )
            for f in self.folds
        ]
        chained = Chained(
            metrics={
                name: {k: _round(v, METRIC_DECIMALS) for k, v in m.items() if not k.startswith("drawdown_")}
                for name, m in self.chained.metrics.items()
            },
            curves=weekly_curves(self.chained.curves),
        )
        return self.model_copy(update={"folds": folds, "chained": chained})


def _round(value, decimals: int):
    return round(value, decimals) if isinstance(value, float) and math.isfinite(value) else value


def normalised_curves(equity: dict[str, pd.Series]) -> dict[str, list]:
    """`{"dates": [...], name: [...]}` with every series scaled to 100 at its first bar (shared index)."""
    first = next(iter(equity.values()))
    curves: dict[str, list] = {"dates": [t.strftime("%Y-%m-%d") for t in first.index]}
    for name, series in equity.items():
        curves[name] = (series / series.iloc[0] * 100.0).tolist()
    return curves


def weekly_curves(curves: dict[str, list]) -> dict[str, list]:
    """Keep the first bar and the last bar of every calendar week, then thin evenly to `MAX_POINTS`."""
    dates = pd.DatetimeIndex(curves["dates"])
    last_of_week = pd.Series(range(len(dates))).groupby(dates.to_period("W").to_numpy()).max()
    keep = sorted({0, *last_of_week})
    if len(keep) > MAX_POINTS:  # shortcut: even thinning; upgrade to a peak-preserving method if curves get long
        step = (len(keep) - 1) / (MAX_POINTS - 1)
        keep = sorted({keep[round(i * step)] for i in range(MAX_POINTS)})
    return {
        name: [values[i] if name == "dates" else round(values[i], CURVE_DECIMALS) for i in keep]
        for name, values in curves.items()
    }
