"""Rule-based baseline strategies (task 2.4).

Every strategy is causal: row t only uses `close` rows <= t, so cutting the frame never changes earlier rows.
Weights are non-negative and each row sums to <= 1; NaN rows mean "keep the current position".

Rebalance bars: a rebalance is decided at the FIRST bar of each new calendar period (month by default), at that
bar's close, and `simulate` fills it at the next bar's open. The first row always counts as a period start, so
strategies are invested from the start of the data instead of waiting for the first month end.
shortcut: this is "first bar of the new period" rather than "last bar of the old period" because knowing a bar is
the last of its month needs the next bar's timestamp, which breaks the row-t-only contract; the cost is that
rebalances fill one bar later than a true month-end rule. Upgrade with a trading calendar if that matters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_SUM_TOL = 1e-9
_PERIOD_ALIAS = {"ME": "M", "QE": "Q", "YE": "Y", "W": "W"}


def _period_starts(index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """Boolean mask: True on the first bar of each calendar period (and on row 0)."""
    if freq not in _PERIOD_ALIAS:
        raise ValueError(f"unsupported freq {freq!r}; use one of {sorted(_PERIOD_ALIAS)}")
    naive = index.tz_localize(None) if index.tz is not None else index  # wall-clock periods, no tz warning
    period = naive.to_period(_PERIOD_ALIAS[freq])
    mask = np.ones(len(index), dtype=bool)
    mask[1:] = period[1:] != period[:-1]
    return mask


def _check_weights(weights: dict[str, float], close: pd.DataFrame) -> pd.Series:
    """Validate and align `weights` to the columns of `close` (0 for symbols not listed)."""
    if not weights:
        raise ValueError("weights must not be empty")
    unknown = sorted(set(weights) - set(close.columns))
    if unknown:
        raise ValueError(f"weights name symbols missing from close: {unknown}")
    if any(w < 0 for w in weights.values()):
        raise ValueError("weights must be non-negative")
    if sum(weights.values()) > 1 + _SUM_TOL:
        raise ValueError("weights must sum to at most 1")
    return pd.Series(weights, dtype=float).reindex(close.columns).fillna(0.0)


def _base_weights(weights: dict[str, float] | None, close: pd.DataFrame) -> pd.Series:
    if weights is None:
        return pd.Series(1.0 / close.shape[1], index=close.columns)
    return _check_weights(weights, close)


def _on_rows(close: pd.DataFrame, rows: np.ndarray, values: pd.DataFrame) -> pd.DataFrame:
    """NaN everywhere except `rows`, where `values` is used."""
    return values.where(pd.Series(rows, index=close.index), np.nan, axis=0)


class BuyAndHold:
    """Hold fixed weights from the first row where every listed symbol has a close; NaN afterwards."""

    def __init__(self, weights: dict[str, float]):
        self.weights = dict(weights)
        self.name = "buy_and_hold"

    def target_weights(self, close: pd.DataFrame) -> pd.DataFrame:
        base = _check_weights(self.weights, close)
        out = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        ready = close[list(self.weights)].notna().all(axis=1).to_numpy()
        if ready.any():
            out.iloc[int(np.argmax(ready))] = base
        return out


class PeriodicRebalance:
    """Rebalance to fixed weights (equal weight if None) on the first bar of each period.

    A symbol with no close yet gets weight 0; the weights of the symbols that have one are scaled so the
    total stays the same as the configured total (1 for equal weight).
    """

    def __init__(self, weights: dict[str, float] | None = None, freq: str = "ME"):
        _period_starts(pd.DatetimeIndex([]), freq)  # validate freq early
        self.weights = None if weights is None else dict(weights)
        self.freq = freq
        self.name = f"rebalance_{freq}"

    def target_weights(self, close: pd.DataFrame) -> pd.DataFrame:
        base = _base_weights(self.weights, close)
        listed = close.notna().astype(int).cummax().astype(bool)  # has had a close by row t (causal)
        w = listed.mul(base, axis=1)
        row_sum = w.sum(axis=1)
        scale = (base.sum() / row_sum).where(row_sum > 0, 0.0)
        return _on_rows(close, _period_starts(close.index, self.freq), w.mul(scale, axis=0))


class TrendFilter:
    """On each rebalance bar a symbol keeps its weight if close > its simple moving average, else 0 (cash).

    SMA = mean of the last `lookback_bars` closes including bar t; it is undefined (symbol stays in cash) until
    that many closes exist. Weights are not renormalised: the share of symbols out of trend is held as cash.
    """

    def __init__(self, weights: dict[str, float] | None = None, lookback_bars: int = 200, freq: str = "ME"):
        if lookback_bars < 1:
            raise ValueError("lookback_bars must be >= 1")
        _period_starts(pd.DatetimeIndex([]), freq)
        self.weights = None if weights is None else dict(weights)
        self.lookback_bars = lookback_bars
        self.freq = freq
        self.name = f"trend_sma{lookback_bars}"

    def target_weights(self, close: pd.DataFrame) -> pd.DataFrame:
        base = _base_weights(self.weights, close)
        sma = close.rolling(self.lookback_bars).mean()
        above = (close > sma).astype(float)  # NaN comparisons are False -> cash
        return _on_rows(close, _period_starts(close.index, self.freq), above.mul(base, axis=1))
