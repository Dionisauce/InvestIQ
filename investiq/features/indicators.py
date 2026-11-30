"""RSI, MACD and ADX indicators on hourly bars, plus the same indicators on daily bars.

Timing convention (read this before using the columns as model inputs):

* ``*_hours`` columns: computed on the bar series itself. The value at row ``t`` uses data up to and
  including row ``t``. It is known at the close of bar ``t``; orders fill at the open of bar ``t+1``.
* ``*_days`` columns: daily bars are built per America/New_York session date (not UTC date) from the
  intraday rows. Each intraday row carries the value of the PREVIOUS completed session, so the value
  never includes information from the session the row belongs to. The first session has NaN.

Input frame: column ``t`` (UTC timestamps, sorted ascending) and the price columns ``c, h, l``
(``close, high, low`` are accepted as well). The input frame is never modified.
"""

import numpy as np
import pandas as pd

SESSION_TZ = "America/New_York"

_PRICE_ALIASES = {"c": "close", "h": "high", "l": "low"}


def _rsi_from_averages(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0:
        return 50.0 if avg_gain == 0 else 100.0
    return 100 - 100 / (1 + avg_gain / avg_loss)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI: first average is the simple mean of the first `period` changes, then alpha = 1/period.

    NaN until row `period`. A flat window (no gains, no losses) gives 50.
    """
    x = close.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) > period:
        change = np.diff(x)
        gain, loss = np.maximum(change, 0.0), np.maximum(-change, 0.0)
        avg_gain, avg_loss = gain[:period].mean(), loss[:period].mean()
        out[period] = _rsi_from_averages(avg_gain, avg_loss)
        for i in range(period, len(change)):
            avg_gain = (avg_gain * (period - 1) + gain[i]) / period
            avg_loss = (avg_loss * (period - 1) + loss[i]) / period
            out[i + 1] = _rsi_from_averages(avg_gain, avg_loss)
    return pd.Series(out, index=close.index)


def _macd(close: pd.Series, short: int = 12, long: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD(12, 26, 9) with recursive EMAs (``adjust=False``, seeded with the first value).

    NaN until the slow EMA has `long` observations (line) and the signal has `signal` more (signal, histogram).
    """
    fast = close.ewm(span=short, adjust=False, min_periods=short).mean()
    slow = close.ewm(span=long, adjust=False, min_periods=long).mean()
    line = fast - slow
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"MACD_line": line, "signal_line": sig, "MACD_histogram": line - sig})


def _wilder_sum(x: np.ndarray, first: int, period: int) -> np.ndarray:
    """Wilder running sum: sum of x[first:first+period], then prev - prev / period + x[i]."""
    out = np.full(len(x), np.nan)
    if len(x) >= first + period:
        out[first + period - 1] = x[first : first + period].sum()
        for i in range(first + period, len(x)):
            out[i] = out[i - 1] - out[i - 1] / period + x[i]
    return out


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    """Wilder ADX(14) with +DI/-DI. +DI/-DI start at row `period`, ADX at row `2 * period - 1`.

    A window with zero true range gives DI = 0 and DX = 0.
    """
    h, lo, c = (s.to_numpy(dtype=float) for s in (high, low, close))
    n = len(c)
    tr = np.full(n, np.nan)
    plus_dm = np.full(n, np.nan)
    minus_dm = np.full(n, np.nan)
    if n > 1:
        tr[1:] = np.maximum.reduce([h[1:] - lo[1:], np.abs(h[1:] - c[:-1]), np.abs(lo[1:] - c[:-1])])
        up, down = h[1:] - h[:-1], lo[:-1] - lo[1:]
        plus_dm[1:] = np.where((up > down) & (up > 0), up, 0.0)
        minus_dm[1:] = np.where((down > up) & (down > 0), down, 0.0)
    tr_s, plus_s, minus_s = (_wilder_sum(a, 1, period) for a in (tr, plus_dm, minus_dm))
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = np.where(tr_s > 0, 100 * plus_s / tr_s, np.where(np.isnan(tr_s), np.nan, 0.0))
        minus_di = np.where(tr_s > 0, 100 * minus_s / tr_s, np.where(np.isnan(tr_s), np.nan, 0.0))
        di_sum = plus_di + minus_di
        dx = np.where(di_sum > 0, 100 * np.abs(plus_di - minus_di) / di_sum, np.where(np.isnan(di_sum), np.nan, 0.0))
    adx = np.full(n, np.nan)
    if n >= 2 * period:
        adx[2 * period - 1] = dx[period : 2 * period].mean()
        for i in range(2 * period, n):
            adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period
    return pd.DataFrame({"ADX": adx, "plus_di": plus_di, "minus_di": minus_di}, index=close.index)


def _all_indicators(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.DataFrame:
    return pd.concat([_rsi(close).rename("RSI"), _macd(close), _adx(high, low, close)], axis=1)


def _price_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    cols = []
    for short, long in _PRICE_ALIASES.items():
        if short in df.columns:
            cols.append(short)
        elif long in df.columns:
            cols.append(long)
        else:
            raise ValueError(f"missing price column '{short}' (or '{long}')")
    return cols[0], cols[1], cols[2]


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the ``*_hours`` and ``*_days`` indicator columns added."""
    if "t" not in df.columns:
        raise ValueError("missing column 't'")
    c_col, h_col, l_col = _price_columns(df)

    out = df.copy()
    out["t"] = pd.to_datetime(out["t"])
    t_utc = out["t"].dt.tz_localize("UTC") if out["t"].dt.tz is None else out["t"].dt.tz_convert("UTC")
    if not t_utc.is_monotonic_increasing:
        raise ValueError("column 't' must be sorted ascending")
    close, high, low = out[c_col], out[h_col], out[l_col]

    hourly = _all_indicators(high, low, close)
    for name in hourly.columns:
        out[f"{name}_hours"] = hourly[name]

    session = t_utc.dt.tz_convert(SESSION_TZ).dt.date
    daily_bars = pd.DataFrame({"c": close, "h": high, "l": low}).groupby(session).agg(
        c=("c", "last"), h=("h", "max"), l=("l", "min")
    )
    daily = _all_indicators(daily_bars["h"], daily_bars["l"], daily_bars["c"]).shift(1)
    for name in daily.columns:
        out[f"{name}_days"] = session.map(daily[name])

    return out
