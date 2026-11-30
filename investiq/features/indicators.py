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

import pandas as pd

SESSION_TZ = "America/New_York"

_PRICE_ALIASES = {"c": "close", "h": "high", "l": "low"}


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gains = delta.where(delta > 0, 0)
    losses = -delta.where(delta < 0, 0)
    avg_gain = gains.rolling(window=period, min_periods=period).mean()
    avg_loss = losses.rolling(window=period, min_periods=period).mean()
    return 100 - (100 / (1 + avg_gain / avg_loss))


def _macd(close: pd.Series, short: int = 12, long: int = 26, signal: int = 9) -> pd.DataFrame:
    line = close.ewm(span=short, adjust=True).mean() - close.ewm(span=long, adjust=True).mean()
    sig = line.ewm(span=signal, adjust=True).mean()
    return pd.DataFrame({"MACD_line": line, "signal_line": sig, "MACD_histogram": line - sig})


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)
    tr_s = tr.ewm(span=period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / tr_s
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / tr_s
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return pd.DataFrame({"ADX": dx.ewm(span=period, adjust=False).mean(), "plus_di": plus_di, "minus_di": minus_di})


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
