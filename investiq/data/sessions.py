"""NYSE regular-session filtering and session-aligned aggregation of 30-minute bars.

Uses the offline `exchange_calendars` XNYS calendar, so holidays, early closes (13:00 ET) and DST are handled
by the calendar. A bar's `t` is its START in UTC; an aggregated bar's `t` is its start too.
"""

import logging
from datetime import timedelta
from functools import cache

import numpy as np
import pandas as pd

# Built from datetime.timedelta: pd.Timedelta(minutes=30) raises NumPy's generic-timedelta DeprecationWarning
# (pandas 2.3.3 with numpy 2.5).
BAR = pd.Timedelta(timedelta(minutes=30))
HOUR = pd.Timedelta(timedelta(hours=1))

log = logging.getLogger(__name__)


@cache
def xnys_sessions() -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Opens and closes (UTC) of every XNYS session since 2016, from the offline calendar. Cached."""
    import exchange_calendars as xcals

    calendar = xcals.get_calendar("XNYS", start="2016-01-01")
    return pd.DatetimeIndex(calendar.opens), pd.DatetimeIndex(calendar.closes)


_sessions = xnys_sessions  # old private name; other modules and tests still import it


def _session_index(t: pd.Series) -> np.ndarray:
    """Per bar: index of the session whose [open, close] contains the whole 30-minute bar, else -1."""
    opens, closes = _sessions()
    i = opens.searchsorted(pd.DatetimeIndex(t), side="right") - 1
    inside = (i >= 0) & (pd.DatetimeIndex(t) + BAR <= closes[np.maximum(i, 0)])
    return np.where(inside, i, -1)


def regular_session_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the bars that lie entirely inside a regular NYSE session."""
    return df[_session_index(df["t"]) >= 0].reset_index(drop=True)


def _aggregate(df: pd.DataFrame, start: pd.Series) -> pd.DataFrame:
    work = df.assign(start=start.to_numpy(), pv=df["vwap"] * df["volume"])
    grouped = work.sort_values("t").groupby("start", sort=True)
    volume = grouped["volume"].sum()
    out = pd.DataFrame(
        {
            "open": grouped["open"].first(),
            "high": grouped["high"].max(),
            "low": grouped["low"].min(),
            "close": grouped["close"].last(),
            "volume": volume,
            "trade_count": grouped["trade_count"].sum(min_count=1),
            "vwap": grouped["pv"].sum(min_count=1) / volume.where(volume > 0),
        }
    )
    out.index.name = "t"
    return out.reset_index()[df.columns]


def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Hours counted from the session open (9:30-10:30 ... 15:30-16:00); a short last bar stays short."""
    idx = _session_index(df["t"])
    keep = idx >= 0
    df, idx = df[keep], idx[keep]
    opens = _sessions()[0][idx]
    hour = (pd.DatetimeIndex(df["t"]) - opens) // HOUR
    return _aggregate(df, pd.Series(opens + hour * HOUR, index=df.index))


def to_daily(df: pd.DataFrame, require_complete: bool = False) -> pd.DataFrame:
    """One bar per session; `t` is the session open.

    With `require_complete=True`, a session whose last regular 30-minute bar (the one ending at the session close)
    is missing is dropped, and the dropped session dates are logged as a warning: its close would not be the
    session close.
    """
    idx = _session_index(df["t"])
    keep = idx >= 0
    df, idx = df[keep], idx[keep]
    if require_complete:
        closes = xnys_sessions()[1]
        has_last = (pd.DatetimeIndex(df["t"]) + BAR == closes[idx]) if len(df) else np.zeros(0, dtype=bool)
        incomplete = np.setdiff1d(idx, idx[has_last])
        if len(incomplete):
            opens = xnys_sessions()[0][incomplete].tz_convert("America/New_York")
            log.warning(
                "to_daily: dropped %d session(s) missing the last 30-minute bar: %s",
                len(incomplete),
                ", ".join(str(d) for d in opens.date),
            )
            df, idx = df[~np.isin(idx, incomplete)], idx[~np.isin(idx, incomplete)]
    return _aggregate(df, pd.Series(xnys_sessions()[0][idx], index=df.index))
