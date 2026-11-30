"""One Parquet file of adjusted 30-minute bars per symbol: `<data_dir>/bars/30Min/<SYMBOL>.parquet`."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from investiq.data.bars import fetch_bars

TIMEFRAME = "30Min"
_OHLC = ["open", "high", "low", "close"]
_SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9.\-]*")


@dataclass(frozen=True)
class RefreshResult:
    symbol: str
    rows: int
    first: pd.Timestamp
    last: pd.Timestamp
    changed_past: bool


def bars_path(symbol: str, data_dir) -> Path:
    if not _SYMBOL.fullmatch(symbol):
        raise ValueError(f"invalid symbol {symbol!r}")
    return Path(data_dir) / "bars" / TIMEFRAME / f"{symbol}.parquet"


def load(symbol: str, data_dir) -> pd.DataFrame:
    return pd.read_parquet(bars_path(symbol, data_dir))


def _changed_past(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    """True when any bar present in both frames has an OHLC value differing by more than 1e-9 relative."""
    both = old.merge(new, on="t", suffixes=("_old", "_new"))
    return any(
        not np.isclose(both[f"{c}_new"], both[f"{c}_old"], rtol=1e-9, atol=0).all() for c in _OHLC
    )


def refresh(symbol: str, client, data_dir, start="2017-01-01", end=None) -> RefreshResult:
    """Re-download the full adjusted history and replace the file atomically.

    Adjustments rewrite past prices, so appending to an old file would mix price bases. An empty download
    raises instead of replacing the file, so a bad response cannot wipe stored history.
    """
    path = bars_path(symbol, data_dir)
    new = fetch_bars(client, symbol, start, end, TIMEFRAME)
    if new.empty:
        raise ValueError(f"{symbol}: Alpaca returned no bars; kept the existing file")

    changed = path.exists() and _changed_past(pd.read_parquet(path), new)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        new.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return RefreshResult(symbol, len(new), new["t"].iloc[0], new["t"].iloc[-1], changed)
