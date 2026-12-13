"""Point-in-time dataset: one wide table per field (rows = bar start times, columns = symbol names).

Rules that keep it free of look-ahead and of cross-symbol mixing:

* Each symbol is loaded, cut at its `valid_from` (reused tickers), aggregated to the timeframe and given its
  indicators ALONE; only then are the symbols aligned to the union of their bar times.
* Nothing is ever filled backwards. Prices are carried forward by at most one bar (`FFILL_LIMIT`); a longer
  hole stays NaN. Volume and indicators are never carried forward.
* Indicator columns come from `investiq.features.indicators` (see its timing convention): row `t` only
  uses data up to the close of bar `t`, so cutting the stores at any bar start leaves earlier rows unchanged.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from investiq.data import sessions, store
from investiq.data.universe import valid_from
from investiq.features.indicators import add_indicators

Timeframe = Literal["1H", "1D"]
TIMEFRAMES = ("1H", "1D")
FFILL_LIMIT = 1
PRICES = ["open", "high", "low", "close"]
BASE_FIELDS = [*PRICES, "volume"]


@dataclass(frozen=True)
class Panel:
    timeframe: str
    fields: dict[str, pd.DataFrame]

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.fields["close"].index

    @property
    def symbols(self) -> list[str]:
        return list(self.fields["close"].columns)


def _check_timeframe(timeframe: str) -> None:
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"timeframe must be one of {TIMEFRAMES}, got {timeframe!r}")


def _symbol_frame(symbol: str, data_dir, timeframe: str, with_indicators: bool) -> pd.DataFrame:
    bars = store.load(symbol, data_dir)
    start = valid_from(symbol)
    if start is not None:
        bars = bars[bars["t"] >= start]
    if bars.empty:
        raise ValueError(f"{symbol}: no bars on or after {start}" if start is not None else f"{symbol}: no bars")
    bars = sessions.to_hourly(bars) if timeframe == "1H" else sessions.to_daily(bars)
    if bars.empty:
        raise ValueError(f"{symbol}: no regular-session bars")
    bars = bars[["t", *BASE_FIELDS]]
    if with_indicators:
        bars = add_indicators(bars)
    return bars.set_index("t")


def _carry_prices(fields: dict[str, pd.DataFrame]) -> None:
    """Fill a missing bar's open/high/low/close with the previous close, for at most FFILL_LIMIT bars in a row."""
    close = fields["close"]
    carried = close.ffill(limit=FFILL_LIMIT)
    filled = close.isna() & carried.notna()
    for name in PRICES:
        fields[name] = fields[name].where(~filled, carried)


def build_panel(symbols, data_dir, timeframe: Timeframe, with_indicators: bool = True) -> Panel:
    """Build the panel for `symbols` (sorted, duplicates dropped) from the 30-minute stores under `data_dir`."""
    _check_timeframe(timeframe)
    names = sorted(set(symbols))
    if not names:
        raise ValueError("no symbols given")
    frames = {s: _symbol_frame(s, data_dir, timeframe, with_indicators) for s in names}
    index = frames[names[0]].index
    for frame in frames.values():
        index = index.union(frame.index)
    index = index.rename("t")
    columns = next(iter(frames.values())).columns
    fields = {
        name: pd.DataFrame({s: frames[s][name].reindex(index) for s in names}, columns=names)
        for name in columns
    }
    _carry_prices(fields)
    return Panel(timeframe, fields)


def gap_report(panel: Panel) -> pd.DataFrame:
    """Runs of two or more consecutive bars a symbol lacks between its first and last real bar.

    A real bar has a volume (volume is never carried forward). `start` and `end` are the first and last missing
    bar times; `bars_missing` counts rows of the panel index. Of those, all but the first are NaN in the prices.
    shortcut: gaps are measured against the union index, so a hole that every symbol shares is invisible;
    switch to the NYSE session grid if the dataset ever holds a single symbol.
    """
    rows = []
    volume = panel.fields["volume"]
    for symbol in volume.columns:
        present = volume[symbol].notna()
        if not present.any():
            continue
        first, last = present.idxmax(), present[::-1].idxmax()
        inside = ~present[first:last]
        run = (inside != inside.shift()).cumsum()
        for _, block in inside[inside].groupby(run[inside]):
            if len(block) > FFILL_LIMIT:
                rows.append((symbol, block.index[0], block.index[-1], len(block)))
    return pd.DataFrame(rows, columns=["symbol", "start", "end", "bars_missing"])


def _field_path(data_dir, timeframe: str, field: str) -> Path:
    return Path(data_dir) / "processed" / timeframe / f"{field}.parquet"


def save_panel(panel: Panel, data_dir) -> Path:
    """Write one `<field>.parquet` per field to `<data_dir>/processed/<timeframe>/`; stale field files are removed."""
    _check_timeframe(panel.timeframe)
    folder = _field_path(data_dir, panel.timeframe, "x").parent
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("*.parquet"):
        if stale.stem not in panel.fields:
            stale.unlink()
    for name, frame in panel.fields.items():
        path = _field_path(data_dir, panel.timeframe, name)
        tmp = path.with_name(f"{path.name}.tmp")
        try:
            frame.to_parquet(tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return folder


def load_panel(data_dir, timeframe: Timeframe) -> Panel:
    _check_timeframe(timeframe)
    folder = _field_path(data_dir, timeframe, "x").parent
    paths = {p.stem: p for p in folder.glob("*.parquet")}
    if "close" not in paths:
        raise FileNotFoundError(f"no panel under {folder}; run `investiq features build`")
    order = [*(f for f in BASE_FIELDS if f in paths), *sorted(set(paths) - set(BASE_FIELDS))]
    return Panel(timeframe, {name: pd.read_parquet(paths[name]) for name in order})
