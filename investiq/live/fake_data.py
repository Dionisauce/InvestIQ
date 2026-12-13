"""In-memory `DataSource` for tests and dry runs: slices completed sessions out of a pre-built daily frame."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

import pandas as pd

# A regular session lasts 6.5 hours. shortcut: early-close days are treated as full-length sessions, which only
# matters for a fake that reads a frame; the real source asks the exchange calendar.
SESSION_LENGTH = timedelta(hours=6, minutes=30)


class FakeDataSource:
    """`closes`: index = session open (tz-aware UTC), columns = symbols. `prices(symbol)` gives the latest price and
    may raise KeyError for an unknown symbol."""

    def __init__(self, closes: pd.DataFrame, prices: Callable[[str], float]) -> None:
        if closes.index.tz is None:
            raise ValueError("closes must have a tz-aware index")
        self._closes = closes.sort_index()
        self._prices = prices

    def daily_closes(self, symbols: list[str], now: datetime, lookback_sessions: int) -> pd.DataFrame:
        """The last `lookback_sessions` sessions that were over at `now`; a session still in progress is excluded."""
        done = self._closes[self._closes.index + SESSION_LENGTH <= pd.Timestamp(now)]
        return done.reindex(columns=symbols).tail(lookback_sessions)

    def latest_prices(self, symbols: list[str]) -> dict[str, float]:
        prices = {}
        for symbol in symbols:
            try:
                prices[symbol] = float(self._prices(symbol))
            except KeyError:
                continue
        return prices
