"""Alpaca market data for the live loop: implements the `DataSource` protocol on alpaca-py's data client.

- `daily_closes` uses the same bars as the historical store (30-minute, split/dividend adjusted, SIP) aggregated with
  `sessions.to_daily`, so live inputs match backtest inputs. Only sessions already closed at `now` are returned.
- `latest_prices` makes one latest-trade request for all symbols (feed `iex`, which every account may query).
- Hardening is the same as the broker adapter: a timeout on every request, alpaca-py's own retry switched off, and our
  retries (exponential backoff with full jitter) on 429, 5xx, timeouts and connection errors only.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from datetime import datetime
from typing import TypeVar

import pandas as pd
import requests
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestTradeRequest

from investiq.data.bars import fetch_bars, make_client
from investiq.data.sessions import _sessions, to_daily
from investiq.live.broker_alpaca import _TimeoutSession
from investiq.live.errors import BrokerError, BrokerUnavailable, RateLimited
from investiq.settings import Settings

T = TypeVar("T")

# Extra completed sessions fetched on top of `lookback_sessions`, so a late or missing bar does not shorten the window.
MARGIN_SESSIONS = 2


def _message(exc: APIError) -> str:
    try:
        return str(exc.message)
    except (ValueError, KeyError, TypeError):  # body is not the usual {"code", "message"} JSON
        return str(exc)


class AlpacaDataSource:
    def __init__(
        self,
        settings: Settings,
        *,
        client: StockHistoricalDataClient | None = None,
        timeout: float = 10.0,
        max_attempts: int = 4,
        base_delay: float = 0.5,
        max_delay: float = 8.0,
        sleep: Callable[[float], None] = time.sleep,
        latest_feed: str = "iex",
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if client is None:
            client = make_client(settings)
        if hasattr(client, "_session"):  # a test fake has no HTTP session, so nothing to harden
            client._session = _TimeoutSession(timeout)
            client._retry = 0  # alpaca-py only retries while `retry > 0`; its constructor cannot set 0 (falsy)
        self._client = client
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self._max_delay = max_delay
        self._sleep = sleep
        self._latest_feed = DataFeed(latest_feed.lower())
        # Single entry: the engine asks every minute for the same key until the next session closes.
        self._cache: tuple[tuple, pd.DataFrame] | None = None

    # --- DataSource protocol -------------------------------------------------------------------------------------

    def daily_closes(self, symbols: list[str], now: datetime, lookback_sessions: int) -> pd.DataFrame:
        """Closes of the completed sessions up to `now`, index = session open (UTC), columns = `symbols` in order.

        The index is every XNYS session from `lookback_sessions + MARGIN_SESSIONS` completed sessions back through the
        last completed one, so a symbol without bars is an all-NaN column and an in-progress or future session can
        never appear. Bars are requested only up to the last close: alpaca-py SIP data is unavailable on some plans for
        the most recent 15 minutes, and that error is raised as is (never replaced by a partial session).
        """
        if lookback_sessions < 1:
            raise ValueError("lookback_sessions must be at least 1")
        stamp = pd.Timestamp(now)
        if stamp.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        stamp = stamp.tz_convert("UTC")
        opens, closes = _sessions()
        last = int(closes.searchsorted(stamp, side="right")) - 1  # last session with close <= now
        if last < 0 or stamp > closes[-1]:
            raise ValueError(f"{stamp} is outside the XNYS calendar ({closes[0]} .. {closes[-1]})")
        first = max(0, last - lookback_sessions - MARGIN_SESSIONS + 1)
        key = (tuple(symbols), closes[last], lookback_sessions)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1].copy()

        index = opens[first : last + 1]
        out = pd.DataFrame(index=index, columns=list(dict.fromkeys(symbols)), dtype="float64")
        for symbol in out.columns:
            bars = self._call(lambda s=symbol: fetch_bars(self._client, s, opens[first], closes[last], "30Min"))
            if not bars.empty:
                daily = to_daily(bars)
                out[symbol] = daily.set_index("t")["close"].reindex(index)
        out = out[list(symbols)]
        out.index.name = None
        if not out.empty and out.iloc[-1].notna().all():  # never cache a session whose last bars have not arrived
            self._cache = (key, out.copy())
        return out

    def latest_prices(self, symbols: list[str]) -> dict[str, float]:
        if not symbols:
            return {}
        request = StockLatestTradeRequest(symbol_or_symbols=list(symbols), feed=self._latest_feed)
        trades = self._call(lambda: self._client.get_stock_latest_trade(request))
        return {s: float(trades[s].price) for s in symbols if s in trades and trades[s].price is not None}

    # --- requests ------------------------------------------------------------------------------------------------

    def _call(self, fn: Callable[[], T]) -> T:
        """Run `fn`, retrying transient failures with full-jitter exponential backoff."""
        for attempt in range(1, self._max_attempts + 1):
            try:
                return fn()
            except Exception as exc:
                error = self._classify(exc)
                if not isinstance(error, (RateLimited, BrokerUnavailable)) or attempt == self._max_attempts:
                    if error is exc:
                        raise
                    raise error from exc
                self._sleep(random.uniform(0, min(self._max_delay, self._base_delay * 2 ** (attempt - 1))))
        raise AssertionError("unreachable")

    @staticmethod
    def _classify(exc: Exception) -> Exception:
        if isinstance(exc, APIError):
            status, message = exc.status_code, _message(exc)
            if status == 429:
                return RateLimited(f"HTTP 429: {message}")
            if status is not None and status >= 500:
                return BrokerUnavailable(f"HTTP {status}: {message}")
            return BrokerError(f"HTTP {status}: {message}")
        if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
            return BrokerUnavailable(f"{type(exc).__name__}: {exc}")
        return exc
