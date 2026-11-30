"""Adjusted historical bars from Alpaca (alpaca-py).

alpaca-py follows `next_page_token` itself: `StockHistoricalDataClient.get_stock_bars` calls
`BaseClient._get_marketdata`, which requests 10 000 items per page until the token is empty and merges every
page into one result in memory. `fetch_bars` therefore makes one call and does no paging of its own.
"""

import re

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from investiq.settings import Settings

COLUMNS = ["t", "open", "high", "low", "close", "volume", "trade_count", "vwap"]
_UNITS = {"min": TimeFrameUnit.Minute, "hour": TimeFrameUnit.Hour, "day": TimeFrameUnit.Day}


class MissingApiKeys(RuntimeError):
    """Raised when the Alpaca API keys are not configured."""


def make_client(settings: Settings) -> StockHistoricalDataClient:
    missing = [
        name
        for name, value in (("APCA_API_KEY_ID", settings.api_key_id), ("APCA_API_SECRET_KEY", settings.api_secret_key))
        if value is None
    ]
    if missing:
        raise MissingApiKeys(f"missing {', '.join(missing)}: set them in the environment or .env")
    return StockHistoricalDataClient(
        settings.api_key_id.get_secret_value(), settings.api_secret_key.get_secret_value()
    )


def _timeframe(text: str) -> TimeFrame:
    match = re.fullmatch(r"(\d+)(Min|Hour|Day)", text, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"unsupported timeframe {text!r}; use e.g. 30Min, 1Hour, 1Day")
    return TimeFrame(int(match.group(1)), _UNITS[match.group(2).lower()])


def _utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _empty() -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS})
    frame["t"] = pd.Series(dtype="datetime64[ns, UTC]")
    return frame


def fetch_bars(client, symbol: str, start, end=None, timeframe: str = "30Min") -> pd.DataFrame:
    """Split- and dividend-adjusted SIP bars for one symbol, sorted and deduplicated on `t` (UTC).

    `start`/`end` are anything pandas parses; naive values are read as UTC. `end=None` means now.
    """
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=_timeframe(timeframe),
        start=_utc(start),
        end=None if end is None else _utc(end),
        adjustment=Adjustment.ALL,
        feed=DataFeed.SIP,
    )
    bars = client.get_stock_bars(request).data.get(symbol, [])
    if not bars:
        return _empty()
    frame = pd.DataFrame(
        {
            "t": [b.timestamp for b in bars],
            "open": [b.open for b in bars],
            "high": [b.high for b in bars],
            "low": [b.low for b in bars],
            "close": [b.close for b in bars],
            "volume": [b.volume for b in bars],
            "trade_count": [b.trade_count for b in bars],
            "vwap": [b.vwap for b in bars],
        }
    )
    frame["t"] = pd.to_datetime(frame["t"], utc=True)
    for column in COLUMNS[1:]:
        frame[column] = frame[column].astype("float64")
    return frame.sort_values("t").drop_duplicates("t", keep="last").reset_index(drop=True)
