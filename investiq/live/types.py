"""Types shared by the live engine: broker adapter (3.1), risk manager (3.3) and trading loop (3.2).

Plain frozen dataclasses with no behaviour, so every component can be tested against the same shapes.
Money is in account currency (USD), quantities in shares (fractional allowed), times are tz-aware UTC.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    import pandas as pd

Side = Literal["buy", "sell"]
OrderStatus = Literal["new", "accepted", "partially_filled", "filled", "canceled", "rejected", "expired", "other"]


@dataclass(frozen=True)
class OrderIntent:
    """An order the engine wants to place. Exactly one of `notional` and `qty` is set.

    `client_order_id` is chosen by the engine and makes submission idempotent: submitting the same id twice
    must never create two orders.
    """

    symbol: str
    side: Side
    client_order_id: str
    notional: float | None = None
    qty: float | None = None

    def __post_init__(self) -> None:
        if (self.notional is None) == (self.qty is None):
            raise ValueError("exactly one of notional and qty must be set")
        amount = self.notional if self.notional is not None else self.qty
        if not amount > 0:
            raise ValueError("notional/qty must be positive")


@dataclass(frozen=True)
class Position:
    symbol: str
    qty: float  # negative for a short position
    market_value: float
    avg_entry_price: float


@dataclass(frozen=True)
class AccountSnapshot:
    timestamp: datetime
    equity: float
    cash: float
    buying_power: float
    last_equity: float  # equity at the previous trading day's close (Alpaca `last_equity`)
    positions: dict[str, Position] = field(default_factory=dict)


@dataclass(frozen=True)
class SubmittedOrder:
    client_order_id: str
    broker_order_id: str
    symbol: str
    side: Side
    status: OrderStatus
    submitted_at: datetime
    notional: float | None = None
    qty: float | None = None
    filled_qty: float = 0.0
    filled_avg_price: float | None = None


@dataclass(frozen=True)
class MarketClock:
    timestamp: datetime
    is_open: bool
    next_open: datetime
    next_close: datetime


class DataSource(Protocol):
    """Recent completed daily bars for the live loop (task 3.2).

    `daily_closes` returns a wide frame (index = session start, tz-aware UTC; columns = the requested symbols)
    holding regular-session daily closes for at least the last `lookback_sessions` COMPLETED sessions as of `now`.
    A session still in progress at `now` must never appear, so the live loop decides on exactly the bars a backtest
    would have had. Symbols with no data yet are all-NaN columns.
    """

    def daily_closes(self, symbols: list[str], now: datetime, lookback_sessions: int) -> pd.DataFrame: ...

    def latest_prices(self, symbols: list[str]) -> dict[str, float]:
        """Latest trade price per symbol, used to size orders. Symbols without a price are omitted."""
        ...


class Broker(Protocol):
    """What the trading loop needs from a broker. Implemented by the Alpaca adapter and an in-memory fake."""

    def get_clock(self) -> MarketClock: ...

    def get_account(self) -> AccountSnapshot: ...

    def list_open_orders(self) -> list[SubmittedOrder]: ...

    def get_order(self, client_order_id: str) -> SubmittedOrder | None: ...

    def submit(self, intent: OrderIntent) -> SubmittedOrder: ...

    def cancel_all_orders(self) -> None: ...

    def close_all_positions(self) -> None: ...
