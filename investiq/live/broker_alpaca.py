"""Alpaca adapter for the live engine: implements the `Broker` protocol on alpaca-py's `TradingClient`.

What this module adds on top of alpaca-py (see the findings in the P3a report):
- alpaca-py sets no request timeout, so every request goes through a `requests.Session` that always sets one.
- alpaca-py retries 429/504 by itself (3 times, 3 s apart); that is switched off so it does not stack with ours.
- Retries (exponential backoff with full jitter) on 429, 5xx, timeouts and connection errors only.
- `submit` is idempotent on `client_order_id`: the order is looked up before every retry.
- Live mode is refused unless `check_trading_allowed` passes, and the client must point at the expected endpoint.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, TypeVar

import requests
from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest

from investiq.live.errors import BrokerError, BrokerUnavailable, LiveTradingRefused, OrderRejected, RateLimited
from investiq.live.types import AccountSnapshot, MarketClock, OrderIntent, OrderStatus, Position, SubmittedOrder
from investiq.settings import Settings, TradingNotAllowed, check_trading_allowed

T = TypeVar("T")

_STATUS: dict[str, OrderStatus] = {
    "new": "new",
    "pending_new": "new",
    "accepted": "accepted",
    "accepted_for_bidding": "accepted",
    "partially_filled": "partially_filled",
    "filled": "filled",
    "canceled": "canceled",
    "rejected": "rejected",
    "expired": "expired",
}


class _TimeoutSession(requests.Session):
    """A session whose requests always carry a timeout (connect and read, in seconds)."""

    def __init__(self, timeout: float) -> None:
        super().__init__()
        self._timeout = timeout

    def request(self, method, url, **kwargs):  # type: ignore[override]
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self._timeout
        return super().request(method, url, **kwargs)


def _enum_value(value: Any) -> str:
    return str(getattr(value, "value", value)).lower()


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _float(value: Any, name: str) -> float:
    if value is None:
        raise BrokerError(f"broker response is missing {name}")
    return float(value)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _message(exc: APIError) -> str:
    try:
        return str(exc.message)
    except (ValueError, KeyError, TypeError):  # body is not the usual {"code", "message"} JSON
        return str(exc)


class AlpacaBroker:
    def __init__(
        self,
        settings: Settings,
        *,
        confirm_live: bool = False,
        client: TradingClient | None = None,
        max_attempts: int = 4,
        base_delay: float = 0.5,
        max_delay: float = 8.0,
        timeout: float = 10.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        live = settings.trading_mode == "live"
        if live or client is None:
            try:
                check_trading_allowed(settings, confirm_live)
            except TradingNotAllowed as exc:
                raise (LiveTradingRefused if live else BrokerError)(str(exc)) from exc
        if client is None:
            client = TradingClient(
                settings.api_key_id.get_secret_value(),  # type: ignore[union-attr]  # check_trading_allowed ran
                settings.api_secret_key.get_secret_value(),  # type: ignore[union-attr]
                paper=not live,
            )
        self._check_endpoint(client, settings.trading_base_url)
        self._harden(client, timeout)
        self._client = client
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self._max_delay = max_delay
        self._sleep = sleep

    @staticmethod
    def _check_endpoint(client: Any, expected: str) -> None:
        actual = _enum_value(getattr(client, "_base_url", None))
        if actual != expected.lower():
            raise BrokerError(f"client points at {actual!r}, expected {expected!r}")

    @staticmethod
    def _harden(client: Any, timeout: float) -> None:
        """Timeout on every request and no alpaca-py retries. A client without a requests session (a test fake)
        makes no HTTP calls, so there is nothing to harden."""
        if hasattr(client, "_session"):
            client._session = _TimeoutSession(timeout)
            client._retry = 0  # alpaca-py only retries while `retry > 0`; its constructor cannot set 0 (falsy)

    # --- Broker protocol -----------------------------------------------------------------------------------------

    def get_clock(self) -> MarketClock:
        clock = self._call(self._client.get_clock)
        return MarketClock(
            timestamp=_utc(clock.timestamp),
            is_open=bool(clock.is_open),
            next_open=_utc(clock.next_open),
            next_close=_utc(clock.next_close),
        )

    def get_account(self) -> AccountSnapshot:
        account = self._call(self._client.get_account)
        positions = self._call(self._client.get_all_positions)
        return AccountSnapshot(
            timestamp=datetime.now(UTC),
            equity=_float(account.equity, "equity"),
            cash=_float(account.cash, "cash"),
            buying_power=_float(account.buying_power, "buying_power"),
            last_equity=_float(account.last_equity, "last_equity"),
            positions={p.symbol: p for p in map(self._to_position, positions)},
        )

    def list_open_orders(self) -> list[SubmittedOrder]:
        request = GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
        return [self._to_order(o) for o in self._call(lambda: self._client.get_orders(filter=request))]

    def get_order(self, client_order_id: str) -> SubmittedOrder | None:
        return self._call(lambda: self._lookup(client_order_id))

    def submit(self, intent: OrderIntent) -> SubmittedOrder:
        """Place a market DAY order. If this raises BrokerUnavailable the order may still exist at the broker (the
        last attempt can time out after creation): the caller must `get_order(client_order_id)` before giving up."""
        request = MarketOrderRequest(
            symbol=intent.symbol,
            side=OrderSide(intent.side),
            time_in_force=TimeInForce.DAY,
            client_order_id=intent.client_order_id,
            notional=intent.notional,
            qty=intent.qty,
        )
        return self._call(lambda: self._submit_once(request, intent), lambda: self._lookup(intent.client_order_id))

    def cancel_all_orders(self) -> None:
        self._call(self._client.cancel_orders)

    def close_all_positions(self) -> None:
        self.cancel_all_orders()
        results = self._call(self._client.close_all_positions)
        failed = [r for r in results if r.status is not None and r.status >= 400]
        if failed:
            raise OrderRejected(f"could not close {', '.join(str(r.symbol) for r in failed)}")

    # --- requests ------------------------------------------------------------------------------------------------

    def _lookup(self, client_order_id: str) -> SubmittedOrder | None:
        """One lookup, no retry: None when the broker has no such order."""
        try:
            return self._to_order(self._client.get_order_by_client_id(client_order_id))
        except APIError as exc:
            if exc.status_code == 404:
                return None
            raise

    def _submit_once(self, request: MarketOrderRequest, intent: OrderIntent) -> SubmittedOrder:
        try:
            return self._to_order(self._client.submit_order(request))
        except APIError as exc:
            # Alpaca answers 422 when the client_order_id is taken: the order we wanted already exists.
            if exc.status_code == 422 and "client_order_id" in _message(exc).lower():
                existing = self._lookup(intent.client_order_id)
                if existing is not None:
                    return existing
            raise

    def _call(self, fn: Callable[[], T], before_retry: Callable[[], T | None] | None = None) -> T:
        """Run `fn`, retrying transient failures with full-jitter exponential backoff.

        `before_retry` runs before every retry (not the first attempt); a non-None result is returned instead of
        calling `fn` again. That is how a submit whose first try timed out after the broker created the order does
        not create a second one.
        """
        for attempt in range(1, self._max_attempts + 1):
            try:
                if attempt > 1 and before_retry is not None:
                    found = before_retry()
                    if found is not None:
                        return found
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
    def _classify(exc: Exception) -> BrokerError:
        if isinstance(exc, BrokerError):
            return exc
        if isinstance(exc, APIError):
            status, message = exc.status_code, _message(exc)
            if status == 429:
                return RateLimited(f"HTTP 429: {message}")
            if status is not None and status >= 500:
                return BrokerUnavailable(f"HTTP {status}: {message}")
            return OrderRejected(f"HTTP {status}: {message}")
        if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
            return BrokerUnavailable(f"{type(exc).__name__}: {exc}")
        raise exc

    # --- mapping -------------------------------------------------------------------------------------------------

    @staticmethod
    def _to_position(p: Any) -> Position:
        qty = float(p.qty)
        if _enum_value(p.side) == "short" and qty > 0:
            qty = -qty
        price = p.current_price if p.current_price is not None else p.avg_entry_price
        market_value = float(p.market_value) if p.market_value is not None else qty * float(price)
        return Position(symbol=p.symbol, qty=qty, market_value=market_value, avg_entry_price=float(p.avg_entry_price))

    @staticmethod
    def _to_order(o: Any) -> SubmittedOrder:
        return SubmittedOrder(
            client_order_id=o.client_order_id,
            broker_order_id=str(o.id),
            symbol=o.symbol,
            side=_enum_value(o.side),  # type: ignore[arg-type]
            status=_STATUS.get(_enum_value(o.status), "other"),
            submitted_at=_utc(o.submitted_at),
            notional=_optional_float(o.notional),
            qty=_optional_float(o.qty),
            filled_qty=_optional_float(o.filled_qty) or 0.0,
            filled_avg_price=_optional_float(o.filled_avg_price),
        )
