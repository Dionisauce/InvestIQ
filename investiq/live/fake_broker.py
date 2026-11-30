"""In-memory deterministic broker for tests of the trading loop. Implements the `Broker` protocol.

Orders are accepted on `submit` and only filled when the test calls `fill_pending()`, like a real market order that
fills after the call returns. Failure hooks simulate a broker that refuses or drops a request.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from investiq.live.errors import BrokerError
from investiq.live.types import AccountSnapshot, MarketClock, OrderIntent, Position, SubmittedOrder

_OPEN = ("new", "accepted", "partially_filled")
_EPS = 1e-9


class FakeBroker:
    def __init__(self, cash: float, prices: Callable[[str], float], clock: Callable[[], MarketClock]) -> None:
        self.cash = float(cash)
        self.last_equity = float(cash)  # settable: equity at the previous close
        self._prices = prices
        self._clock = clock
        self._qty: dict[str, float] = {}
        self._avg: dict[str, float] = {}
        self._orders: dict[str, SubmittedOrder] = {}
        self._failures: list[tuple[BrokerError, bool]] = []
        self._close_seq = 0

    # --- failure hooks -------------------------------------------------------------------------------------------

    def fail_next_submit(self, error: BrokerError, *, after_create: bool = False) -> None:
        """Make one future `submit` raise `error`. With `after_create` the order is created first, which is what a
        timeout after the broker accepted the request looks like. Hooks are consumed in the order they were set."""
        self._failures.append((error, after_create))

    # --- Broker protocol -----------------------------------------------------------------------------------------

    def get_clock(self) -> MarketClock:
        return self._clock()

    def get_account(self) -> AccountSnapshot:
        positions = {
            symbol: Position(symbol, qty, qty * self._prices(symbol), self._avg[symbol])
            for symbol, qty in self._qty.items()
        }
        equity = self.cash + sum(p.market_value for p in positions.values())
        return AccountSnapshot(
            timestamp=self._clock().timestamp,
            equity=equity,
            cash=self.cash,
            buying_power=self.cash,
            last_equity=self.last_equity,
            positions=positions,
        )

    def list_open_orders(self) -> list[SubmittedOrder]:
        return [o for o in self._orders.values() if o.status in _OPEN]

    def get_order(self, client_order_id: str) -> SubmittedOrder | None:
        return self._orders.get(client_order_id)

    def submit(self, intent: OrderIntent) -> SubmittedOrder:
        failure = self._failures.pop(0) if self._failures else None
        if failure is not None and not failure[1]:
            raise failure[0]
        order = self._orders.get(intent.client_order_id)
        if order is None:
            order = self._create(intent)
        if failure is not None:
            raise failure[0]
        return order

    def cancel_all_orders(self) -> None:
        for cid, order in self._orders.items():
            if order.status in _OPEN:
                self._orders[cid] = replace(order, status="canceled")

    def close_all_positions(self) -> None:
        self.cancel_all_orders()
        for symbol, qty in list(self._qty.items()):
            self._close_seq += 1
            self._create(OrderIntent(symbol, "sell", f"close-{symbol}-{self._close_seq}", qty=qty))

    # --- test driver ---------------------------------------------------------------------------------------------

    def fill_pending(self) -> list[SubmittedOrder]:
        """Fill every open order at the current price. A buy without enough cash or a sell of more than the held
        quantity is rejected instead, so a test cannot silently go short or negative on cash."""
        done = []
        for cid, order in list(self._orders.items()):
            if order.status not in _OPEN:
                continue
            price = self._prices(order.symbol)
            qty = order.qty if order.qty is not None else order.notional / price
            held = self._qty.get(order.symbol, 0.0)
            if order.side == "buy" and qty * price > self.cash + _EPS:
                new = replace(order, status="rejected")
            elif order.side == "sell" and qty > held + _EPS:
                new = replace(order, status="rejected")
            else:
                self._apply_fill(order.symbol, order.side, qty, price)
                new = replace(order, status="filled", filled_qty=qty, filled_avg_price=price)
            self._orders[cid] = new
            done.append(new)
        return done

    # --- internals -----------------------------------------------------------------------------------------------

    def _create(self, intent: OrderIntent) -> SubmittedOrder:
        order = SubmittedOrder(
            client_order_id=intent.client_order_id,
            broker_order_id=f"fake-{len(self._orders) + 1}",
            symbol=intent.symbol,
            side=intent.side,
            status="accepted",
            submitted_at=self._clock().timestamp,
            notional=intent.notional,
            qty=intent.qty,
        )
        self._orders[intent.client_order_id] = order
        return order

    def _apply_fill(self, symbol: str, side: str, qty: float, price: float) -> None:
        held = self._qty.get(symbol, 0.0)
        if side == "buy":
            self.cash -= qty * price
            self._avg[symbol] = (self._avg.get(symbol, 0.0) * held + price * qty) / (held + qty)
            self._qty[symbol] = held + qty
        else:
            self.cash += qty * price
            remaining = held - qty
            if remaining <= _EPS:
                self._qty.pop(symbol, None)
                self._avg.pop(symbol, None)
            else:
                self._qty[symbol] = remaining
