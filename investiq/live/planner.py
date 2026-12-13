"""Order planning (task 3.2): turn target weights into order intents. Pure: no I/O, no clock, no broker.

Buys are sized by `notional`, sells by `qty` (capped at the held quantity, so a sell can never go short). The client
order id is a function of the session date, symbol and side only, so planning the same session twice yields the same
ids and the broker (and the store) can refuse the duplicate.
"""

from __future__ import annotations

from datetime import date

from investiq.live.types import AccountSnapshot, OrderIntent

_EPS = 1e-9


def client_order_id(session_date: date, symbol: str, side: str) -> str:
    return f"iq-{session_date:%Y%m%d}-{symbol}-{side}"


def plan_orders(
    targets: dict[str, float],
    account: AccountSnapshot,
    prices: dict[str, float],
    session_date: date,
    min_trade_notional: float = 1.0,
) -> list[OrderIntent]:
    """One intent per symbol whose target value differs from its current value by at least `min_trade_notional`.

    Symbols without a positive price are skipped. Sells come first (they free cash for the buys), each group sorted
    by symbol so the output is deterministic.
    """
    sells: list[OrderIntent] = []
    buys: list[OrderIntent] = []
    for symbol in sorted(targets):
        price = prices.get(symbol)
        if price is None or not price > 0:
            continue
        position = account.positions.get(symbol)
        held = position.qty if position is not None else 0.0
        current = held * price  # priced with `prices`, the same source as the order size
        delta = targets[symbol] * account.equity - current
        if abs(delta) < min_trade_notional:
            continue
        if delta > 0:
            buys.append(OrderIntent(symbol, "buy", client_order_id(session_date, symbol, "buy"), notional=delta))
            continue
        if held <= _EPS:
            continue  # nothing to sell; a short is never opened by the planner
        qty = held if targets[symbol] <= 0 else min(-delta / price, held)
        if qty * price < min_trade_notional:
            continue
        sells.append(OrderIntent(symbol, "sell", client_order_id(session_date, symbol, "sell"), qty=qty))
    return sells + buys
