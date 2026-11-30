"""Risk manager (task 3.3): the last check between the strategy and the broker.

Pure and deterministic: no I/O, no clock, no broker calls. Blocked intents are never resized.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from investiq.live.types import AccountSnapshot, OrderIntent
from investiq.settings import _RISK_FIELDS, Settings

logger = logging.getLogger(__name__)

# Float slack for boundary comparisons: exactly at a limit is allowed, one cent over is blocked.
_EPS = 1e-9


@dataclass(frozen=True)
class RiskLimits:
    max_position_pct: float  # percent of equity, 0-100
    max_gross_exposure_pct: float  # percent of equity, 0-100
    max_order_notional: float  # account currency
    max_orders_per_day: int
    max_daily_loss_pct: float  # percent of last_equity, 0-100
    allowed_symbols: tuple[str, ...]
    allow_short: bool = False

    @classmethod
    def from_settings(cls, settings: Settings) -> RiskLimits:
        """Build limits from settings; raise ValueError naming every unset limit."""
        missing = [env for name, env in _RISK_FIELDS.items() if getattr(settings, name) is None]
        if not settings.allowed_symbols:
            missing.append("RISK_ALLOWED_SYMBOLS")
        if missing:
            raise ValueError("unset risk limits: " + ", ".join(missing))
        return cls(
            max_position_pct=settings.max_position_pct,
            max_gross_exposure_pct=settings.max_gross_exposure_pct,
            max_order_notional=settings.max_order_notional,
            max_orders_per_day=settings.max_orders_per_day,
            max_daily_loss_pct=settings.max_daily_loss_pct,
            allowed_symbols=tuple(s.upper() for s in settings.allowed_symbols),
        )


@dataclass(frozen=True)
class RiskDecision:
    approved: list[OrderIntent] = field(default_factory=list)
    blocked: list[tuple[OrderIntent, str]] = field(default_factory=list)
    halt: bool = False
    halt_reason: str | None = None


class RiskManager:
    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits

    def check(
        self,
        intents: list[OrderIntent],
        account: AccountSnapshot,
        prices: dict[str, float],
        orders_today: int,
    ) -> RiskDecision:
        limits = self.limits

        if account.last_equity > 0:
            change = (account.equity - account.last_equity) / account.last_equity
            if change <= -limits.max_daily_loss_pct / 100:
                reason = (
                    f"daily loss halt: equity change {change:.2%} is at or below "
                    f"-{limits.max_daily_loss_pct:g}% "
                    f"(equity {account.equity:.2f}, last_equity {account.last_equity:.2f})"
                )
                logger.warning("risk halt: %s", reason)
                blocked = [(i, reason) for i in intents]
                return RiskDecision(blocked=blocked, halt=True, halt_reason=reason)

        # Projected state, updated by every approval so earlier intents count against later ones.
        cash = account.cash
        qty = {s: p.qty for s, p in account.positions.items()}
        value = {s: p.market_value for s, p in account.positions.items()}
        allowed = {s.upper() for s in limits.allowed_symbols}

        approved: list[OrderIntent] = []
        blocked: list[tuple[OrderIntent, str]] = []

        # Sells first (frees cash and exposure), each group in input order.
        ordered = [i for i in intents if i.side == "sell"] + [i for i in intents if i.side == "buy"]
        for intent in ordered:
            reason = None
            price = prices.get(intent.symbol)
            has_price = price is not None and price > 0
            amount = 0.0  # order value in account currency
            order_qty = 0.0
            if has_price:
                amount = intent.notional if intent.notional is not None else intent.qty * price
                order_qty = intent.qty if intent.qty is not None else intent.notional / price

            if intent.symbol.upper() not in allowed:
                reason = f"symbol {intent.symbol} is not in the allowed symbols ({', '.join(sorted(allowed))})"
            elif not has_price:
                reason = f"no positive price for {intent.symbol} (got {price}); cannot value the order"
            elif amount > limits.max_order_notional + _EPS:
                reason = f"order value {amount:.2f} exceeds max order notional {limits.max_order_notional:.2f}"
            elif intent.side == "sell":
                held = qty.get(intent.symbol, 0.0)
                if not limits.allow_short and order_qty > held + _EPS:
                    reason = (
                        f"sell of {order_qty:.6f} {intent.symbol} exceeds held position {max(held, 0.0):.6f} "
                        "and shorting is not allowed"
                    )
            else:
                new_value = value.get(intent.symbol, 0.0) + amount
                gross = sum(abs(v) for v in value.values()) + amount
                if account.equity <= 0:
                    reason = f"equity {account.equity:.2f} is not positive; buys are blocked"
                elif abs(new_value) / account.equity > limits.max_position_pct / 100 + _EPS:
                    reason = (
                        f"projected {intent.symbol} position {new_value:.2f} is "
                        f"{abs(new_value) / account.equity:.2%} of equity {account.equity:.2f}, "
                        f"above max position {limits.max_position_pct:g}%"
                    )
                elif gross / account.equity > limits.max_gross_exposure_pct / 100 + _EPS:
                    reason = (
                        f"projected gross exposure {gross:.2f} is {gross / account.equity:.2%} of equity "
                        f"{account.equity:.2f}, above max gross exposure {limits.max_gross_exposure_pct:g}%"
                    )
                elif amount > cash + _EPS:
                    reason = f"buy of {amount:.2f} exceeds projected cash {cash:.2f} (no margin)"

            if reason is None and orders_today + len(approved) >= limits.max_orders_per_day:
                reason = (
                    f"order count {orders_today + len(approved)} has reached max orders per day "
                    f"{limits.max_orders_per_day}"
                )

            if reason is not None:
                logger.warning("risk block %s %s %s: %s", intent.side, intent.symbol, intent.client_order_id, reason)
                blocked.append((intent, reason))
                continue

            approved.append(intent)
            sign = 1.0 if intent.side == "buy" else -1.0
            cash -= sign * amount
            qty[intent.symbol] = qty.get(intent.symbol, 0.0) + sign * order_qty
            value[intent.symbol] = value.get(intent.symbol, 0.0) + sign * amount

        return RiskDecision(approved=approved, blocked=blocked)
