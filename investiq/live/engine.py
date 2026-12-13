"""Trading engine and kill switch (tasks 3.2, 3.4).

One decision per trading session. Session N is decided once, a few minutes after the open, on the daily closes of
sessions up to N-1 (the backtest's "weights at bar t's close fill at bar t+1's open"). The market clock always comes
from the broker. Every order is written to the store BEFORE it is submitted, so a crash at any point is resolved by
`reconcile` at the next start and an order is never lost and never sent twice.

A session's decision is marked done only after its orders were all handled. If `decide_and_trade` fails half way,
the next tick plans again: ids already in the store are skipped, so nothing is sent twice. An intent that
reconcile found the broker never saw (`never_submitted`) is NOT sent again in that session, because its client id
is used up; the engine reports it instead.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from investiq.live.errors import BrokerError, BrokerUnavailable, OrderRejected, RateLimited
from investiq.live.notify import Notifier, daily_summary, error_message, fills_message, halt_message
from investiq.live.planner import plan_orders
from investiq.live.reconcile import reconcile
from investiq.live.store import NEW_YORK, TERMINAL_STATUSES, LiveStore
from investiq.live.types import Broker, DataSource, MarketClock, OrderIntent, SubmittedOrder

if TYPE_CHECKING:
    from investiq.live.heartbeat import Heartbeat
    from investiq.risk.manager import RiskManager
    from investiq.strategies.base import Strategy

log = logging.getLogger(__name__)

DECIDED = "session_decided"
SUMMARISED = "session_summary"


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Engine:
    def __init__(
        self,
        broker: Broker,
        data: DataSource,
        strategy: Strategy,
        risk: RiskManager,
        store: LiveStore,
        notifier: Notifier,
        heartbeat: Heartbeat,
        *,
        symbols: list[str],
        stop_file: Path,
        lookback_sessions: int = 260,
        decision_delay: timedelta = timedelta(minutes=5),
        poll_interval: float = 60,
        fill_timeout: timedelta = timedelta(minutes=15),
        dry_run: bool = False,
        max_consecutive_errors: int = 5,
        clock: Callable[[], datetime] = _utcnow,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._broker = broker
        self._data = data
        self._strategy = strategy
        self._risk = risk
        self._store = store
        self._notifier = notifier
        self._heartbeat = heartbeat
        self._symbols = list(symbols)
        self._stop_file = Path(stop_file)
        self._lookback = lookback_sessions
        self._delay = decision_delay
        self._poll_interval = poll_interval
        self._fill_timeout = fill_timeout
        self._dry_run = dry_run
        self._max_errors = max_consecutive_errors
        self._clock = clock
        self._sleep = sleep

        self._reconciled = False
        self._errors = 0
        self._halt_notified: str | None = None
        self._next_open: datetime | None = None  # the open of the next session, seen while the market was closed
        self._open_seen: dict[date, datetime] = {}  # session date -> open time (or first time seen open)
        self._last_open_session: date | None = None
        self._watch: dict[str, SubmittedOrder] = {}  # orders whose fills still have to be reported
        self._watch_since: datetime | None = None

    # --- lifecycle -----------------------------------------------------------------------------------------------

    def startup(self) -> bool:
        """True when trading may start: the store is not halted and reconcile found no mismatch."""
        self._reconciled = False
        reason = self._store.halted()
        if reason is not None:
            self._notify_halt_once(reason)
            return False
        result = reconcile(self._store, self._broker)
        if not result.ok:
            reason = "reconcile mismatch: " + "; ".join(result.mismatches)
            self._store.set_halted(reason)
            self._notify_halt_once(reason)
            return False
        self._reconciled = True
        self._halt_notified = None
        return True

    def run(self) -> None:
        """Loop `tick` until it says stop (kill switch or too many consecutive errors)."""
        self.startup()
        while self.tick():
            self._sleep(self._poll_interval)

    def kill(self, flatten: bool) -> None:
        """Kill switch: halt, cancel every open order and, with `flatten`, close every position."""
        reason = "kill switch: " + ("flatten" if flatten else "stop")
        self._store.set_halted(reason)  # first, so nothing trades again even if a broker call below fails
        self._broker.cancel_all_orders()
        if flatten:
            self._broker.close_all_positions()
        self._notifier.send("critical", *halt_message(reason))

    # --- one iteration -------------------------------------------------------------------------------------------

    def tick(self) -> bool:
        """One loop iteration. False means the loop must stop. Errors are recorded and counted, never raised."""
        try:
            keep_running = self._tick()
        except Exception as exc:
            self._errors += 1
            log.exception("tick failed (%d in a row)", self._errors)
            self._store.record_event("error", "tick_error", f"{type(exc).__name__}: {exc}")
            self._notifier.send("warning", *error_message(exc, "trading loop tick"))
            if self._errors >= self._max_errors:
                reason = f"{self._errors} consecutive errors, last: {type(exc).__name__}: {exc}"
                self._store.set_halted(reason)
                self._notifier.send("critical", *halt_message(reason))
                return False
            return True
        self._errors = 0
        return keep_running

    def _tick(self) -> bool:
        self._heartbeat.beat(self._clock())

        if self._stop_file.exists():
            flatten = self._stop_file.read_text().strip().lower() == "flatten"
            self.kill(flatten)
            return False

        if not self._reconciled and self._store.halted() is None:
            self.startup()  # first tick, or a human cleared the halt flag
        halted = self._store.halted()
        if halted is not None:
            self._notify_halt_once(halted)

        market = self._broker.get_clock()
        now = market.timestamp
        if market.is_open:
            session = self._track_session(market)
            if (
                not halted
                and self._reconciled
                and self._decision_due(session, now)
                and not self._is_marked(DECIDED, session)
            ):
                self.decide_and_trade(session, now)
        else:
            self._next_open = market.next_open
            self._close_of_day(now)

        self._track_fills(now)
        return True

    # --- decision ------------------------------------------------------------------------------------------------

    def decide_and_trade(self, session: date, now: datetime) -> None:
        closes = self._data.daily_closes(self._symbols, now, self._lookback)
        if closes.empty:
            raise RuntimeError("no daily closes for the decision")
        last_bar = closes.index[-1]
        if last_bar.tz_convert(NEW_YORK).date() >= session:
            raise RuntimeError(f"closes include session {last_bar:%Y-%m-%d}, which is not completed before {session}")

        weights = self._strategy.target_weights(closes).iloc[-1]
        targets = {s: float(w) for s, w in weights.items() if s in self._symbols and not pd.isna(w)}
        account = self._broker.get_account()
        prices = self._data.latest_prices(self._symbols)

        decision_id = self._store.record_decision(last_bar.to_pydatetime(), self._strategy.name, targets, prices)
        intents = plan_orders(targets, account, prices, session)
        decision = self._risk.check(intents, account, prices, self._store.orders_submitted_on(session))

        for intent, reason in decision.blocked:
            self._store.record_event("warning", "risk_block", f"{intent.client_order_id}: {reason}")
        if decision.halt:
            reason = decision.halt_reason or "risk halt"
            self._store.set_halted(reason)
            self._notify_halt_once(reason)
            self._mark(DECIDED, session)
            return

        if self._dry_run:
            lines = [_describe(i) for i in decision.approved] or ["no orders"]
            self._notifier.send(
                "info", f"Dry run {session}: {len(decision.approved)} planned order(s)", "\n".join(lines)
            )
        else:
            self._submit_all(decision.approved, decision_id, now)
        self._mark(DECIDED, session)

    def _submit_all(self, intents: list[OrderIntent], decision_id: int, now: datetime) -> None:
        known = self._store.known_client_ids()
        for intent in intents:
            cid = intent.client_order_id
            if cid in known:
                stored = self._store.get_order(cid)
                if stored is not None and stored.state == "never_submitted":
                    self._notifier.send(
                        "warning", f"Order {cid} not sent", "The broker never saw it; not retried today."
                    )
                continue
            self._store.record_intent(intent, decision_id)  # write-ahead: BEFORE the broker call
            try:
                order = self._broker.submit(intent)
            except OrderRejected as exc:
                self._store.mark_never_submitted(cid)
                self._store.record_event("error", "order_rejected", f"{cid}: {exc}")
                self._notifier.send("warning", f"Order {cid} rejected", str(exc))
                continue
            except (BrokerUnavailable, RateLimited) as exc:
                order = self._lookup(cid, exc)
                if order is None:
                    continue
            self._store.mark_submitted(order)
            self._watch_order(order, now)

    def _lookup(self, cid: str, cause: BrokerError) -> SubmittedOrder | None:
        """The submit failed in a way that may still have created the order: ask the broker by client id."""
        try:
            order = self._broker.get_order(cid)
        except BrokerError:
            order = None
        if order is None:
            self._store.record_event("error", "submit_unknown", f"{cid}: {cause}")
            self._notifier.send("warning", f"Order {cid} unconfirmed", f"{cause}; the next reconcile resolves it.")
        return order

    def _decision_due(self, session: date, now: datetime) -> bool:
        return now >= self._open_seen[session] + self._delay

    def _track_session(self, market: MarketClock) -> date:
        session = market.next_close.astimezone(NEW_YORK).date()
        if session not in self._open_seen:
            # While closed we saw the exact open; after a restart mid-session the first open tick is the best we have.
            seen = self._next_open
            same_day = seen is not None and seen.astimezone(NEW_YORK).date() == session
            self._open_seen[session] = seen if same_day else market.timestamp
        self._last_open_session = session
        return session

    # --- fills, end of day ---------------------------------------------------------------------------------------

    def _watch_order(self, order: SubmittedOrder, now: datetime) -> None:
        if not self._watch:
            self._watch_since = now
        self._watch[order.client_order_id] = order

    def _track_fills(self, now: datetime) -> None:
        for stored in self._store.pending_orders():
            remote = self._broker.get_order(stored.client_order_id)
            if remote is None:
                continue
            self._store.update_order(remote)
            self._watch_order(remote, now)
        if not self._watch:
            return
        orders = list(self._watch.values())
        if all(o.status in TERMINAL_STATUSES for o in orders):
            self._notifier.send("info", *fills_message(orders))
        elif self._watch_since is not None and now - self._watch_since >= self._fill_timeout:
            title, body = fills_message(orders)
            still_open = [o.client_order_id for o in orders if o.status not in TERMINAL_STATUSES]
            self._notifier.send(
                "warning", f"{title}, {len(still_open)} still open", f"{body}\nOpen: {', '.join(still_open)}"
            )
        else:
            return
        self._watch.clear()
        self._watch_since = None

    def _close_of_day(self, now: datetime) -> None:
        session = self._last_open_session or now.astimezone(NEW_YORK).date()
        if self._last_open_session is None and not self._is_marked(DECIDED, session):
            return  # restarted after the close, in a session this process never saw and that never decided
        if self._is_marked(SUMMARISED, session):
            return
        account = self._broker.get_account()
        self._store.record_equity(account)
        count = self._store.orders_submitted_on(session)
        self._notifier.send("info", *daily_summary(account, account.last_equity, count))
        self._mark(SUMMARISED, session)

    # --- small helpers -------------------------------------------------------------------------------------------

    def _is_marked(self, kind: str, session: date) -> bool:
        return any(e["message"] == session.isoformat() for e in self._store.events(kind))

    def _mark(self, kind: str, session: date) -> None:
        self._store.record_event("info", kind, session.isoformat())

    def _notify_halt_once(self, reason: str) -> None:
        if self._halt_notified != reason:
            self._halt_notified = reason
            self._notifier.send("critical", *halt_message(reason))


def _describe(intent: OrderIntent) -> str:
    size = f"${intent.notional:,.2f}" if intent.notional is not None else f"{intent.qty:g} sh"
    return f"{intent.side.upper()} {intent.symbol} {size} [{intent.client_order_id}]"
