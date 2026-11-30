"""Startup reconciliation: make the local store agree with what the broker actually holds.

Run before trading starts and after any crash. The caller (the trading loop) halts when `ok` is False.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from investiq.live.store import TERMINAL_STATUSES, LiveStore
from investiq.live.types import Broker


@dataclass(frozen=True)
class ReconcileResult:
    ok: bool
    resolved: list[str] = field(default_factory=list)
    mismatches: list[str] = field(default_factory=list)


def reconcile(store: LiveStore, broker: Broker) -> ReconcileResult:
    resolved: list[str] = []
    mismatches: list[str] = []

    for local in store.pending_orders():
        cid = local.client_order_id
        remote = broker.get_order(cid)
        if local.state == "intent":
            # Crash between write-ahead and submit, or a submit that timed out: the broker is the source of truth.
            if remote is None:
                store.mark_never_submitted(cid)
            else:
                store.mark_submitted(remote)
            resolved.append(cid)
        elif remote is None:
            mismatches.append(f"order {cid} is submitted locally but unknown at the broker")
        else:
            store.update_order(remote)
            if remote.status in TERMINAL_STATUSES:
                resolved.append(cid)

    known = store.known_client_ids()
    for order in broker.list_open_orders():
        if order.client_order_id not in known:
            what = f"{order.side} {order.symbol}"
            mismatches.append(f"broker has open order {order.client_order_id} ({what}) unknown locally")

    result = ReconcileResult(ok=not mismatches, resolved=resolved, mismatches=mismatches)
    message = f"resolved={resolved} mismatches={mismatches}"
    store.record_event("info" if result.ok else "error", "reconcile", message)
    return result
