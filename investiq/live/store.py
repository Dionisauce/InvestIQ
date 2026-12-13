"""Durable state of the live engine in a local SQLite file (stdlib `sqlite3`).

The engine writes an order as `intent` BEFORE it calls the broker (write-ahead). After a crash, `reconcile` resolves
every `intent` against the broker by client order id, so an order is never lost and never submitted twice.

Order states: `intent` (written, broker not confirmed), `submitted` (broker knows it, still open), `terminal`
(filled / canceled / rejected / expired) and `never_submitted` (the broker never saw the intent).

Every write is its own transaction. Timestamps are ISO 8601 UTC with fixed microsecond width, so string comparison
in SQL matches time order.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from investiq.live.types import AccountSnapshot, OrderIntent, SubmittedOrder

SCHEMA_VERSION = 1
NEW_YORK = ZoneInfo("America/New_York")
TERMINAL_STATUSES = frozenset({"filled", "canceled", "rejected", "expired"})

_SCHEMA_V1 = """
CREATE TABLE decisions (
    id INTEGER PRIMARY KEY,
    bar_time TEXT NOT NULL,
    created_at TEXT NOT NULL,
    strategy TEXT NOT NULL,
    target_weights TEXT NOT NULL,
    prices TEXT NOT NULL
);
CREATE TABLE orders (
    client_order_id TEXT PRIMARY KEY,
    decision_id INTEGER REFERENCES decisions(id),
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    notional REAL,
    qty REAL,
    state TEXT NOT NULL CHECK (state IN ('intent', 'submitted', 'terminal', 'never_submitted')),
    broker_order_id TEXT,
    status TEXT,
    filled_qty REAL NOT NULL DEFAULT 0,
    filled_avg_price REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX orders_created_at ON orders(created_at);
CREATE TABLE equity (
    timestamp TEXT PRIMARY KEY,
    equity REAL NOT NULL,
    cash REAL NOT NULL,
    last_equity REAL NOT NULL
);
CREATE TABLE events (
    id INTEGER PRIMARY KEY,
    timestamp TEXT NOT NULL,
    level TEXT NOT NULL,
    kind TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE TABLE state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def default_store_path(data_dir: Path) -> Path:
    return Path(data_dir) / "live" / "investiq.sqlite"


def _iso(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class StoredOrder:
    client_order_id: str
    decision_id: int | None
    symbol: str
    side: str
    notional: float | None
    qty: float | None
    state: str
    broker_order_id: str | None
    status: str | None
    filled_qty: float
    filled_avg_price: float | None
    created_at: str
    updated_at: str


class LiveStore:
    def __init__(self, path: Path, clock: Callable[[], datetime] | None = None) -> None:
        """`clock` returns the current tz-aware time; tests inject it, production uses the system clock."""
        self._clock = clock or (lambda: datetime.now(UTC))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: autocommit, so each statement is its own transaction and `_tx` opens explicit ones.
        self._conn = sqlite3.connect(path, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        _migrate(self._conn)

    def close(self) -> None:
        self._conn.close()

    # --- decisions -----------------------------------------------------------------------------------------------

    def record_decision(
        self, bar_time: datetime, strategy: str, target_weights: dict[str, float], prices: dict[str, float]
    ) -> int:
        cursor = self._conn.execute(
            "INSERT INTO decisions (bar_time, created_at, strategy, target_weights, prices) VALUES (?, ?, ?, ?, ?)",
            (_iso(bar_time), _iso(self._clock()), strategy, json.dumps(target_weights), json.dumps(prices)),
        )
        return int(cursor.lastrowid)

    # --- orders --------------------------------------------------------------------------------------------------

    def record_intent(self, intent: OrderIntent, decision_id: int | None = None) -> None:
        """Write-ahead record: call BEFORE submitting to the broker. A repeated client id raises IntegrityError."""
        now = _iso(self._clock())
        self._conn.execute(
            "INSERT INTO orders (client_order_id, decision_id, symbol, side, notional, qty, state, created_at, "
            "updated_at) VALUES (?, ?, ?, ?, ?, ?, 'intent', ?, ?)",
            (intent.client_order_id, decision_id, intent.symbol, intent.side, intent.notional, intent.qty, now, now),
        )

    def mark_submitted(self, order: SubmittedOrder) -> None:
        self._update_from_broker(order, only_from=("intent",))

    def update_order(self, order: SubmittedOrder) -> None:
        """Refresh from the broker's view. A terminal status moves the order to `terminal`."""
        self._update_from_broker(order, only_from=("intent", "submitted", "terminal"))

    def mark_never_submitted(self, client_order_id: str) -> None:
        cursor = self._conn.execute(
            "UPDATE orders SET state = 'never_submitted', updated_at = ? "
            "WHERE client_order_id = ? AND state = 'intent'",
            (_iso(self._clock()), client_order_id),
        )
        if cursor.rowcount != 1:
            raise KeyError(f"no intent order {client_order_id!r}")

    def get_order(self, client_order_id: str) -> StoredOrder | None:
        row = self._conn.execute("SELECT * FROM orders WHERE client_order_id = ?", (client_order_id,)).fetchone()
        return StoredOrder(**dict(row)) if row else None

    def known_client_ids(self) -> set[str]:
        return {r[0] for r in self._conn.execute("SELECT client_order_id FROM orders")}

    def pending_orders(self) -> list[StoredOrder]:
        rows = self._conn.execute(
            "SELECT * FROM orders WHERE state IN ('intent', 'submitted') ORDER BY created_at, client_order_id"
        )
        return [StoredOrder(**dict(r)) for r in rows]

    def orders_submitted_on(self, session_date: date) -> int:
        """Orders created on this America/New_York calendar date, for `max_orders_per_day`.

        Orders the broker never saw (`never_submitted`) are not counted. Orders still at `intent` are, because they
        may have reached the broker.
        """
        start = datetime.combine(session_date, time.min, tzinfo=NEW_YORK)
        end = datetime.combine(session_date + timedelta(days=1), time.min, tzinfo=NEW_YORK)
        row = self._conn.execute(
            "SELECT COUNT(*) FROM orders WHERE state != 'never_submitted' AND created_at >= ? AND created_at < ?",
            (_iso(start), _iso(end)),
        ).fetchone()
        return int(row[0])

    def _update_from_broker(self, order: SubmittedOrder, only_from: tuple[str, ...]) -> None:
        state = "terminal" if order.status in TERMINAL_STATUSES else "submitted"
        marks = ", ".join("?" * len(only_from))
        cursor = self._conn.execute(
            "UPDATE orders SET state = ?, broker_order_id = ?, status = ?, filled_qty = ?, filled_avg_price = ?, "
            f"updated_at = ? WHERE client_order_id = ? AND state IN ({marks})",
            (
                state,
                order.broker_order_id,
                order.status,
                order.filled_qty,
                order.filled_avg_price,
                _iso(self._clock()),
                order.client_order_id,
                *only_from,
            ),
        )
        if cursor.rowcount != 1:
            raise KeyError(f"no order {order.client_order_id!r} in state {only_from}")

    # --- equity, events, halt flag -------------------------------------------------------------------------------

    def record_equity(self, snapshot: AccountSnapshot) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO equity (timestamp, equity, cash, last_equity) VALUES (?, ?, ?, ?)",
            (_iso(snapshot.timestamp), snapshot.equity, snapshot.cash, snapshot.last_equity),
        )

    def record_event(self, level: str, kind: str, message: str) -> None:
        self._conn.execute(
            "INSERT INTO events (timestamp, level, kind, message) VALUES (?, ?, ?, ?)",
            (_iso(self._clock()), level, kind, message),
        )

    def events(self, kind: str | None = None) -> list[sqlite3.Row]:
        if kind is None:
            return self._conn.execute("SELECT * FROM events ORDER BY id").fetchall()
        return self._conn.execute("SELECT * FROM events WHERE kind = ? ORDER BY id", (kind,)).fetchall()

    def set_halted(self, reason: str) -> None:
        with self._tx():
            self._set_state("halted", "1")
            self._set_state("halt_reason", reason)
            self.record_event("error", "halt", reason)

    def clear_halted(self) -> None:
        with self._tx():
            self._conn.execute("DELETE FROM state WHERE key IN ('halted', 'halt_reason')")
            self.record_event("info", "halt_cleared", "halt flag cleared")

    def halted(self) -> str | None:
        """The halt reason when halted, else None."""
        if self._get_state("halted") != "1":
            return None
        return self._get_state("halt_reason") or "halted"

    def _set_state(self, key: str, value: str) -> None:
        self._conn.execute("INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)", (key, value))

    def _get_state(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    @contextmanager
    def _tx(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")


def _migrate(conn: sqlite3.Connection) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        raise RuntimeError(f"database schema v{version} is newer than this code (v{SCHEMA_VERSION})")
    if version < 1:
        # DDL is transactional in SQLite: a crash mid-migration leaves the file at version 0, ready to retry.
        conn.execute("BEGIN IMMEDIATE")
        try:
            for statement in _SCHEMA_V1.split(";"):
                if statement.strip():
                    conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
