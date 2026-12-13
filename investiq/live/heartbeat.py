"""Heartbeat file written by the trading loop and read by the independent cron check (task 3.6)."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path


def utcnow() -> datetime:
    return datetime.now(UTC)


class Heartbeat:
    def __init__(self, path: Path):
        self.path = Path(path)

    def beat(self, now: datetime) -> None:
        """Write `now` (tz-aware) as a UTC ISO timestamp. Atomic: readers see the old or the new value, never a mix."""
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(now.astimezone(UTC).isoformat())
        os.replace(tmp, self.path)

    def last(self) -> datetime | None:
        """The last beat, or None when the file is missing or unreadable (an unreadable file counts as no beat)."""
        try:
            value = datetime.fromisoformat(self.path.read_text().strip())
        except (FileNotFoundError, ValueError):
            return None
        return value if value.tzinfo is not None else None

    def age(self, now: datetime) -> timedelta | None:
        last = self.last()
        return None if last is None else now - last


def market_is_open(now: datetime) -> bool:
    """True inside a regular NYSE session (XNYS calendar: holidays and early closes included).

    shortcut: the calendar ends about a year after it is built, later times read as closed; fine for a cron
    process that starts fresh each run.
    """
    import pandas as pd

    from investiq.data.sessions import _sessions

    opens, closes = _sessions()
    ts = pd.Timestamp(now)
    i = opens.searchsorted(ts, side="right") - 1
    return bool(i >= 0 and ts < closes[i])
