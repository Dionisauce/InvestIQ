"""Immutable daily data snapshots: the daily panel as one Parquet file per field plus a manifest with sha256s.

Layout in the store: `snapshots/<id>/<field>.parquet`, `snapshots/<id>/manifest.json`, and `latest.json`
(`{"snapshot_id": ...}`). A snapshot is never rewritten. `latest.json` is replaced last, after the manifest, so
a reader following `latest` never sees a snapshot that is still being written.
"""

import hashlib
import io
import json
import re
from datetime import UTC, datetime
from importlib.metadata import version

import pandas as pd
from pydantic import BaseModel, ConfigDict

from investiq.data import sessions, store
from investiq.data.dataset import Panel, build_panel
from investiq.data.download import refresh_symbols
from investiq.data.store_backend import Store
from investiq.data.universe import SESSION_TZ

TIMEFRAME = "1D"
LATEST_KEY = "latest.json"
_ID = re.compile(r"\d{4}-\d{2}-\d{2}(\.\d+)?")
_FIELD = re.compile(r"[A-Za-z0-9_]+")


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    snapshot_id: str
    created_at: datetime
    first_session: str  # New York dates, YYYY-MM-DD
    last_session: str
    symbols: list[str]
    fields: list[str]
    sha256: dict[str, str]  # file name (`<field>.parquet`) -> hex digest
    source: str = "alpaca"
    adjustment: str = "all"
    engine_version: str


def _prefix(snapshot_id: str) -> str:
    return f"snapshots/{snapshot_id}/"


def _session_date(t: pd.Timestamp) -> str:
    return t.tz_convert(SESSION_TZ).strftime("%Y-%m-%d")


def _check_id(snapshot_id: str) -> None:
    if not _ID.fullmatch(snapshot_id):
        raise ValueError(f"snapshot id must look like YYYY-MM-DD or YYYY-MM-DD.2, got {snapshot_id!r}")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _free_id(store_: Store, base: str) -> str:
    candidate, n = base, 1
    while store_.list(_prefix(candidate)):
        n += 1
        candidate = f"{base}.{n}"
    return candidate


def build_snapshot(data_dir, store_: Store, snapshot_id: str | None = None, symbols=None) -> Manifest:
    """Write the daily panel of `symbols` (default: DJIA members + DIA) as a new snapshot and make it `latest`.

    An explicit `snapshot_id` that already holds any object raises FileExistsError; the default id is the last
    session's New York date, with `.2`, `.3`, ... when taken. A snapshot that failed before its manifest was written
    leaves orphan files and keeps its id taken.
    """
    panel = build_panel(refresh_symbols() if symbols is None else symbols, data_dir, TIMEFRAME, with_indicators=False)
    first, last = _session_date(panel.index[0]), _session_date(panel.index[-1])
    if snapshot_id is None:
        snapshot_id = _free_id(store_, last)
    else:
        _check_id(snapshot_id)
        if store_.list(_prefix(snapshot_id)):
            raise FileExistsError(f"snapshot {snapshot_id} already exists; snapshots are immutable")

    sha256 = {}
    for name, frame in panel.fields.items():
        data = frame.to_parquet()
        store_.write_bytes(f"{_prefix(snapshot_id)}{name}.parquet", data)
        sha256[f"{name}.parquet"] = _sha(data)
    manifest = Manifest(
        snapshot_id=snapshot_id,
        created_at=datetime.now(UTC),
        first_session=first,
        last_session=last,
        symbols=panel.symbols,
        fields=list(panel.fields),
        sha256=sha256,
        engine_version=version("investiq"),
    )
    store_.write_bytes(f"{_prefix(snapshot_id)}manifest.json", manifest.model_dump_json(indent=2).encode())
    store_.write_bytes(LATEST_KEY, json.dumps({"snapshot_id": snapshot_id}).encode())
    return manifest


def _latest_id(store_: Store) -> str | None:
    if not store_.exists(LATEST_KEY):
        return None
    return json.loads(store_.read_bytes(LATEST_KEY))["snapshot_id"]


def _read_manifest(store_: Store, snapshot_id: str) -> Manifest:
    _check_id(snapshot_id)
    manifest = Manifest.model_validate_json(store_.read_bytes(f"{_prefix(snapshot_id)}manifest.json"))
    if manifest.snapshot_id != snapshot_id:
        raise ValueError(f"manifest of {snapshot_id} claims id {manifest.snapshot_id}")
    return manifest


def load_snapshot(store_: Store, snapshot_id: str = "latest") -> tuple[Panel, Manifest]:
    """Load a snapshot and verify every file's sha256 against the manifest; a mismatch raises ValueError."""
    if snapshot_id == "latest":
        snapshot_id = _latest_id(store_)
        if snapshot_id is None:
            raise FileNotFoundError("no snapshot yet (no latest.json); run the daily refresh first")
    manifest = _read_manifest(store_, snapshot_id)
    fields = {}
    for name in manifest.fields:
        if not _FIELD.fullmatch(name):
            raise ValueError(f"invalid field name {name!r} in manifest of {snapshot_id}")
        file = f"{name}.parquet"
        data = store_.read_bytes(f"{_prefix(snapshot_id)}{file}")
        if _sha(data) != manifest.sha256.get(file):
            raise ValueError(f"snapshot {snapshot_id}: sha256 mismatch for {file}; the stored file was altered")
        fields[name] = pd.read_parquet(io.BytesIO(data))
    return Panel(TIMEFRAME, fields), manifest


def _last_stored_session(data_dir, symbols) -> str | None:
    """Newest regular-session date (New York) across the per-stock files; missing files are skipped."""
    newest = None
    for symbol in symbols:
        path = store.bars_path(symbol, data_dir)
        if not path.exists():
            continue
        t = sessions.regular_session_only(pd.read_parquet(path, columns=["t"]))["t"]
        if t.empty:
            continue
        day = _session_date(t.max())
        newest = day if newest is None or day > newest else newest
    return newest


def new_session_available(store_: Store, data_dir, symbols=None) -> bool:
    """True when the per-stock files hold a session later than the latest snapshot's `last_session`.

    True too when there is no snapshot yet and some bars exist.
    """
    stored = _last_stored_session(data_dir, refresh_symbols() if symbols is None else symbols)
    if stored is None:
        return False
    latest = _latest_id(store_)
    if latest is None:
        return True
    return stored > _read_manifest(store_, latest).last_session
