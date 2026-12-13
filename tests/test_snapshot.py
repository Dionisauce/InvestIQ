import json

import pytest

from investiq.data import download, snapshot
from investiq.data.dataset import build_panel
from investiq.data.snapshot import build_snapshot, load_snapshot, new_session_available
from investiq.data.store_backend import LocalStore
from tests.test_data_dataset import JULY, assert_panels_equal, bars, write

SYMBOLS = ["AAPL", "MSFT", "DIA"]


def make_data(tmp_path, days=JULY[:10]):
    data_dir = tmp_path / "data"
    for i, symbol in enumerate(SYMBOLS):
        write(data_dir, symbol, bars(days, seed=i + 1))
    return data_dir


def build(data_dir, store, snapshot_id=None):
    return build_snapshot(data_dir, store, snapshot_id, symbols=SYMBOLS)


def test_dia_is_refreshed_but_not_a_member():
    assert "DIA" in download.refresh_symbols()
    # Survivorship: every member on any date since 2017 is downloaded, removed (GE, XOM) and recent (NVDA) alike.
    from investiq.data.universe import members_on

    refreshed = set(download.refresh_symbols())
    for day in ("2017-01-03", "2018-06-25", "2020-08-28", "2024-11-08", "2026-06-29"):
        assert set(members_on(day)) <= refreshed, day
    assert {"GE", "XOM", "NVDA", "GOOGL"} <= refreshed
    assert "DIA" not in download.DJIA_SYMBOLS
    assert len(download.DJIA_SYMBOLS) == 30


def test_round_trip_includes_dia(tmp_path):
    data_dir, store = make_data(tmp_path), LocalStore(tmp_path / "store")
    manifest = build(data_dir, store)
    panel, loaded = load_snapshot(store, "latest")
    assert_panels_equal(panel, build_panel(SYMBOLS, data_dir, "1D", with_indicators=False))
    assert "DIA" in panel.symbols
    assert loaded == manifest
    assert (manifest.snapshot_id, manifest.first_session, manifest.last_session) == (
        "2024-07-19",
        "2024-07-08",
        "2024-07-19",
    )
    assert (manifest.source, manifest.adjustment) == ("alpaca", "all")
    assert json.loads(store.read_bytes("latest.json")) == {"snapshot_id": "2024-07-19"}


def test_flipped_byte_fails_integrity(tmp_path):
    data_dir, store = make_data(tmp_path), LocalStore(tmp_path / "store")
    build(data_dir, store)
    key = "snapshots/2024-07-19/close.parquet"
    data = bytearray(store.read_bytes(key))
    data[len(data) // 2] ^= 0x01
    (store.root / key).write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_snapshot(store)


def test_snapshots_are_immutable(tmp_path):
    data_dir, store = make_data(tmp_path), LocalStore(tmp_path / "store")
    build(data_dir, store, "2024-07-19")
    with pytest.raises(FileExistsError):
        build(data_dir, store, "2024-07-19")
    assert build(data_dir, store).snapshot_id == "2024-07-19.2"
    assert build(data_dir, store).snapshot_id == "2024-07-19.3"
    assert load_snapshot(store)[1].snapshot_id == "2024-07-19.3"
    with pytest.raises(ValueError):
        build(data_dir, store, "../x")


def test_latest_only_moves_after_the_manifest(tmp_path, monkeypatch):
    data_dir, store = make_data(tmp_path), LocalStore(tmp_path / "store")
    build(data_dir, store, "2024-07-18")
    real = LocalStore.write_bytes

    def fail_on_manifest(self, key, data):
        if key.endswith("manifest.json"):
            raise OSError("disk full")
        real(self, key, data)

    monkeypatch.setattr(LocalStore, "write_bytes", fail_on_manifest)
    with pytest.raises(OSError):
        build(data_dir, store, "2024-07-19")
    assert json.loads(store.read_bytes("latest.json")) == {"snapshot_id": "2024-07-18"}
    assert load_snapshot(store)[1].snapshot_id == "2024-07-18"


def test_new_session_available(tmp_path):
    data_dir, store = make_data(tmp_path), LocalStore(tmp_path / "store")
    assert new_session_available(store, data_dir, SYMBOLS)  # no snapshot yet
    build(data_dir, store)
    assert not new_session_available(store, data_dir, SYMBOLS)
    write(data_dir, "DIA", bars(JULY[:11], seed=3))  # one more session on one symbol
    assert new_session_available(store, data_dir, SYMBOLS)
    build(data_dir, store)
    assert not new_session_available(store, data_dir, SYMBOLS)
    assert not new_session_available(LocalStore(tmp_path / "empty"), tmp_path / "nodata", SYMBOLS)


def test_local_store(tmp_path):
    store = LocalStore(tmp_path / "s")
    store.write_bytes("a/b.bin", b"1")
    store.write_bytes("a/b.bin", b"2")
    store.write_bytes("a/c.bin", b"3")
    assert store.read_bytes("a/b.bin") == b"2"
    assert store.exists("a/c.bin") and not store.exists("a/d.bin")
    assert store.list("a/") == ["a/b.bin", "a/c.bin"]
    assert store.list("zz/") == []
    for bad in ("../x", "/abs", "a//b", ""):
        with pytest.raises(ValueError):
            store.write_bytes(bad, b"")
    assert snapshot.Manifest.model_config["frozen"]
