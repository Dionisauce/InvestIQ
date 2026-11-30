import re

import pytest
from typer.testing import CliRunner

from investiq.cli import app
from investiq.data import download, store
from investiq.settings import Settings

runner = CliRunner()


def raw_bar(t, c=10.5):
    return {"t": t, "o": 10.0, "h": 11.0, "l": 9.0, "c": c, "v": 100, "n": 7, "vw": 10.2}


class FakeClient:
    def __init__(self, raw):
        self.raw = raw

    def get_stock_bars(self, request):
        from alpaca.data.models import BarSet

        return BarSet({k: v for k, v in self.raw.items() if k == request.symbol_or_symbols})


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    for name in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "API_KEY", "SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("INVESTIQ_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake_refresh_all(symbols, settings, start):
        seen.append((symbols, start))
        return [], []

    monkeypatch.setattr(download, "refresh_all", fake_refresh_all)
    return seen


def test_download_help_shows_symbols_and_start():
    result = runner.invoke(app, ["data", "download", "--help"])
    assert result.exit_code == 0
    # Rich styles help output on GitHub Actions; the escape codes split "--symbols" in the raw text.
    text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--symbols" in text and "--start" in text


def test_legacy_command_is_registered():
    result = runner.invoke(app, ["data", "download-legacy", "--help"])
    assert result.exit_code == 0


def test_cli_passes_symbols_and_start(clean_env, calls):
    result = runner.invoke(app, ["data", "download", "--symbols", "aapl, msft,", "--start", "2020-01-01"])
    assert result.exit_code == 0, result.output
    assert calls == [(["AAPL", "MSFT"], "2020-01-01")]


def test_cli_defaults_to_djia_and_2017(clean_env, calls):
    assert runner.invoke(app, ["data", "download"]).exit_code == 0
    assert calls == [(download.DJIA_SYMBOLS, "2017-01-01")]
    assert len(download.DJIA_SYMBOLS) == 30


def test_cli_rejects_bad_start(clean_env):
    result = runner.invoke(app, ["data", "download", "--start", "not-a-date"])
    assert result.exit_code == 2


def test_cli_without_keys_exits_1_with_message(clean_env):
    result = runner.invoke(app, ["data", "download", "--symbols", "AAPL"])
    assert result.exit_code == 1
    assert "APCA_API_KEY_ID" in result.output


def test_refresh_all_reports_per_symbol_and_continues_after_failure(tmp_path, capsys):
    client = FakeClient({"AAPL": [raw_bar("2024-01-02T14:30:00Z")]})
    settings = Settings(_env_file=None, INVESTIQ_DATA_DIR=str(tmp_path))
    results, failed = download.refresh_all(["MSFT", "AAPL"], settings, client=client)
    out = capsys.readouterr().out
    assert failed == ["MSFT"] and [r.symbol for r in results] == ["AAPL"]
    assert "MSFT: FAILED" in out
    assert "AAPL: rows=1" in out and "changed_past=False" in out
    assert len(store.load("AAPL", tmp_path)) == 1
