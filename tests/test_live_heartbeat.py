import os
from datetime import UTC, datetime, timedelta

import pytest
from typer.testing import CliRunner

from investiq.cli import app
from investiq.live.heartbeat import Heartbeat, market_is_open

runner = CliRunner()

OPEN_NOW = datetime(2026, 3, 4, 15, 0, tzinfo=UTC)  # Wednesday 10:00 New York
CLOSED_NOW = datetime(2026, 3, 7, 15, 0, tzinfo=UTC)  # Saturday


def test_missing_file_has_no_beat_and_no_age(tmp_path):
    hb = Heartbeat(tmp_path / "live" / "heartbeat")
    assert hb.last() is None
    assert hb.age(OPEN_NOW) is None


def test_beat_roundtrip_age_and_no_temp_file_left(tmp_path):
    hb = Heartbeat(tmp_path / "live" / "heartbeat")
    hb.beat(OPEN_NOW)
    assert hb.last() == OPEN_NOW
    assert hb.age(OPEN_NOW + timedelta(minutes=5)) == timedelta(minutes=5)
    assert [p.name for p in hb.path.parent.iterdir()] == ["heartbeat"]


def test_beat_stores_utc_and_rejects_naive_time(tmp_path):
    hb = Heartbeat(tmp_path / "heartbeat")
    hb.beat(datetime.fromisoformat("2026-03-04T10:00:00-05:00"))
    assert hb.path.read_text() == "2026-03-04T15:00:00+00:00"
    with pytest.raises(ValueError):
        hb.beat(datetime(2026, 3, 4, 10, 0))


def test_beat_replaces_atomically(tmp_path, monkeypatch):
    hb = Heartbeat(tmp_path / "heartbeat")
    hb.beat(OPEN_NOW)
    replaced = []
    real = os.replace

    def spy(src, dst):
        replaced.append((str(src), str(dst)))
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    hb.beat(OPEN_NOW + timedelta(minutes=1))
    (src, dst) = replaced[0]
    assert dst == str(hb.path) and src != dst  # written to a temp file, then renamed over the target


def test_garbage_file_counts_as_no_beat(tmp_path):
    path = tmp_path / "heartbeat"
    path.write_text("not a time")
    assert Heartbeat(path).last() is None


def test_market_is_open_follows_the_xnys_calendar():
    assert market_is_open(OPEN_NOW)
    assert not market_is_open(CLOSED_NOW)
    assert not market_is_open(datetime(2026, 3, 4, 21, 0, tzinfo=UTC))  # 16:00 New York, closed
    assert not market_is_open(datetime(2026, 12, 25, 15, 0, tzinfo=UTC))  # holiday
    assert not market_is_open(datetime(2026, 11, 27, 19, 0, tzinfo=UTC))  # day after Thanksgiving, closed 13:00 ET


class RecordingNotifier:
    def __init__(self):
        self.sent = []

    def send(self, level, title, body=""):
        self.sent.append((level, title, body))
        return True


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setenv("INVESTIQ_DATA_DIR", str(tmp_path / "data"))
    notifier = RecordingNotifier()
    monkeypatch.setattr("investiq.live.notify.make_notifier", lambda settings: notifier)
    heartbeat = Heartbeat(tmp_path / "data" / "live" / "heartbeat")

    def at(now):
        monkeypatch.setattr("investiq.live.heartbeat.utcnow", lambda: now)

    return notifier, heartbeat, at


def check(*args):
    return runner.invoke(app, ["live", "check-heartbeat", *args])


def test_open_market_and_stale_heartbeat_alerts_and_exits_1(env):
    notifier, heartbeat, at = env
    heartbeat.beat(OPEN_NOW - timedelta(minutes=120))
    at(OPEN_NOW)
    result = check("--max-age-minutes", "90")
    assert result.exit_code == 1
    (sent,) = notifier.sent
    assert sent[0] == "critical" and sent[1] == "Heartbeat stale" and "120 min" in sent[2]


def test_open_market_and_missing_heartbeat_alerts_and_exits_1(env):
    notifier, _, at = env
    at(OPEN_NOW)
    result = check()
    assert result.exit_code == 1
    assert [s[1] for s in notifier.sent] == ["Heartbeat missing"]


def test_closed_market_and_stale_heartbeat_is_quiet(env):
    notifier, heartbeat, at = env
    heartbeat.beat(CLOSED_NOW - timedelta(days=3))
    at(CLOSED_NOW)
    assert check().exit_code == 0
    assert notifier.sent == []


def test_open_market_and_fresh_heartbeat_is_quiet(env):
    notifier, heartbeat, at = env
    heartbeat.beat(OPEN_NOW - timedelta(minutes=10))
    at(OPEN_NOW)
    result = check("--max-age-minutes", "90")
    assert result.exit_code == 0
    assert notifier.sent == []


def test_max_age_must_be_positive(env):
    assert check("--max-age-minutes", "0").exit_code == 2


def test_live_help_lists_check_heartbeat():
    result = runner.invoke(app, ["live", "--help"])
    assert result.exit_code == 0
    assert "check-heartbeat" in result.output
