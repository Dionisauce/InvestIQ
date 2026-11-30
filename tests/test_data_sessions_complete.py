import logging

import pandas as pd

from investiq.data import sessions

ET = "America/New_York"


def day_bars(date: str, first="09:30", last="15:30") -> pd.DataFrame:
    """30-minute bars of one day at ET wall-clock start times; `last` is the start of the final bar."""
    local = pd.date_range(f"{date} {first}", f"{date} {last}", freq="30min", tz=ET)
    n = len(local)
    return pd.DataFrame(
        {
            "t": local.tz_convert("UTC"),
            "open": [float(i + 1) for i in range(n)],
            "high": [float(i + 2) for i in range(n)],
            "low": [float(i) for i in range(n)],
            "close": [float(i + 1.5) for i in range(n)],
            "volume": [100.0] * n,
            "trade_count": [10.0] * n,
            "vwap": [float(i + 1) for i in range(n)],
        }
    )


def test_xnys_sessions_is_public_and_the_old_name_is_an_alias():
    opens, closes = sessions.xnys_sessions()
    assert len(opens) == len(closes) > 2000
    assert sessions._sessions is sessions.xnys_sessions


def test_complete_normal_day_is_kept(caplog):
    with caplog.at_level(logging.WARNING):
        out = sessions.to_daily(day_bars("2024-06-12"), require_complete=True)
    assert len(out) == 1 and out["close"].iloc[0] == 13.5
    assert caplog.records == []


def test_complete_early_close_day_is_kept(caplog):
    with caplog.at_level(logging.WARNING):  # 2024-11-29 closes at 13:00, so the last bar starts at 12:30
        out = sessions.to_daily(day_bars("2024-11-29", last="12:30"), require_complete=True)
    assert len(out) == 1
    assert caplog.records == []


def test_session_missing_its_last_bar_is_dropped_and_warned(caplog):
    frame = pd.concat([day_bars("2024-06-11"), day_bars("2024-06-12", last="15:00")], ignore_index=True)
    with caplog.at_level(logging.WARNING):
        out = sessions.to_daily(frame, require_complete=True)
    assert out["t"].dt.tz_convert(ET).dt.date.astype(str).tolist() == ["2024-06-11"]
    assert len(caplog.records) == 1 and "2024-06-12" in caplog.records[0].getMessage()


def test_early_close_day_cut_one_bar_short_is_dropped():
    out = sessions.to_daily(day_bars("2024-11-29", last="12:00"), require_complete=True)
    assert out.empty


def test_default_keeps_incomplete_sessions():
    out = sessions.to_daily(day_bars("2024-06-12", last="15:00"))
    assert len(out) == 1
