import pandas as pd
import pytest

from investiq.data import bars, sessions

ET = "America/New_York"


def day_bars(date: str, first="04:00", last="19:30") -> pd.DataFrame:
    """Every 30-minute bar of one calendar day (pre-market to post-market) at ET wall-clock times."""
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


def local_times(df: pd.DataFrame) -> list[str]:
    return [t.strftime("%H:%M") for t in df["t"].dt.tz_convert(ET)]


REGULAR = [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in (0, 30) if (h, m) >= (9, 30)]


def test_normal_day_keeps_only_regular_hours():
    out = sessions.regular_session_only(day_bars("2024-06-12"))
    assert local_times(out) == REGULAR
    assert len(out) == 13


def test_bars_straddling_the_open_or_close_are_dropped():
    out = sessions.regular_session_only(day_bars("2024-06-12", "09:00", "16:30"))
    assert local_times(out)[0] == "09:30" and local_times(out)[-1] == "15:30"


DST_WEEKS = [("2024-03-08", "2024-03-11"), ("2024-11-01", "2024-11-04")]


@pytest.mark.parametrize("days", DST_WEEKS, ids=["march", "november"])
def test_dst_change_week_stays_aligned_to_local_session(days):
    frame = pd.concat([day_bars(d) for d in days], ignore_index=True)
    out = sessions.regular_session_only(frame)
    assert len(out) == 26
    assert local_times(out) == REGULAR * 2
    utc_open_hours = {t.hour for t in out["t"][out["t"].dt.tz_convert(ET).dt.strftime("%H:%M") == "09:30"]}
    assert utc_open_hours == {13, 14}


def test_day_after_thanksgiving_is_an_early_close():
    out = sessions.regular_session_only(day_bars("2024-11-29"))
    assert local_times(out) == ["09:30", "10:00", "10:30", "11:00", "11:30", "12:00", "12:30"]


@pytest.mark.parametrize(
    "date", ["2024-11-28", "2024-12-25", "2024-06-15"], ids=["thanksgiving", "christmas", "saturday"]
)
def test_holidays_and_weekends_have_no_regular_bars(date):
    assert sessions.regular_session_only(day_bars(date)).empty


def test_hourly_normal_day_has_seven_bars_last_one_half_hour():
    out = sessions.to_hourly(day_bars("2024-06-12"))
    assert local_times(out) == ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    assert out["volume"].tolist() == [200.0] * 6 + [100.0]


def test_hourly_early_close_has_four_bars_last_one_half_hour():
    out = sessions.to_hourly(day_bars("2024-11-29"))
    assert local_times(out) == ["09:30", "10:30", "11:30", "12:30"]
    assert out["volume"].tolist() == [200.0, 200.0, 200.0, 100.0]


def test_hourly_across_dst_week_uses_local_session_hours():
    frame = pd.concat([day_bars(d) for d in ("2024-03-08", "2024-03-11")], ignore_index=True)
    out = sessions.to_hourly(frame)
    assert len(out) == 14
    assert local_times(out) == ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"] * 2


def test_hourly_values_are_exact():
    frame = pd.DataFrame(
        {
            "t": pd.to_datetime(
                ["2024-06-12 13:30", "2024-06-12 14:00", "2024-06-12 14:30", "2024-06-12 15:00"], utc=True
            ),
            "open": [10.0, 11.0, 20.0, 21.0],
            "high": [12.0, 15.0, 22.0, 30.0],
            "low": [9.0, 10.0, 18.0, 19.0],
            "close": [11.0, 14.0, 21.0, 25.0],
            "volume": [100.0, 300.0, 50.0, 50.0],
            "trade_count": [5.0, 7.0, 1.0, 2.0],
            "vwap": [10.0, 12.0, 20.0, 24.0],
        }
    )
    out = sessions.to_hourly(frame)
    assert out["t"].tolist() == list(pd.to_datetime(["2024-06-12 13:30", "2024-06-12 14:30"], utc=True))
    first, second = out.iloc[0], out.iloc[1]
    assert (first["open"], first["high"], first["low"], first["close"]) == (10.0, 15.0, 9.0, 14.0)
    assert first["volume"] == 400.0 and first["trade_count"] == 12.0
    assert first["vwap"] == pytest.approx((10 * 100 + 12 * 300) / 400)
    assert (second["open"], second["high"], second["low"], second["close"]) == (20.0, 30.0, 18.0, 25.0)
    assert second["volume"] == 100.0 and second["trade_count"] == 3.0
    assert second["vwap"] == pytest.approx(22.0)


def test_daily_open_and_close_are_first_and_last_regular_bar():
    frame = pd.concat([day_bars(d) for d in ("2024-06-12", "2024-06-13", "2024-11-29")], ignore_index=True)
    regular = sessions.regular_session_only(frame)
    out = sessions.to_daily(frame)
    assert len(out) == 3
    for (_, row), (_, day) in zip(out.iterrows(), regular.groupby(regular["t"].dt.tz_convert(ET).dt.date), strict=True):
        assert row["open"] == day["open"].iloc[0]
        assert row["close"] == day["close"].iloc[-1]
        assert row["high"] == day["high"].max() and row["low"] == day["low"].min()
        assert row["volume"] == day["volume"].sum()
    assert local_times(out) == ["09:30"] * 3
    assert str(out["t"].dt.tz) == "UTC"


def test_aggregation_keeps_columns_and_handles_empty():
    empty = bars._empty()
    for func in (sessions.regular_session_only, sessions.to_hourly, sessions.to_daily):
        out = func(empty)
        assert out.empty
        assert list(out.columns) == bars.COLUMNS
