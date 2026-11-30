"""Look-ahead and hygiene tests for investiq.features.build_features.add_indicators."""

import numpy as np
import pandas as pd
import pytest

from investiq.features.build_features import add_indicators

BASES = ["RSI", "MACD_line", "signal_line", "MACD_histogram", "ADX", "plus_di", "minus_di"]
HOURS = [f"{b}_hours" for b in BASES]
DAYS = [f"{b}_days" for b in BASES]


def make_hourly(start="2024-03-01", n_days=40, seed=7):
    """Continuous 24h hourly bars (UTC), so UTC and New York session dates differ for 4-5 bars a day.

    The window crosses the US DST change of 2024-03-10.
    """
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=n_days * 24, freq="h", tz="UTC")
    close = 100 + np.cumsum(rng.normal(0, 1, len(t)))
    high = close + rng.uniform(0.1, 1.0, len(t))
    low = close - rng.uniform(0.1, 1.0, len(t))
    return pd.DataFrame({"t": t, "c": close, "h": high, "l": low})


def indicator_values(df):
    return df[HOURS + DAYS].reset_index(drop=True)


def test_output_columns_and_row_count():
    df = make_hourly()
    out = add_indicators(df)
    assert len(out) == len(df)
    for col in HOURS + DAYS:
        assert col in out.columns
    assert out[HOURS + DAYS].notna().any().all()


def test_no_lookahead_under_truncation():
    full = add_indicators(make_hourly())
    df = make_hourly()
    rng = np.random.default_rng(123)
    cuts = sorted(rng.choice(np.arange(30, len(df)), size=25, replace=False))
    assert len(cuts) >= 20
    for k in cuts:
        truncated = add_indicators(df.iloc[: k + 1])
        pd.testing.assert_frame_equal(
            indicator_values(full.iloc[: k + 1]),
            indicator_values(truncated),
            check_exact=False,
            rtol=1e-9,
            atol=1e-9,
            obj=f"indicators truncated at row {k} ({df['t'].iloc[k]})",
        )


def ny_sessions(n_sessions, seed=1):
    """24 hourly bars per America/New_York calendar day, starting 2024-03-04 00:00 ET."""
    t = pd.date_range("2024-03-04 00:00", periods=24 * n_sessions, freq="h", tz="America/New_York")
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, len(t)))
    high = close + rng.uniform(0.1, 1.0, len(t))
    low = close - rng.uniform(0.1, 1.0, len(t))
    return pd.DataFrame({"t": t.tz_convert("UTC"), "c": close, "h": high, "l": low})


@pytest.mark.parametrize("n_sessions", [3, 40])
def test_daily_value_is_previous_ny_session(n_sessions):
    df = ny_sessions(n_sessions)
    out = add_indicators(df)
    session = np.arange(len(df)) // 24  # 24 bars per calendar day (no DST change in the first 3 days)

    if n_sessions == 3:
        assert out.loc[session == 0, DAYS].isna().all().all()  # first session has no previous one
        for s in (1, 2):  # every row of a session carries one single value
            assert (out.loc[session == s, DAYS].nunique() <= 1).all()

    # Independent reference: one bar per session (last close, max high, min low) run through the
    # hourly path of the same function; its value at session i must sit on every row of session i+1.
    sessions = df.assign(day=df["t"].dt.tz_convert("America/New_York").dt.date).groupby("day")
    daily = sessions.agg(t=("t", "last"), c=("c", "last"), h=("h", "max"), l=("l", "min")).reset_index(drop=True)
    daily_out = add_indicators(daily)
    day_index = df["t"].dt.tz_convert("America/New_York").dt.date.map({d: i for i, d in enumerate(sessions.groups)})
    for base in BASES:
        expected = daily_out[f"{base}_hours"].shift(1).to_numpy()[day_index.to_numpy()]
        np.testing.assert_allclose(out[f"{base}_days"].to_numpy(), expected, rtol=1e-12, atol=1e-12, equal_nan=True)

    # Prices from session k onwards must not change any row of sessions <= k.
    k = n_sessions - 1
    changed = df.copy()
    changed.loc[day_index.to_numpy() >= k, ["c", "h", "l"]] += 50
    out_changed = add_indicators(changed)
    rows = (day_index.to_numpy() <= k).nonzero()[0]
    pd.testing.assert_frame_equal(out.loc[rows, DAYS], out_changed.loc[rows, DAYS])


def test_session_boundary_is_new_york_not_utc():
    # Each NY session (2024-04-01 onwards, EDT = UTC-4) has two bars: a decoy at 15:00 UTC (11:00 ET) that
    # stays at 1000, and the last bar of the session at 02:00 UTC the next day (22:00 ET) that rises by 1.
    # Grouped by NY date the daily close is the rising bar (RSI 100); grouped by UTC date it would be the
    # flat decoy.
    decoy_t = pd.date_range("2024-04-01 15:00", periods=30, freq="24h", tz="UTC")
    late_t = pd.date_range("2024-04-02 02:00", periods=30, freq="24h", tz="UTC")
    decoy = pd.DataFrame({"t": decoy_t, "c": 1000.0})
    late = pd.DataFrame({"t": late_t, "c": 100.0 + np.arange(30)})
    df = pd.concat([decoy, late]).sort_values("t").reset_index(drop=True)
    df["h"], df["l"] = df["c"] + 0.5, df["c"] - 0.5
    out = add_indicators(df)
    # Rows from the 17th session on carry the RSI of 14+ completed sessions, all gains.
    assert (out.loc[out["t"] >= pd.Timestamp("2024-04-19", tz="UTC"), "RSI_days"] == 100.0).all()


def test_input_frame_not_mutated():
    df = make_hourly(n_days=10)
    df["t"] = df["t"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")  # string timestamps must not be converted in place
    before = df.copy(deep=True)
    columns_before = list(df.columns)
    add_indicators(df)
    assert list(df.columns) == columns_before
    pd.testing.assert_frame_equal(df, before)


def test_accepts_long_price_column_names():
    df = make_hourly(n_days=20)
    long_df = df.rename(columns={"c": "close", "h": "high", "l": "low"})
    pd.testing.assert_frame_equal(
        add_indicators(df)[HOURS + DAYS], add_indicators(long_df)[HOURS + DAYS]
    )


def test_unsorted_or_missing_columns_rejected():
    df = make_hourly(n_days=3)
    with pytest.raises(ValueError):
        add_indicators(df.iloc[::-1])
    with pytest.raises(ValueError):
        add_indicators(df.drop(columns=["h"]))
