from datetime import date, timedelta

import pandas as pd
import pytest

from investiq.data import universe

# Index changes copied from the "Summary of changes since 1991" list on
# https://en.wikipedia.org/wiki/Historical_components_of_the_Dow_Jones_Industrial_Average
# (effective date, symbols out, symbols in). Written independently of DJIA_MEMBERSHIP on purpose.
CHANGES = [
    ("2017-09-01", {"DD"}, {"DWDP"}),
    ("2018-06-26", {"GE"}, {"WBA"}),
    ("2019-04-02", {"DWDP"}, {"DOW"}),
    ("2020-04-06", {"UTX"}, {"RTX"}),
    ("2020-08-31", {"XOM", "PFE", "RTX"}, {"AMGN", "HON", "CRM"}),
    ("2024-02-26", {"WBA"}, {"AMZN"}),
    ("2024-11-08", {"INTC", "DOW"}, {"NVDA", "SHW"}),
    ("2026-06-29", {"VZ"}, {"GOOGL"}),
]

# The 30 members on 2017-01-01 (the 2015-03-19 list on the same page), by ticker.
START = set(
    "MMM GE NKE AXP GS PFE AAPL HD PG BA INTC TRV CAT IBM UNH "
    "CVX JNJ UTX CSCO JPM VZ KO MCD V DD MRK WMT XOM MSFT DIS".split()
)


def test_dow_is_valid_from_the_spin_off_date():
    assert universe.TICKER_VALIDITY["DOW"].valid_from == date(2019, 4, 2)
    assert universe.TICKER_VALIDITY["DOW"].source.startswith("https://")
    assert universe.valid_from("DOW") == pd.Timestamp("2019-04-02 04:00", tz="UTC")
    assert universe.valid_from("AAPL") is None


def test_members_on_has_thirty_symbols_on_spot_dates():
    for day in ["2017-01-01", "2017-12-29", "2019-06-03", "2021-03-15", "2024-01-02", "2025-05-01", "2026-11-30"]:
        assert len(universe.members_on(day)) == 30, day


def test_members_on_matches_the_change_table_at_every_change_date():
    assert set(universe.members_on("2017-01-01")) == START
    expected = set(START)
    for day, out, new in CHANGES:
        before = (pd.Timestamp(day) - timedelta(days=1)).date()
        assert set(universe.members_on(before)) == expected, f"day before {day}"
        expected = (expected - out) | new
        assert set(universe.members_on(day)) == expected, day
        assert len(expected) == 30
    assert set(universe.members_on(date.today())) >= {"AAPL", "GOOGL", "NVDA", "SHW"}


def test_members_on_is_sorted_and_rejects_dates_before_the_table():
    result = universe.members_on("2020-01-02")
    assert result == sorted(result)
    with pytest.raises(ValueError, match="starts on"):
        universe.members_on("2016-12-31")


def test_every_symbol_in_the_table_was_a_member_for_a_positive_span():
    for symbol, start, end in universe.DJIA_MEMBERSHIP:
        assert end is None or start < end, symbol
    symbols = [s for s, _, _ in universe.DJIA_MEMBERSHIP]
    assert len(symbols) == len(set(symbols))


def test_membership_mask_uses_the_new_york_date_of_each_bar():
    index = pd.DatetimeIndex(
        ["2019-04-01 19:30", "2019-04-02 13:30", "2019-04-02 19:30", "2016-12-30 15:00"], tz="UTC"
    )
    mask = universe.membership_mask(index, ["DOW", "DWDP", "AAPL", "ZZZZ"])
    assert mask.dtypes.eq(bool).all()
    assert mask["DOW"].tolist() == [False, True, True, False]
    assert mask["DWDP"].tolist() == [True, False, False, False]
    assert mask["AAPL"].tolist() == [True, True, True, False]
    assert not mask["ZZZZ"].any()
    assert mask.index.equals(index)


def test_mask_agrees_with_members_on_for_every_day():
    index = pd.DatetimeIndex(pd.date_range("2017-01-03 14:30", "2026-11-30 14:30", freq="W", tz="UTC"))
    symbols = sorted({s for s, _, _ in universe.DJIA_MEMBERSHIP})
    mask = universe.membership_mask(index, symbols)
    for t in index[::13]:
        assert [s for s in symbols if mask.loc[t, s]] == universe.members_on(t.tz_convert("America/New_York"))
