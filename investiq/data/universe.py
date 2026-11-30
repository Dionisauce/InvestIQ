"""Point-in-time universe facts: reused tickers and DJIA membership by date.

Both tables exist so a dataset never mixes two companies under one ticker and a backtest can ask who was
in the index on a given day instead of using today's 30 names for 2017 (survivorship bias).
"""

from dataclasses import dataclass
from datetime import date

import pandas as pd

SESSION_TZ = "America/New_York"


@dataclass(frozen=True)
class TickerValidity:
    """Bars stored under `symbol` before `valid_from` belong to a different company and must be dropped."""

    symbol: str
    valid_from: date
    reason: str
    source: str


# Only reuses that affect the default DJIA list or the membership table below are listed.
# DD is reused too (E. I. du Pont until 2017-08-31; DuPont de Nemours, the renamed DowDuPont, from 2019-06), but it is
# not listed: DD is only a DJIA member until 2017-08-31, so the membership mask never reaches its later bars.
# Do not use DD bars after 2017-08-31 outside that mask. UTX -> RTX (2020) is a rename, not a reuse.
TICKER_VALIDITY: dict[str, TickerValidity] = {
    "DOW": TickerValidity(
        "DOW",
        date(2019, 4, 2),
        "DOW was The Dow Chemical Company until it merged into DowDuPont on 2017-09-01; Dow Inc. (spun off "
        "from DowDuPont on 2019-04-01) began trading as DOW on 2019-04-02.",
        "https://en.wikipedia.org/wiki/Historical_components_of_the_Dow_Jones_Industrial_Average "
        "(2019-04-02 change); S&P DJI release 'Dow Set to Join Dow Jones Industrial Average', 2019-03-26 "
        "(NYSE: DOW replaces DowDuPont NYSE: DWDP effective 2019-04-02)",
    ),
}


def valid_from(symbol: str) -> pd.Timestamp | None:
    """First instant (America/New_York midnight, as UTC) from which `symbol`'s bars belong to the current company."""
    entry = TICKER_VALIDITY.get(symbol)
    if entry is None:
        return None
    return pd.Timestamp(entry.valid_from, tz=SESSION_TZ).tz_convert("UTC")


# Index membership, 2017-01-01 to 2026-11-30, as (symbol, first day in index, first day out of index or None).
# Both dates are the effective dates of the index changes, in New York time: in on `start`, out from `end`.
# Source (fetched 2026-11-30): https://en.wikipedia.org/wiki/Historical_components_of_the_Dow_Jones_Industrial_Average
# Its full component list per change date was used: the 30 names in force since 2015-03-19 (Apple added) and the
# changes of 2017-09-01, 2018-06-26, 2019-04-02, 2020-04-06, 2020-08-31, 2024-02-26, 2024-11-08 and 2026-06-29.
# The page lists company names; the tickers are those the companies traded under on the dates in question
# (current components cross-checked against https://en.wikipedia.org/wiki/List_of_Dow_Jones_Industrial_Average_companies;
# DWDP/DOW/DD from the S&P DJI releases of 2017-08-24 and 2019-03-26; UTX/RTX from the Raytheon/United
# Technologies merger releases of 2020-03-30 and 2020-04-03). Tickers that no longer trade (UTX, DWDP, WBA) have no
# new bars; the DD rows cover E. I. du Pont until DowDuPont replaced it.
_START = date(2017, 1, 1)  # in the index before the table starts
DJIA_MEMBERSHIP: tuple[tuple[str, date | None, date | None], ...] = (
    ("AAPL", _START, None),
    ("AMGN", date(2020, 8, 31), None),
    ("AMZN", date(2024, 2, 26), None),
    ("AXP", _START, None),
    ("BA", _START, None),
    ("CAT", _START, None),
    ("CRM", date(2020, 8, 31), None),
    ("CSCO", _START, None),
    ("CVX", _START, None),
    ("DD", _START, date(2017, 9, 1)),
    ("DIS", _START, None),
    ("DOW", date(2019, 4, 2), date(2024, 11, 8)),
    ("DWDP", date(2017, 9, 1), date(2019, 4, 2)),
    ("GE", _START, date(2018, 6, 26)),
    ("GOOGL", date(2026, 6, 29), None),
    ("GS", _START, None),
    ("HD", _START, None),
    ("HON", date(2020, 8, 31), None),
    ("IBM", _START, None),
    ("INTC", _START, date(2024, 11, 8)),
    ("JNJ", _START, None),
    ("JPM", _START, None),
    ("KO", _START, None),
    ("MCD", _START, None),
    ("MMM", _START, None),
    ("MRK", _START, None),
    ("MSFT", _START, None),
    ("NKE", _START, None),
    ("NVDA", date(2024, 11, 8), None),
    ("PFE", _START, date(2020, 8, 31)),
    ("PG", _START, None),
    ("RTX", date(2020, 4, 6), date(2020, 8, 31)),
    ("SHW", date(2024, 11, 8), None),
    ("TRV", _START, None),
    ("UNH", _START, None),
    ("UTX", _START, date(2020, 4, 6)),
    ("V", _START, None),
    ("VZ", _START, date(2026, 6, 29)),
    ("WBA", date(2018, 6, 26), date(2024, 2, 26)),
    ("WMT", _START, None),
    ("XOM", _START, date(2020, 8, 31)),
)

TABLE_START = _START


def _in_index(start: date, end: date | None, day: date) -> bool:
    return start <= day and (end is None or day < end)


def members_on(day) -> list[str]:
    """Sorted symbols in the index on `day` (anything pandas parses to a date). Raises before 2017-01-01."""
    d = pd.Timestamp(day).date()
    if d < TABLE_START:
        raise ValueError(f"membership table starts on {TABLE_START}, asked for {d}")
    return sorted(s for s, start, end in DJIA_MEMBERSHIP if _in_index(start, end, d))


def membership_mask(index: pd.DatetimeIndex, symbols) -> pd.DataFrame:
    """Boolean frame (index x symbols): True where the symbol was in the index on the New York date of the row.

    Symbols that were never members, and rows before 2017-01-01, are False.
    """
    days = pd.DatetimeIndex(index)
    days = days.tz_localize("UTC") if days.tz is None else days
    days = days.tz_convert(SESSION_TZ).tz_localize(None).normalize()
    out = pd.DataFrame(False, index=index, columns=list(symbols))
    for symbol, start, end in DJIA_MEMBERSHIP:
        if symbol in out.columns:
            inside = days >= pd.Timestamp(start)
            if end is not None:
                inside &= days < pd.Timestamp(end)
            out[symbol] |= inside
    return out
