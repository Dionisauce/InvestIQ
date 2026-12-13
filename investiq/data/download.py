from investiq.data import store
from investiq.data.bars import make_client

DJIA_SYMBOLS = [
    "AMZN",
    "AXP",
    "AMGN",
    "AAPL",
    "BA",
    "CAT",
    "CSCO",
    "CVX",
    "GS",
    "HD",
    "HON",
    "IBM",
    "INTC",
    "JNJ",
    "KO",
    "JPM",
    "MCD",
    "MMM",
    "MRK",
    "MSFT",
    "NKE",
    "PG",
    "TRV",
    "UNH",
    "CRM",
    "VZ",
    "V",
    "WMT",
    "DIS",
    "DOW",
]

# Index ETF kept next to the members as the benchmark; not a DJIA member, so it stays out of DJIA_SYMBOLS.
BENCHMARK_SYMBOLS = ["DIA"]


def refresh_symbols() -> list[str]:
    """Everything the daily refresh downloads: every DJIA member since 2017 (removed ones too, so backtests are free
    of survivorship bias), then the benchmark ETF.

    `DJIA_SYMBOLS` is an older fixed list of 30 and misses members added since 2024 and members removed before; the
    membership table in `investiq.data.universe` is the source of truth.
    """
    from investiq.data.universe import DJIA_MEMBERSHIP

    members = sorted({symbol for symbol, _, _ in DJIA_MEMBERSHIP})
    return [*members, *BENCHMARK_SYMBOLS]


def refresh_all(symbols, settings, start="2017-01-01", client=None):
    """Re-download adjusted 30-minute bars per symbol into the Parquet store; one line per symbol.

    A symbol that fails is reported and skipped so one bad ticker does not stop the rest.
    Returns (results, failed_symbols).
    """
    client = client or make_client(settings)
    results, failed = [], []
    for symbol in symbols:
        try:
            result = store.refresh(symbol, client, settings.data_dir, start=start)
        except Exception as exc:
            print(f"{symbol}: FAILED: {exc}")
            failed.append(symbol)
            continue
        print(
            f"{result.symbol}: rows={result.rows} first={result.first} last={result.last} "
            f"changed_past={result.changed_past}"
        )
        results.append(result)
    return results, failed
