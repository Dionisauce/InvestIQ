from investiq.broker.historical_data import get_historical_data
from investiq.data import store
from investiq.data.bars import make_client


def get_DJIA_history():
    symbols = ["AMZN",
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
               "DOW"]
    for symbol in symbols:
        historical_data_1H_df = get_historical_data(symbol, "2017-01-01", "2024-05-01", "1H")
        historical_data_1H_df.to_csv(f"data/raw/DJIA/historical_data_bars_1H_{symbol}.csv", index=False)

def get_symbols_history(symbols):
    for symbol in symbols:
        historical_data_1D_df = get_historical_data(symbol, "2017-01-01", "2024-05-01", "1D")
        historical_data_1D_df.to_csv(f"data/raw/historical_data_bars_1D_{symbol}.csv", index=False)

        historical_data_1H_df = get_historical_data(symbol, "2017-01-01", "2024-05-01", "1H")
        historical_data_1H_df.to_csv(f"data/raw/historical_data_bars_1H_{symbol}.csv", index=False)

def download_all():
    get_symbols_history(["AAPL"])
    get_DJIA_history()


# Same list as get_DJIA_history above; task 1.3 removes the old pipeline and leaves this as the only copy.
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
