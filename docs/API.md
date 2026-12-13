# Alpaca integration

All Alpaca access goes through alpaca-py. Credentials come from `investiq.settings.Settings`
(`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`; the old `API_KEY` / `SECRET_KEY` still work), read from the environment
or `.env`.

## Historical bars (`investiq/data/bars.py`)

`fetch_bars(client, symbol, start, end=None, timeframe="30Min")` returns a DataFrame with the columns `t` (bar start,
UTC), `open`, `high`, `low`, `close`, `volume`, `trade_count`, `vwap`. Bars are split- and dividend-adjusted and come
from the SIP feed. `make_client(settings)` builds the data client and raises `MissingApiKeys` when the keys are unset.

`investiq/data/store.py` keeps one Parquet file per symbol in `<data_dir>/bars/30Min/`, and
`investiq.data.download.refresh_all(symbols, settings, start)` refreshes them (this is what `investiq data download`
runs).

## Orders and account (`investiq/live/broker_alpaca.py`)

`AlpacaBroker` implements the `Broker` protocol of `investiq/live/types.py`:

| Method | Purpose |
|--------|---------|
| `get_clock()` | Market open/closed and next open/close |
| `get_account()` | Equity, cash, buying power and positions |
| `list_open_orders()` | Open orders |
| `get_order(client_order_id)` | One order, or `None` |
| `submit(intent)` | Market order; idempotent on `client_order_id` |
| `cancel_all_orders()` | Cancel every open order |
| `close_all_positions()` | Close every position |

Every request has a timeout. Rate limits (429), 5xx, timeouts and connection errors are retried with backoff;
rejections raise `OrderRejected`. In live mode the adapter refuses to start unless `check_trading_allowed` passes.
`investiq/live/fake_broker.py` is an in-memory broker for tests and dry runs.

## Live data (`investiq/live/data_alpaca.py`)

`AlpacaDataSource.daily_closes(symbols, now, lookback_sessions)` returns the daily closes of completed sessions,
built with the same `sessions.to_daily` as the backtest dataset. `latest_prices(symbols)` returns the latest trade price per symbol.

## Rate limits

Alpaca rate-limits API calls; the adapters retry on HTTP 429 as described above.
