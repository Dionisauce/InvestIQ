# API Documentation

This document describes the Alpaca API integration modules in `investiq/broker/`.

## Authentication

**File**: `investiq/broker/authentification.py`

```python
from investiq.broker.authentification import load_token

API_KEY, SECRET_KEY = load_token()
```

Loads credentials from `.env` file in project root.

---

## Historical Data

**File**: `investiq/broker/historical_data.py`

### `get_historical_data(symbol, start_date, end_date, timeframe)`

Fetches historical OHLCV bars from Alpaca.

**Parameters**:
- `symbol` (str): Stock ticker (e.g., "AAPL")
- `start_date` (str): Start date in "YYYY-MM-DD" format
- `end_date` (str): End date in "YYYY-MM-DD" format
- `timeframe` (str): Bar timeframe ("1H" for hourly, "1D" for daily)

**Returns**: `pandas.DataFrame` with columns:
- `t`: Timestamp
- `o`: Open price
- `h`: High price
- `l`: Low price
- `c`: Close price
- `v`: Volume
- `n`: Number of trades
- `vw`: Volume-weighted average price

**Example**:
```python
from investiq.broker.historical_data import get_historical_data

df = get_historical_data("AAPL", "2023-01-01", "2024-01-01", "1H")
```

---

## Account Management

**File**: `investiq/broker/account.py`

### `get_account()`

Returns account information including buying power, equity, and status.

**Returns**: `dict` with account details

### `get_account_portfolio_gain(start_date)`

Calculates portfolio performance since a given date.

**Parameters**:
- `start_date` (datetime): Starting date for calculation

**Returns**: `tuple(float, str)` - (gain_ratio, current_date)

**Example**:
```python
from datetime import datetime
from investiq.broker.account import get_account, get_account_portfolio_gain

account = get_account()
print(f"Buying Power: ${account['buying_power']}")

start = datetime(2024, 1, 1)
gain, date = get_account_portfolio_gain(start)
print(f"Gain since {start}: {gain:.2%}")
```

---

## Trading

**File**: `investiq/broker/trading.py`

### `create_order(symbol, amount, side='buy', type='market')`

Places a market order.

**Parameters**:
- `symbol` (str): Stock ticker
- `amount` (str): Dollar amount to trade (notional order)
- `side` (str): "buy" or "sell"
- `type` (str): Order type (default: "market")

**Returns**: `bool` - True if order successful

### `get_position(symbol)`

Gets current position for a symbol.

**Parameters**:
- `symbol` (str): Stock ticker

**Returns**: `str` - JSON response with position details

### `close_position(symbol)`

Closes entire position for a symbol.

**Parameters**:
- `symbol` (str): Stock ticker

**Returns**: `bool` - True if successful

### `close_all_positions()`

Closes all open positions.

**Returns**: `str` - JSON response

### `get_all_positions_repartition()`

Gets portfolio allocation percentages.

**Returns**: `tuple(list, list)` - (symbols, percentages)

**Example**:
```python
from investiq.broker.trading import create_order, get_position, close_position

# Buy $500 of AAPL
success = create_order("AAPL", "500")

# Check position
position = get_position("AAPL")

# Close position
closed = close_position("AAPL")
```

---

## Current Stock Data

**File**: `investiq/broker/current_stock_data.py`

### `get_all_active_stocks()`

Gets list of all tradable stocks on Alpaca.

**Returns**: `list[dict]` - List of stock information

### `get_latest_bars(symbols)`

Gets latest minute bars for multiple symbols.

**Parameters**:
- `symbols` (str): Comma-separated ticker symbols

**Returns**: `dict` - Latest bar data for each symbol

**Example**:
```python
from investiq.broker.current_stock_data import get_latest_bars

data = get_latest_bars("AAPL,MSFT,GOOGL")
print(data["bars"]["AAPL"]["c"])  # Latest AAPL close price
```

---

## Rate Limits

Alpaca API has rate limits. The `get_historical_data` function includes a 0.5s delay between paginated requests to avoid hitting limits.

For real-time trading, consider implementing exponential backoff for failed requests.

## Paper vs Live Trading

All endpoints in this project use the paper trading API (`paper-api.alpaca.markets`). To switch to live trading:

1. Get live API keys from Alpaca
2. Change base URLs from `paper-api.alpaca.markets` to `api.alpaca.markets`

⚠️ **Warning**: Live trading involves real money. Test thoroughly with paper trading first.
