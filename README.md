# InvestIQ

An algorithmic trading platform using Machine Learning and Reinforcement Learning to trade stocks via the Alpaca API. The project implements multiple approaches including LSTM for price prediction and PPO (Proximal Policy Optimization) for trading decisions.

## Features

- **Data Pipeline**: Automated download of historical OHLCV data from Alpaca for DJIA stocks
- **Technical Indicators**: RSI, MACD, ADX computed at hourly and daily intervals
- **Multiple ML Models**:
  - LSTM for time series price prediction
  - PPO with sliding window observations
  - PPO with technical indicators
  - Multi-stock portfolio management with PPO
- **Paper Trading**: Integration with Alpaca's paper trading API for live testing

## Project Structure

```
InvestIQ/
├── pyproject.toml                   # Dependencies (uv), ruff and pytest config
├── uv.lock                          # Locked dependency versions
├── .env.example                     # Template for API credentials
│
├── investiq/
│   ├── cli.py                       # `investiq` command line
│   ├── broker/                      # Alpaca API integration
│   │   ├── authentification.py      # API key management
│   │   ├── historical_data.py       # Historical data fetching
│   │   ├── current_stock_data.py    # Real-time data
│   │   ├── account.py               # Account management
│   │   └── trading.py               # Order execution
│   │
│   ├── data/                        # Dataset pipeline
│   │   ├── download.py              # Download historical stock data
│   │   └── build.py                 # Generate technical indicators
│   │
│   ├── features/                    # Feature engineering
│   │   ├── build_features.py        # Main feature builder
│   │   └── indicators.py            # Technical indicators (RSI, MACD, ADX)
│   │
│   ├── envs/                        # Gym environments for RL
│   │   └── stock_market_env.py      # Trading environments
│   │
│   ├── train/                       # RL training
│   │   ├── ppo.py                   # PPO training & evaluation
│   │   └── experiments.py           # Experiments run by `investiq train`
│   │
│   ├── research/                    # Needs the `research` extra for the LSTM
│   │   ├── lstm.py                  # LSTM training & evaluation
│   │   └── my_algo.py               # Momentum experiments
│   │
│   └── strategies/ backtest/ risk/ live/   # Placeholders for upcoming work
│
├── scripts/
│   └── smoke_paper_api.py           # Manual check of the Alpaca paper API
├── tests/                           # pytest suite
│
├── data/
│   ├── raw/DJIA/                    # Raw historical data
│   └── processed/DJIA/              # Data with indicators
│
├── models/
│   ├── PPO/                         # Saved PPO models
│   └── LSTM/                        # Saved LSTM models
│
├── logs/                            # TensorBoard logs
│   ├── PPO/
│   └── LSTM/
│
└── Explore/                         # Jupyter notebooks for experimentation
```

## Installation

### 1. Clone and install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv installs it if missing).

```bash
git clone <repository-url>
cd InvestIQ

# Core install (PyTorch CPU build)
uv sync

# Optional: LSTM code (TensorFlow, scikit-learn)
uv sync --extra research
```

### 2. Configure Alpaca API credentials

1. Create an account at [Alpaca](https://alpaca.markets/)
2. Get your API key and secret from the dashboard
3. Create your `.env` file:

```bash
cp .env.example .env
```

4. Edit `.env` with your credentials:
```
APCA_API_KEY_ID="your_alpaca_api_key"
APCA_API_SECRET_KEY="your_alpaca_secret_key"
```

The old names `API_KEY` and `SECRET_KEY` still work. Never commit `.env`.

Other settings (all optional unless noted, see `.env.example`):

| Variable | Meaning |
|----------|---------|
| `TRADING_MODE` | `paper` (default) or `live` |
| `INVESTIQ_DATA_DIR` | Data folder, default `data` |
| `RISK_MAX_POSITION_PCT`, `RISK_MAX_GROSS_EXPOSURE_PCT`, `RISK_MAX_DAILY_LOSS_PCT` | Percent of equity, `0 < x <= 100` |
| `RISK_MAX_ORDER_NOTIONAL` | Max value of one order, `> 0` |
| `RISK_MAX_ORDERS_PER_DAY` | Integer `> 0` |
| `RISK_ALLOWED_SYMBOLS` | Comma-separated symbols the bot may trade |

`investiq trade` refuses to start (exit code 3) when the keys are missing. In live mode it also needs
`--i-understand-live` and every `RISK_*` value set.

## Usage

### Step 1: Download Historical Data

```bash
uv run investiq data download
```

This downloads hourly OHLCV data for all 30 DJIA stocks from 2017-01-01 to 2024-05-01.

### Step 2: Build Features

```bash
uv run investiq features build
```

Generates technical indicators (RSI, MACD, ADX) for all downloaded stocks.

### Step 3: Train Models

```bash
uv run investiq train ppo-indicators --dataset aapl
```

Available experiments (`--dataset aapl|djia`, default `aapl`):
| Command | Description |
|---------|-------------|
| `investiq train lstm` | LSTM model for price prediction (needs the `research` extra) |
| `investiq train ppo-window` | PPO with 30-step price window as input |
| `investiq train ppo-indicators` | PPO with technical indicators as input |
| `investiq train ppo-multi` | PPO for multi-stock portfolio (all DJIA stocks) |

`investiq backtest` and `investiq trade` are placeholders and exit with code 2 until they are implemented
(`trade` exits with code 3 first if the configuration does not allow trading).

### Development

```bash
uv run pytest -q
uv run ruff check .
```

### Step 4: Monitor Training

```bash
tensorboard --logdir logs
```

Open http://localhost:6006 in your browser.

## Paper trading

`investiq trade` runs one decision per trading session, a few minutes after the open, on the daily closes of the
sessions before it, and sends the orders to Alpaca. Start with the paper account.

1. Put these in `.env` (never commit it; see `.env.example`): your Alpaca **paper** keys `APCA_API_KEY_ID` and
   `APCA_API_SECRET_KEY`, `TRADING_MODE=paper`, and every risk limit: `RISK_MAX_POSITION_PCT`,
   `RISK_MAX_GROSS_EXPOSURE_PCT`, `RISK_MAX_ORDER_NOTIONAL`, `RISK_MAX_ORDERS_PER_DAY`, `RISK_MAX_DAILY_LOSS_PCT`
   and `RISK_ALLOWED_SYMBOLS`. The bot refuses to start (exit code 3) when one is missing, even in paper mode, or
   when a traded symbol is not in `RISK_ALLOWED_SYMBOLS`.
2. Dry run first. It decides and reports the planned orders in the log and sends none:

   ```bash
   uv run investiq trade --dry-run --strategy rebalance --symbols AAPL,MSFT
   ```

3. Then a real paper run:

   ```bash
   uv run investiq trade --strategy rebalance --symbols AAPL,MSFT
   ```

   Strategies: `buy-hold`, `rebalance` (default), `trend` (weights from `--weights AAPL=0.5,MSFT=0.5`, equal by
   default) and `ppo` (`--model-dir` of a trained run; its symbols must equal `--symbols`). `--poll-interval`
   sets the seconds between loop iterations (default 60). Ctrl-C stops the loop and leaves open orders and
   positions as they are.
4. From another terminal:

   ```bash
   uv run investiq live status            # halt flag, STOP file, heartbeat age, pending orders, last equity
   uv run investiq live status --broker   # also the account and open orders at Alpaca
   uv run investiq live kill              # STOP file, cancel all open orders, halt, alert
   uv run investiq live kill --flatten    # same, and close every position
   uv run investiq live resume --yes      # clear the STOP file and the halt; does not start trading
   ```

   `live kill` works whether or not `investiq trade` is running. After a kill or any halt, `investiq trade`
   refuses to start until `live resume --yes`.

State (SQLite store, heartbeat, STOP file) lives in `<INVESTIQ_DATA_DIR>/live`. Alerts go to Telegram when
`TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are set, else to the log.

## Trading Environments

The project includes 4 custom Gym environments in `investiq/envs/stock_market_env.py`:

| Environment | Observation | Action Space | Description |
|-------------|-------------|--------------|-------------|
| `StockTradingWindowEnv` | Last 30 prices + position | Discrete(3) | Single stock, price window |
| `StockTradingIndicatorsEnv` | Indicators + position | Discrete(3) | Single stock, technical indicators |
| `MultiStockTradingEnv` | All stocks data + positions + cash | MultiDiscrete([3]*30) | 30 stocks, buy/hold/sell each |
| `MultiStockRepartitionTradingEnv` | All stocks data + positions | Box(0,1,30) | 30 stocks, portfolio allocation |

Actions: 0 = Sell, 1 = Hold, 2 = Buy

## Technical Indicators

Computed at both hourly and daily intervals:

- **RSI** (Relative Strength Index): Momentum oscillator measuring speed of price changes
- **MACD** (Moving Average Convergence Divergence): Trend-following momentum indicator
- **ADX** (Average Directional Index): Trend strength indicator

## Data

The project handles stock splits automatically for:
- AAPL (4:1 split on 2020-08-31)
- AMZN (20:1 split on 2022-06-03)
- WMT (3:1 split on 2024-02-24)

## API Reference

See [docs/API.md](docs/API.md) for detailed API documentation.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is for educational purposes. Use at your own risk for actual trading.
