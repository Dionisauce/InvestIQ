# InvestIQ

A research and paper-trading bot for US stocks on the Alpaca API. It downloads adjusted 30-minute bars, builds
point-in-time hourly or daily datasets, backtests baseline strategies and a PPO allocation policy with walk-forward
folds, and runs the chosen strategy once per trading session against an Alpaca paper account.

## Features

- **Data pipeline**: adjusted 30-minute SIP bars per symbol in Parquet, aggregated to NYSE-session hourly or daily
  bars, with RSI, MACD and ADX computed without look-ahead and no backfilling.
- **Backtest**: walk-forward folds, costs (slippage, commission), baselines (`buy-hold`, `rebalance`, `trend`) and
  PPO, with gate G2 to decide whether a candidate may go to paper trading.
- **PPO policy**: a stateless allocation policy trained in `PortfolioEnv`, which executes exactly like the backtest
  simulator.
- **Paper trading**: one decision per session through Alpaca, with risk limits, a kill switch and a heartbeat.
- **LSTM research code** (`investiq/research`, `research` extra): kept for reference, not wired into the CLI.

## Project Structure

```
InvestIQ/
├── pyproject.toml                   # Dependencies (uv), ruff and pytest config
├── uv.lock                          # Locked dependency versions
├── .env.example                     # Template for API credentials and risk limits
│
├── investiq/
│   ├── cli.py                       # `investiq` command line
│   ├── settings.py                  # Settings from the environment / .env, trading gate
│   │
│   ├── data/                        # Dataset pipeline
│   │   ├── bars.py                  # Alpaca historical bars (alpaca-py)
│   │   ├── store.py                 # One Parquet file of 30-minute bars per symbol
│   │   ├── download.py              # `data download`: DJIA_SYMBOLS and refresh_all
│   │   ├── sessions.py              # NYSE sessions; hourly and daily aggregation
│   │   ├── dataset.py               # Point-in-time panel (`features build`)
│   │   └── universe.py              # Reused tickers, DJIA membership by date
│   │
│   ├── features/                    # RSI, MACD and ADX
│   │   └── indicators.py
│   │
│   ├── envs/                        # Gymnasium environment for PPO
│   │   ├── portfolio_env.py         # PortfolioEnv
│   │   └── observations.py          # make_observations
│   │
│   ├── strategies/                  # Strategy interface, baselines, PPOStrategy
│   ├── backtest/                    # Simulator, metrics, walk-forward, gate G2, run registry, reports
│   ├── risk/                        # Risk manager (limits from RISK_* settings)
│   ├── live/                        # Trading loop, Alpaca broker and data adapters, store, heartbeat, alerts
│   └── research/                    # LSTM and momentum experiments (`research` extra)
│
├── tests/                           # pytest suite
├── docs/                            # API.md, ENVIRONMENTS.md, MODELS.md
├── Explore/                         # Jupyter notebooks (historical, not maintained)
│
├── data/                            # Not in git. bars/30Min/<SYMBOL>.parquet, processed/<timeframe>/<field>.parquet,
│                                    #   live/ (SQLite store, heartbeat, STOP file)
├── models/                          # Not in git. One folder per `train ppo` run
└── reports/                         # Not in git. One folder per `backtest` run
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

`investiq trade` refuses to start (exit code 3) when the keys are missing or any `RISK_*` value is unset, in paper
mode too. Live mode also needs `--i-understand-live`.

## Usage

Each step reads what the previous one wrote. All commands accept `--help`.

### 1. Download bars

```bash
uv run investiq data download                           # the 30 DJIA symbols since 2017-01-01
uv run investiq data download --symbols AAPL,MSFT --start 2020-01-01
```

Writes adjusted 30-minute bars to `data/bars/30Min/<SYMBOL>.parquet`. Needs the Alpaca keys. A symbol that fails
is reported and the others continue; the command then exits 1.

### 2. Build the dataset

```bash
uv run investiq features build --timeframe 1D
```

Aggregates the bars to NYSE sessions (`--timeframe 1D`) or session hours (`1H`, the default), adds the
indicators and writes one Parquet file per field to `data/processed/<timeframe>/`. Nothing is filled backwards;
the command prints the gaps it found.

### 3. Backtest

```bash
uv run investiq backtest                                # buy-hold, rebalance, trend
uv run investiq backtest --strategies buy-hold,rebalance,trend,ppo --candidate ppo --max-drawdown 0.25
```

Walk-forward folds (`--train-years`, `--test-months`), costs from `--slippage-bps` (default 5) and
`--commission-bps` (default 0). With `--candidate` and `--max-drawdown`, gate G2 decides whether the candidate
beats the best baseline and stays inside the drawdown limit. Results go to `reports/<run>/` (metrics, folds, gate).

### 4. Train PPO

```bash
uv run investiq train ppo --timeframe 1D --start 2018-01-01 --end 2024-01-01 --timesteps 200000
```

Trains on a date range of the processed panel with the same costs as the backtest (`--slippage-bps`,
`--commission-bps`) and saves a run folder under `models/`. Pass that folder to
`investiq trade --strategy ppo --model-dir ...`.

### 5. Paper trading

See [Paper trading](#paper-trading) below.

### Development

```bash
uv run pytest -q
uv run ruff check .
```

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

## Trading environment

`PortfolioEnv` (`investiq/envs/portfolio_env.py`) is the Gymnasium environment PPO trains in. See
[docs/ENVIRONMENTS.md](docs/ENVIRONMENTS.md) and [docs/MODELS.md](docs/MODELS.md).

## Technical Indicators

RSI, MACD and ADX are added as `*_hours` columns (computed on the dataset's own bars) and `*_days` columns (computed
on daily bars; each row carries the previous completed session). The timing rules are in
`investiq/features/indicators.py`.

## Data

Bars are downloaded split- and dividend-adjusted (`Adjustment.ALL`) from the SIP feed. Tickers that were reused by
another company are cut at their first valid date (`investiq/data/universe.py`).

## API Reference

See [docs/API.md](docs/API.md) for the Alpaca adapters.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is for educational purposes. Use at your own risk for actual trading.
