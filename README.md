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
├── main_get_historical_data.py      # Download historical stock data
├── main_build_historical_data_features.py  # Generate technical indicators
├── main_train_model.py              # Train ML/RL models
├── test_API.py                      # Test Alpaca API integration
├── requirements.txt
├── .env.example                     # Template for API credentials
│
├── src/
│   ├── API/                         # Alpaca API integration
│   │   ├── authentification.py      # API key management
│   │   ├── historical_data.py       # Historical data fetching
│   │   ├── current_stock_data.py    # Real-time data
│   │   ├── account.py               # Account management
│   │   └── trading.py               # Order execution
│   │
│   ├── features/                    # Feature engineering
│   │   ├── build_features.py        # Main feature builder
│   │   └── indicators.py            # Technical indicators (RSI, MACD, ADX)
│   │
│   ├── environnement/               # Gym environments for RL
│   │   └── stock_market_env.py      # Trading environments
│   │
│   └── models/                      # ML/RL models
│       ├── train_model_PPO.py       # PPO training & evaluation
│       └── train_LSTM_model.py      # LSTM training & evaluation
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

### 1. Clone and setup environment

```bash
git clone <repository-url>
cd InvestIQ

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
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
API_KEY="your_alpaca_api_key"
SECRET_KEY="your_alpaca_secret_key"
```

## Usage

### Step 1: Download Historical Data

```bash
python main_get_historical_data.py
```

This downloads hourly OHLCV data for all 30 DJIA stocks from 2017-01-01 to 2024-05-01.

### Step 2: Build Features

```bash
python main_build_historical_data_features.py
```

Generates technical indicators (RSI, MACD, ADX) for all downloaded stocks.

### Step 3: Train Models

Edit `main_train_model.py` to select your experiment, then run:

```bash
python main_train_model.py
```

Available training functions:
| Function | Description |
|----------|-------------|
| `train_LSTM()` | LSTM model for price prediction |
| `train_PPO_window()` | PPO with 30-step price window as input |
| `train_PPO_indicators()` | PPO with technical indicators as input |
| `train_PPO_MultiActions()` | PPO for multi-stock portfolio (all DJIA stocks) |

### Step 4: Monitor Training

```bash
tensorboard --logdir logs
```

Open http://localhost:6006 in your browser.

## Trading Environments

The project includes 4 custom Gym environments in `src/environnement/stock_market_env.py`:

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
