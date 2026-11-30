# Models Documentation

This document describes the ML/RL models implemented in InvestIQ.

## Overview

InvestIQ implements two main approaches:
1. **Supervised Learning (LSTM)**: Predict future prices, then trade based on predictions
2. **Reinforcement Learning (PPO)**: Learn trading policy directly from market interactions

---

## LSTM Model

**File**: `src/models/train_LSTM_model.py`

### Architecture

```
Input (window_size, n_features)
    │
    ▼
LSTM (128 units, return_sequences=True)
    │
    ▼
LSTM (128 units)
    │
    ▼
Dense (1 unit) → Predicted price
```

### Training

```python
train_LSTM_model(df_train, df_val, features_column, model_name, epochs=100)
```

**Parameters**:
- `df_train`: Training DataFrame
- `df_val`: Validation DataFrame
- `features_column`: List of column names to use as features (e.g., `['c', 'n', 'v']`)
- `model_name`: Name for saving the model
- `epochs`: Number of training epochs

**Outputs**:
- Model saved to `models/LSTM/{model_name}.keras`
- Scaler saved to `models/LSTM/scaler_{model_name}.pkl`

### Trading Strategy

The LSTM model predicts the next price. Trading decisions:
- If predicted price > current price → Buy
- If predicted price < current price → Sell

### Evaluation Metrics

- Direction accuracy: % of correct up/down predictions
- Portfolio value over time vs baseline (buy-and-hold)

---

## PPO Models

**File**: `src/models/train_model_PPO.py`

PPO (Proximal Policy Optimization) is a policy gradient RL algorithm that learns to maximize cumulative rewards.

### Training Configuration

```python
PPO(
    policy="MlpPolicy",
    env=env,
    device='cuda',
    n_steps=2048,
    n_epochs=10,
    learning_rate=0.0001,
    batch_size=128
)
```

### Environment Variants

#### 1. Window Environment (`StockTradingWindowEnv`)

**Observation**: Last 30 closing prices + current position (31 values)

**Use case**: Learn patterns from raw price movements

```python
train_PPO_window(data_train, data_test, date_test)
```

#### 2. Indicators Environment (`StockTradingIndicatorsEnv`)

**Observation**: Current price + all technical indicators + position

**Use case**: Learn from engineered features (RSI, MACD, ADX)

```python
train_PPO_indicators(data_train, data_test, date_test)
```

#### 3. Multi-Stock Environment (`MultiStockTradingEnv`)

**Observation**: All 30 stocks' data + positions + invested amounts + cash

**Action**: Buy/Hold/Sell for each of 30 stocks (MultiDiscrete)

**Use case**: Portfolio management across multiple stocks

```python
train_PPO_MultiActions(data_train, data_test, date_test)
```

#### 4. Portfolio Allocation Environment (`MultiStockRepartitionTradingEnv`)

**Observation**: All stocks' data + positions + invested amounts

**Action**: Continuous allocation percentages (must sum to 1)

**Use case**: Optimal portfolio weight allocation

---

## Reward Functions

All environments use the same basic reward:

```python
reward = portfolio_value_now - portfolio_value_previous
```

This encourages the agent to maximize portfolio growth at each step.

### Potential Improvements

1. **Risk-adjusted returns**:
   ```python
   sharpe_ratio = (returns - risk_free_rate) / std(returns)
   ```

2. **Drawdown penalty**:
   ```python
   reward = returns - lambda * max_drawdown
   ```

3. **Transaction cost penalty**:
   ```python
   reward = returns - transaction_cost * abs(position_change)
   ```

---

## Model Comparison

| Model | Pros | Cons |
|-------|------|------|
| LSTM | Interpretable predictions, fast inference | Doesn't optimize for trading directly |
| PPO Window | Learns from raw data | May overfit to specific patterns |
| PPO Indicators | Uses domain knowledge | Indicator selection matters |
| PPO Multi-Stock | Diversification | Large action space, slower training |

---

## Hyperparameter Tuning

Key hyperparameters to tune:

### LSTM
- `window_size`: 30 (default), try 10-60
- `lstm_units`: 128 (default), try 64-256
- `learning_rate`: 0.001 (default)
- `epochs`: 100 (default), monitor validation loss

### PPO
- `n_steps`: 2048 (default), steps before update
- `learning_rate`: 0.0001 (default), try 1e-5 to 1e-3
- `batch_size`: 128 (default)
- `n_epochs`: 10 (default), PPO update epochs
- `ent_coef`: 0.0 (default), try 0.001-0.01 for exploration

---

## Loading and Using Trained Models

### LSTM

```python
import tensorflow as tf
import joblib

model = tf.keras.models.load_model('models/LSTM/AAPL_1H_cnv.keras')
scaler = joblib.load('models/LSTM/scaler_AAPL_1H_cnv.pkl')

# Prepare input (window_size, n_features)
X = scaler.transform(data[['c', 'n', 'v']])
X = X[-30:].reshape(1, 30, 3)

prediction = model.predict(X)
```

### PPO

```python
from stable_baselines3 import PPO

model = PPO.load("models/PPO/indicators_1H_1D")

obs = env.reset()
action, _ = model.predict(obs)
```

---

## TensorBoard Monitoring

Training logs are saved to `logs/PPO/` and `logs/LSTM/`.

```bash
tensorboard --logdir logs
```

Metrics to monitor:
- `reward_mean`: Average reward per episode
- `loss`: Policy loss (PPO) or MSE loss (LSTM)
- `entropy_loss`: Exploration metric (PPO)
