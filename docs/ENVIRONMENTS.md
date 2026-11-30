# Trading Environments Documentation

This document describes the custom Gymnasium environments for reinforcement learning in `src/environnement/stock_market_env.py`.

## Overview

All environments follow the Gymnasium interface:
- `reset()`: Initialize environment, return initial observation
- `step(action)`: Execute action, return (observation, reward, done, truncated, info)
- `render()`: Visualize environment (not implemented)

---

## StockTradingWindowEnv

Single-stock trading environment using a sliding window of prices.

### Observation Space

```python
Box(low=-inf, high=inf, shape=(31,), dtype=float32)
```

- First 30 values: Last 30 closing prices
- Last value: Current position (0 = cash, 1 = holding stock)

### Action Space

```python
Discrete(3)
```

| Action | Meaning |
|--------|---------|
| 0 | Sell |
| 1 | Hold |
| 2 | Buy |

### State Variables

- `cash_amount`: Available cash (starts at $10,000)
- `position`: 0 (cash) or 1 (holding 1 share)
- `portfolio_value`: Total value (cash + stock value)

### Usage

```python
from src.environnement.stock_market_env import StockTradingWindowEnv

env = StockTradingWindowEnv(price_series, window_size=30)
obs, info = env.reset()

action = 2  # Buy
obs, reward, done, truncated, info = env.step(action)
```

---

## StockTradingIndicatorsEnv

Single-stock trading environment using technical indicators.

### Observation Space

```python
Box(low=-inf, high=inf, shape=(n_features + 1,), dtype=float32)
```

- All columns from input DataFrame (price + indicators)
- Plus current position

### Action Space

Same as `StockTradingWindowEnv` (Discrete(3))

### Input Data Format

DataFrame must include column `'c'` for closing price. Other columns are used as features.

Example columns:
- `c`: Close price
- `RSI_days`, `RSI_hours`: RSI indicators
- `MACD_line_days`, `MACD_line_hours`: MACD
- `ADX_days`, `ADX_hours`: ADX

### Usage

```python
from src.environnement.stock_market_env import StockTradingIndicatorsEnv

env = StockTradingIndicatorsEnv(df_with_indicators)
obs, info = env.reset()
```

---

## MultiStockTradingEnv

Multi-stock portfolio environment for trading 30 DJIA stocks simultaneously.

### Observation Space

```python
Box(low=-inf, high=inf, shape=(30 * (n_features + 2) + 1,), dtype=float32)
```

Contains:
- Stock data for all 30 stocks
- Position (shares held) for each stock
- Invested amount for each stock
- Available cash

### Action Space

```python
MultiDiscrete([3, 3, 3, ..., 3])  # 30 stocks
```

Each stock can have action 0 (sell), 1 (hold), or 2 (buy).

### Trading Logic

- **Sell**: Sells entire position for that stock
- **Buy**: Buys $1,000 worth if cash available
- Buys are executed in round-robin until cash < $1,000

### State Variables

- `cash`: Available cash (starts at $100,000)
- `positions`: Array of shares held for each stock
- `invested_amount`: Array of $ invested in each stock

### Usage

```python
from src.environnement.stock_market_env import MultiStockTradingEnv

env = MultiStockTradingEnv(djia_dataframe)
obs, info = env.reset()

# Action for all 30 stocks
action = [2, 1, 0, 1, 2, ...]  # Buy, Hold, Sell, ...
obs, reward, done, truncated, info = env.step(action)
```

---

## MultiStockRepartitionTradingEnv

Portfolio allocation environment with continuous action space.

### Observation Space

```python
Box(low=-inf, high=inf, shape=(30 * (n_features + 2),), dtype=float32)
```

### Action Space

```python
Box(low=0, high=1, shape=(30,), dtype=float32)
```

Actions represent portfolio weights (must sum to 1).

### Trading Logic

At each step, the entire portfolio is rebalanced according to the action weights:
- `action[i] = 0.1` means 10% of portfolio in stock i
- All positions are adjusted to match target allocation

### Usage

```python
from src.environnement.stock_market_env import MultiStockRepartitionTradingEnv

env = MultiStockRepartitionTradingEnv(djia_dataframe)
obs, info = env.reset()

# Allocate 10% to first 10 stocks, 0% to rest
action = [0.1] * 10 + [0.0] * 20
obs, reward, done, truncated, info = env.step(action)
```

---

## Reward Function

All environments use the same reward:

```python
reward = portfolio_value_current - portfolio_value_previous
```

This is the dollar change in portfolio value from the previous step.

---

## Baseline Comparison

Each environment provides methods for comparing against a buy-and-hold baseline:

```python
# Agent's portfolio value
agent_value = env.calculate_buying_power()

# Buy-and-hold baseline value
baseline_value = env.calculate_buying_power_baseline()
```

---

## Environment Wrappers

For training with Stable-Baselines3, wrap environments:

```python
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

def make_env(data):
    def _init():
        return StockTradingIndicatorsEnv(data)
    return _init

env = DummyVecEnv([make_env(train_data)])
env = VecNormalize(env, norm_obs=True, norm_reward=True)
```

`VecNormalize` normalizes observations and rewards, which helps training stability.

---

## Creating Custom Environments

To create a new environment:

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class MyTradingEnv(gym.Env):
    def __init__(self, data):
        super().__init__()
        self.data = data
        
        # Define spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(your_obs_size,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)
        
    def reset(self, **kwargs):
        # Reset state
        self.current_step = 0
        self.portfolio_value = 10000
        return self._get_obs(), {}
    
    def step(self, action):
        # Execute action
        self._take_action(action)
        self.current_step += 1
        
        done = self.current_step >= len(self.data) - 1
        reward = self._calculate_reward()
        obs = self._get_obs()
        
        return obs, reward, done, False, {}
    
    def _get_obs(self):
        # Return current observation
        pass
    
    def _take_action(self, action):
        # Execute trading action
        pass
    
    def _calculate_reward(self):
        # Calculate reward
        pass
```
