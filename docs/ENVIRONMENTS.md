# Trading Environment

InvestIQ has one Gymnasium environment, `PortfolioEnv` in `investiq/envs/portfolio_env.py`. PPO trains in it
(see [MODELS.md](MODELS.md)). It executes orders with the same functions and the same `CostModel` as the backtest
simulator (`investiq/backtest/sim.py`), so a trained policy is evaluated under the rules it learned with.

## Timing

The action chosen at bar `t`'s close fills at bar `t+1`'s open, with slippage and commission from the `CostModel`.
The portfolio is then marked at bar `t+1`'s close. The episode is truncated (not terminated) when `t+1` is the
last row of the data.

## Construction

```python
from investiq.backtest.sim import CostModel
from investiq.envs import PortfolioEnv

env = PortfolioEnv(
    open_,                       # DataFrame: rows = bar times, columns = symbols
    close,                       # same shape
    observations=None,           # default: make_observations(close, window)
    initial_cash=10_000.0,
    costs=CostModel(slippage_bps=5.0, commission_bps=0.0),
    min_trade_notional=1.0,
    window=20,
    include_weights=True,
)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)
```

`reset(start_index=k)` starts the episode at row `k`. `info` holds `time`, `equity`, `cash`, `weights` (symbols,
then cash) and the `trades` of the step.

## Action space

`Box(-inf, inf, shape=(n_symbols + 1,))`: one logit per symbol plus one for cash. The target weights are the
softmax of the logits. A symbol with no price at bar `t` gets weight 0; cash is always available. Weights are
long-only and sum to 1. Non-finite logits raise `ValueError`.

## Observation space

`Box(-inf, inf, shape=(n_symbols * (window + 2) [+ n_symbols + 1],), dtype=float32)`.

Per symbol, `make_observations(close, window)` (`investiq/envs/observations.py`) gives `window + 2` features at row
`t`, using only `close` rows up to `t`:

- log returns of the last `window` bars, oldest first,
- their rolling standard deviation (needs at least 2 valid returns),
- 1.0 if the symbol has a close at `t`, else 0.0.

NaN becomes 0. No scaling is fitted here; PPO training normalises with `VecNormalize`.

With `include_weights=True` the current portfolio weights (symbols, then cash) are appended. PPO training uses
`include_weights=False`, which makes the policy a function of prices only.

## Reward

`log(equity after the step / equity before the step)`, with equity measured after costs.
