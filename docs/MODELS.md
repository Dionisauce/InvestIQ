# Models

## PPO allocation policy

Code: `investiq/strategies/ppo.py`. Environment: [ENVIRONMENTS.md](ENVIRONMENTS.md).

`PPOStrategy` implements the same `Strategy` interface as the baselines (`buy-hold`, `rebalance`, `trend`):
`target_weights(close)` returns one row of target weights per bar, and row `t` uses `close` rows up to `t` only.

- **Policy input**: the `make_observations` rows of `PortfolioEnv(include_weights=False)`. The policy does not see
  its own portfolio, so `simulate(open, close, strategy.target_weights(close))` reproduces what it trained on.
- **Algorithm**: stable-baselines3 `PPO("MlpPolicy")` on CPU, wrapped in `VecNormalize` (observations and reward).
  At inference the normaliser is frozen and the action is the deterministic mean, turned into weights by the
  environment's softmax with the availability mask.
- **Costs**: reach the policy through the reward (log equity ratio after costs), using `PPOConfig.costs`.

### Configuration (`PPOConfig`)

| Field | Default |
|-------|---------|
| `total_timesteps` | required |
| `window` | 20 |
| `seed` | 0 |
| `n_steps` | 2048 (capped at `total_timesteps`) |
| `batch_size` | 256 (capped at `n_steps`) |
| `learning_rate` | 3e-4 |
| `gamma` | 0.99 |
| `costs` | `CostModel()`: 5 bps slippage, 0 commission |
| `initial_cash` | 10,000 |

### Training and saving

```bash
uv run investiq train ppo --timeframe 1D --start 2018-01-01 --end 2024-01-01 \
    --timesteps 200000 --slippage-bps 5 --commission-bps 0
```

The run folder under `models/` holds `model.zip`, `vecnormalize.pkl`, `ppo_config.json` and the registry's
`config.json` (git commit, data hash). `model.zip` and `vecnormalize.pkl` are pickles: load only files this code
wrote.

```python
from investiq.strategies.ppo import PPOStrategy

strategy = PPOStrategy.load("models/<run folder>")
weights = strategy.target_weights(close)   # close must have the training columns, in order
```

### Evaluation

`investiq backtest --strategies buy-hold,rebalance,trend,ppo --candidate ppo --max-drawdown 0.25` trains a new PPO
on each fold's training window and tests it on the fold's test window, next to the baselines. Gate G2 passes when
PPO's Sharpe beats the best baseline in more than half of the folds and its worst fold drawdown stays within the
limit.

## LSTM (research)

`investiq/research/lstm.py` holds an earlier LSTM price-prediction experiment. It needs the `research` extra
(`uv sync --extra research`) and is not connected to the CLI, the backtest or the trading loop.
