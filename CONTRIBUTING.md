# Contributing to InvestIQ

Thank you for your interest in contributing to InvestIQ!

## Getting Started

1. Fork the repository
2. Clone your fork locally
3. Install dependencies with [uv](https://docs.astral.sh/uv/):
   ```bash
   uv sync
   ```

## Development Guidelines

### Code Style

- Follow PEP 8 guidelines
- Use meaningful variable and function names
- Add docstrings to functions and classes
- Keep functions focused and small

### Project Structure

- **Bars, dataset and sessions** go in `investiq/data/`
- **Feature engineering** (indicators) goes in `investiq/features/`
- **Trading environments and observations** go in `investiq/envs/`
- **Strategies** (baselines, PPO) go in `investiq/strategies/`
- **Backtest, metrics and gates** go in `investiq/backtest/`
- **Risk limits** go in `investiq/risk/`
- **Alpaca adapters and the trading loop** go in `investiq/live/`
- **Experiments** go in `investiq/research/` and `Explore/`
- **Tests** go in `tests/` and never use the network or real Alpaca keys; mock the alpaca-py client

### Adding New Features

1. Create a new branch: `git checkout -b feature/your-feature-name`
2. Make your changes
3. Test your changes thoroughly
4. Update documentation if needed
5. Submit a pull request

### Adding New Indicators

1. Add the calculation in `investiq/features/indicators.py` and call it from `add_indicators`
2. Keep the timing rule: row `t` may only use data up to the close of bar `t` (`tests/test_features_leak.py` checks this)

### Adding New Strategies

1. Add a class with `name` and `target_weights(close)` in `investiq/strategies/` (see `strategies/base.py`)
2. Register it in `BASELINES` in `investiq/backtest/walkforward.py` (for `investiq backtest`) and in `STRATEGIES` in
   `investiq/live/runtime.py` (for `investiq trade`)
3. Row `t` of the weights may only use `close` rows up to `t`

### Changing the Environment

`PortfolioEnv` in `investiq/envs/portfolio_env.py` must keep executing orders through `investiq/backtest/sim.py`, so
training and backtesting use the same fills and costs. Change observations in `investiq/envs/observations.py`.

## Testing

Before submitting:

```bash
uv run ruff check .
uv run pytest -q
```

The PPO tests (`tests/test_strategies_ppo.py`, `tests/test_backtest_cli_ppo.py`) train small models and are slow
and memory-hungry; run them on their own when you touch PPO code.

## Reporting Issues

When reporting issues, please include:

- Python version
- Operating system
- Full error traceback
- Steps to reproduce

## Ideas for Contribution

- [ ] Add more technical indicators (Bollinger Bands, Stochastic, etc.)
- [ ] Add more baseline strategies
- [ ] Add more RL algorithms (A2C, SAC, TD3)
- [ ] Create a web dashboard for monitoring
