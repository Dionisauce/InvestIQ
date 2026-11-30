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

- **API integrations** go in `investiq/broker/`
- **Feature engineering** goes in `investiq/features/`
- **Trading environments** go in `investiq/envs/`
- **Model training code** goes in `investiq/train/` (PPO) and `investiq/research/`
- **Experiments and notebooks** go in `Explore/`

### Adding New Features

1. Create a new branch: `git checkout -b feature/your-feature-name`
2. Make your changes
3. Test your changes thoroughly
4. Update documentation if needed
5. Submit a pull request

### Adding New Indicators

To add a new technical indicator:

1. Add the calculation function in `investiq/features/indicators.py`
2. Call it from `investiq/features/build_features.py`
3. Update the data processing in `investiq/data/build.py` if needed

### Adding New Environments

To add a new trading environment:

1. Create a new class in `investiq/envs/stock_market_env.py`
2. Inherit from `gymnasium.Env`
3. Implement `reset()`, `step()`, `_next_observation()`, `_take_action()`, `_calculate_reward()`
4. Add evaluation function in `investiq/train/ppo.py`

## Testing

Before submitting:

1. Ensure all imports work correctly
2. Test with a small subset of data first
3. Verify model training completes without errors
4. Check that saved models can be loaded and used for inference

## Reporting Issues

When reporting issues, please include:

- Python version
- Operating system
- Full error traceback
- Steps to reproduce

## Ideas for Contribution

- [ ] Add more technical indicators (Bollinger Bands, Stochastic, etc.)
- [ ] Implement transaction costs in environments
- [ ] Add Sharpe ratio to reward function
- [ ] Create a backtesting framework
- [ ] Add unit tests
- [ ] Implement live paper trading loop
- [ ] Add more RL algorithms (A2C, SAC, TD3)
- [ ] Create a web dashboard for monitoring
