"""PPO allocation strategy (task 2.5, part 2).

The policy is stateless: it sees only `make_observations` rows (no portfolio weights), so
`simulate(open, close, strategy.target_weights(close))` reproduces what `PortfolioEnv(include_weights=False)` trained
on. Costs still reach the policy through the env's reward (log equity ratio after costs).

At inference the observation normaliser is frozen (`VecNormalize.training=False`, `norm_reward=False`) and the action
is the deterministic mean, turned into weights by the env's own softmax with the availability mask.

shortcut: `target_weights` calls `model.predict` once per bar (batching would make rows depend on the batch size
through BLAS rounding, which breaks the "row t uses rows <= t" test to the last digit); about 1 ms per bar, so
~1 minute per 50,000 hourly bars. Upgrade to batched inference with a tolerance if that ever matters.
shortcut: `vecnormalize.pkl` and `model.zip` are pickles; load only files this code wrote.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from investiq.backtest.sim import CostModel
from investiq.data.dataset import Panel
from investiq.envs.observations import make_observations
from investiq.envs.portfolio_env import PortfolioEnv, softmax_weights
from investiq.strategies.base import Strategy

MODEL_FILE = "model.zip"
NORMALIZER_FILE = "vecnormalize.pkl"
CONFIG_FILE = "ppo_config.json"


LOGIT_BOUND = 5.0  # SB3 needs finite action bounds; the env accepts any logits (a weight ratio up to e^10)


class _BoundedLogits(gym.Wrapper):
    """The env's logit action space is unbounded; give SB3 a finite box. `predict` clips to it."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.action_space = spaces.Box(-LOGIT_BOUND, LOGIT_BOUND, shape=env.action_space.shape, dtype=np.float32)


@dataclass(frozen=True)
class PPOConfig:
    total_timesteps: int
    window: int = 20
    seed: int = 0
    n_steps: int = 2048
    batch_size: int = 256
    learning_rate: float = 3e-4
    gamma: float = 0.99
    costs: CostModel = field(default_factory=CostModel)
    initial_cash: float = 10_000.0

    def __post_init__(self) -> None:
        if self.total_timesteps < 1:
            raise ValueError("total_timesteps must be >= 1")
        if self.window < 2:
            raise ValueError("window must be >= 2")

    @classmethod
    def from_dict(cls, data: dict) -> PPOConfig:
        return cls(**{**data, "costs": CostModel(**data["costs"])})


class PPOStrategy:
    name = "ppo"

    def __init__(self, model: PPO, normalizer: VecNormalize, symbols: list[str], config: PPOConfig) -> None:
        normalizer.training = False
        normalizer.norm_reward = False
        self.model = model
        self.normalizer = normalizer
        self.symbols = list(symbols)
        self.config = config

    def target_weights(self, close: pd.DataFrame) -> pd.DataFrame:
        if list(close.columns) != self.symbols:
            raise ValueError(f"close must have the training columns {self.symbols}, got {list(close.columns)}")
        window = self.config.window
        out = np.full(close.shape, np.nan)
        if len(close) > window:
            flat = make_observations(close, window).reshape(len(close), -1).astype(np.float32)
            obs = self.normalizer.normalize_obs(flat[window:])  # frozen statistics: no update
            available = close.notna().to_numpy()
            for i, row in enumerate(obs):
                t = window + i
                action, _ = self.model.predict(row[None, :], deterministic=True)
                out[t] = softmax_weights(action[0], available[t])[:-1]
        return pd.DataFrame(out, index=close.index, columns=close.columns)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(path / MODEL_FILE)
        self.normalizer.save(str(path / NORMALIZER_FILE))
        record = {"symbols": self.symbols, "window": self.config.window, "config": asdict(self.config)}
        (path / CONFIG_FILE).write_text(json.dumps(record, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path | str) -> PPOStrategy:
        path = Path(path)
        record = json.loads((path / CONFIG_FILE).read_text())
        model = PPO.load(path / MODEL_FILE, device="cpu")
        with (path / NORMALIZER_FILE).open("rb") as handle:
            normalizer = pickle.load(handle)
        return cls(model, normalizer, record["symbols"], PPOConfig.from_dict(record["config"]))


def train_ppo(open_: pd.DataFrame, close: pd.DataFrame, config: PPOConfig) -> PPOStrategy:
    """Train on the whole of (open_, close), starting after the observation warm-up, and freeze the normaliser."""
    window = config.window
    if len(close) < window + 2:
        raise ValueError(f"need at least {window + 2} bars to train, got {len(close)}")
    torch.set_num_threads(1)
    observations = make_observations(close, window)  # from the full history, so the warm-up rows are not cut off
    env = PortfolioEnv(
        open_.iloc[window:],
        close.iloc[window:],
        observations=observations[window:],
        initial_cash=config.initial_cash,
        costs=config.costs,
        window=window,
        include_weights=False,
    )
    n_steps = min(config.n_steps, config.total_timesteps)  # a short run does about the steps it was asked for
    venv = VecNormalize(DummyVecEnv([lambda: _BoundedLogits(env)]), norm_obs=True, norm_reward=True, gamma=config.gamma)
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=n_steps,
        batch_size=min(config.batch_size, n_steps),
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        seed=config.seed,
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=config.total_timesteps)
    venv.training = False
    venv.norm_reward = False
    return PPOStrategy(model, venv, list(close.columns), config)


def ppo_factory(config: PPOConfig) -> Callable[[Panel], Strategy]:
    """Walk-forward factory: trains on the training slice it is given and nothing else."""

    def factory(train: Panel) -> Strategy:
        return train_ppo(train.fields["open"], train.fields["close"], config)

    return factory
