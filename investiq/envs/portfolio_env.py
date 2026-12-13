"""Portfolio-allocation environment that executes exactly like `simulate()` (task 2.5).

The action chosen at bar t's close fills at bar t+1's open through `execute_bar` with the same
`CostModel`; the portfolio is then marked at bar t+1's close. The episode ends (truncated, since the
end of the data is not a terminal state) when t+1 is the last row.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from investiq.backtest.sim import (
    CostModel,
    ExecState,
    _validate,
    execute_bar,
    mark_to_close,
    portfolio_value,
)
from investiq.envs.observations import make_observations, n_features


def softmax_weights(logits: np.ndarray, available: np.ndarray) -> np.ndarray:
    """Weights for symbols (len n) and cash (last): softmax over logits, unavailable symbols forced to 0."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 1 or z.shape[0] != available.shape[0] + 1:
        raise ValueError("logits must have one entry per symbol plus cash")
    if not np.isfinite(z).all():
        raise ValueError("logits must be finite")
    mask = np.append(available, True)  # cash is always available
    z = np.where(mask, z, -np.inf)
    e = np.exp(z - z.max())
    return e / e.sum()


class PortfolioEnv(gym.Env):
    metadata: dict = {"render_modes": []}

    def __init__(
        self,
        open_: pd.DataFrame,
        close: pd.DataFrame,
        observations: np.ndarray | None = None,
        initial_cash: float = 10_000.0,
        costs: CostModel = CostModel(),
        min_trade_notional: float = 1.0,
        window: int = 20,
        include_weights: bool = True,
    ) -> None:
        super().__init__()
        n_bars, n_sym = open_.shape if isinstance(open_, pd.DataFrame) else (0, 0)
        _validate(
            open_,
            close,
            pd.DataFrame(np.nan, index=open_.index, columns=open_.columns),
            initial_cash,
            costs,
            False,
            min_trade_notional,
        )
        if n_bars < 2:
            raise ValueError("need at least 2 bars")
        if observations is None:
            observations = make_observations(close, window)
        if observations.shape != (n_bars, n_sym, n_features(window)):
            raise ValueError(f"observations must have shape {(n_bars, n_sym, n_features(window))}")

        self.symbols = list(open_.columns)
        self.index = open_.index
        self._opens = open_.to_numpy(dtype=float)
        self._closes = close.to_numpy(dtype=float)
        self._available = ~np.isnan(self._closes)
        self._obs = observations
        self.initial_cash = float(initial_cash)
        self.costs = costs
        self.min_trade_notional = min_trade_notional
        self.n_bars, self.n_symbols = n_bars, n_sym
        self.include_weights = include_weights

        self.action_space = spaces.Box(-np.inf, np.inf, shape=(n_sym + 1,), dtype=np.float32)
        size = n_sym * observations.shape[2] + (n_sym + 1 if include_weights else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        self._t = 0
        self._state: ExecState | None = None

    def _weights(self) -> np.ndarray:
        """Current portfolio weights (symbols, then cash) at the last known prices."""
        s = self._state
        equity = portfolio_value(s)
        values = np.where(s.shares != 0, s.shares * np.nan_to_num(s.last_px), 0.0)
        return np.append(values, s.cash) / equity

    def _observation(self) -> np.ndarray:
        flat = self._obs[self._t].reshape(-1)
        if not self.include_weights:  # stateless policy: the observation is a function of prices only
            return flat.astype(np.float32)
        return np.concatenate([flat, self._weights()]).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None, start_index: int = 0):
        super().reset(seed=seed)
        if not 0 <= start_index <= self.n_bars - 2:
            raise ValueError(f"start_index must be in [0, {self.n_bars - 2}]")
        self._t = start_index
        self._state = mark_to_close(
            ExecState(
                cash=self.initial_cash,
                shares=np.zeros(self.n_symbols),
                pending=np.full(self.n_symbols, np.nan),
                last_px=np.full(self.n_symbols, np.nan),
                initial_cash=self.initial_cash,
            ),
            self._closes[start_index],
        )
        return self._observation(), self._info([])

    def _info(self, trades: list[dict]) -> dict:
        return {
            "time": self.index[self._t],
            "equity": portfolio_value(self._state),
            "cash": self._state.cash,
            "weights": self._weights(),
            "trades": trades,
        }

    def step(self, action):
        if self._state is None:
            raise RuntimeError("call reset() before step()")
        t = self._t
        if t >= self.n_bars - 1:
            raise RuntimeError("episode is over, call reset()")
        target = softmax_weights(action, self._available[t])[:-1]
        equity_before = portfolio_value(self._state)
        state, trades = execute_bar(
            self._state,
            self._opens[t + 1],
            target,
            self.costs,
            False,
            self.min_trade_notional,
            self.index[t + 1],
            self.symbols,
        )
        self._state = mark_to_close(state, self._closes[t + 1])
        self._t = t + 1
        reward = float(np.log(portfolio_value(self._state) / equity_before))
        truncated = self._t == self.n_bars - 1
        return self._observation(), reward, False, truncated, self._info(trades)
