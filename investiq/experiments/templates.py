"""Strategy templates: what a user can pick in an ExperimentSpec, and how each one is fitted, saved and loaded.

Registering a template is one line in `TEMPLATES`. `max_weight` and DJIA membership are not applied here: the
engine applies them around the strategy a template returns.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from investiq.backtest.sim import CostModel
from investiq.backtest.walkforward import _investable
from investiq.data.dataset import Panel
from investiq.strategies.base import Strategy
from investiq.strategies.baselines import TrendFilter
from investiq.strategies.momentum_gbm import MomentumParams, MomentumStrategy, fit_momentum

if TYPE_CHECKING:
    from investiq.experiments.spec import ExperimentSpec

# TrendFilter freq by spec.rebalance: pandas period aliases that `baselines._period_starts` supports.
FREQ = {"monthly": "ME", "weekly": "W"}

INDEX_ETF = "DIA"  # only the index ETF: never traded by a template


def traded_symbols(panel: Panel, spec: ExperimentSpec) -> list[str]:
    """`spec.symbols`, or every symbol of the panel except the index ETF."""
    return list(spec.symbols) if spec.symbols else [s for s in panel.symbols if s != INDEX_ETF]


def align(moment, index: pd.DatetimeIndex) -> pd.Timestamp:
    """`moment` as a Timestamp comparable with `index` (same time zone, or naive UTC for a naive index)."""
    ts = pd.Timestamp(moment)
    if index.tz is None:
        return ts if ts.tz is None else ts.tz_convert("UTC").tz_localize(None)
    return ts.tz_localize(index.tz) if ts.tz is None else ts.tz_convert(index.tz)


def check_train_end(train: Panel, train_end) -> pd.Timestamp:
    """Refuse a training panel that reaches `train_end`: it would hold bars of the test window."""
    end = align(train_end, train.index)
    if len(train.index) and train.index.max() >= end:
        raise ValueError(f"training data reaches train_end ({train.index.max()} >= {end}); pass training data only")
    return end


class Template(Protocol):
    name: str
    label: str  # shown to the user, e.g. "Trend follower"
    description: str  # one plain sentence
    params_model: type[BaseModel]
    cost_units: int  # quota weight of one run

    def fit(self, train: Panel, spec: ExperimentSpec, train_end: pd.Timestamp) -> Strategy: ...

    def save(self, strategy: Strategy, path: Path) -> None: ...

    def load(self, path: Path) -> Strategy: ...


class TrendParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lookback: int = Field(
        200, ge=50, le=300, title="Lookback (days)", description="Days of prices in the moving average."
    )


class TrendTemplate:
    name = "trend"
    label = "Trend follower"
    description = "Holds a stock only while its price is above its moving average, otherwise stays in cash."
    params_model = TrendParams
    cost_units = 1
    _FILE = "trend.json"

    def fit(self, train: Panel, spec: ExperimentSpec, train_end: pd.Timestamp) -> Strategy:
        check_train_end(train, train_end)
        symbols = _investable(train)
        if not symbols:
            raise ValueError("the training window has no prices")
        lookback = TrendParams.model_validate(spec.params).lookback
        return TrendFilter({s: 1.0 / len(symbols) for s in symbols}, lookback, FREQ[spec.rebalance])

    def save(self, strategy: Strategy, path: Path) -> None:
        if not isinstance(strategy, TrendFilter):
            raise TypeError(f"expected a TrendFilter, got {type(strategy).__name__}")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        record = {"lookback": strategy.lookback_bars, "weights": strategy.weights, "freq": strategy.freq}
        (path / self._FILE).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")

    def load(self, path: Path) -> Strategy:
        record = json.loads((Path(path) / self._FILE).read_text())
        return TrendFilter(record["weights"], record["lookback"], record["freq"])


class PPOParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timesteps: int = Field(
        50_000, ge=10_000, le=100_000, title="Training steps", description="How long the agent trains."
    )
    window: int = Field(
        20, ge=10, le=60, title="Window (days)", description="Days of history the agent sees at each decision."
    )


def ppo_config(spec: ExperimentSpec):
    """The `PPOConfig` a spec asks for (imported lazily: it pulls in torch)."""
    from investiq.strategies.ppo import PPOConfig

    params = PPOParams.model_validate(spec.params)
    return PPOConfig(
        total_timesteps=params.timesteps,
        window=params.window,
        seed=spec.seed,
        costs=CostModel(commission_bps=spec.commission_bps, slippage_bps=spec.slippage_bps),
    )


class PPOTemplate:
    name = "ppo"
    label = "RL portfolio manager"
    description = "A reinforcement-learning agent that learns how to split the portfolio between stocks."
    params_model = PPOParams
    cost_units = 3

    def fit(self, train: Panel, spec: ExperimentSpec, train_end: pd.Timestamp) -> Strategy:
        from investiq.strategies.ppo import ppo_factory

        check_train_end(train, train_end)

        return ppo_factory(ppo_config(spec))(train)

    def save(self, strategy: Strategy, path: Path) -> None:
        strategy.save(Path(path))  # type: ignore[attr-defined]  # PPOStrategy

    def load(self, path: Path) -> Strategy:
        from investiq.strategies.ppo import PPOStrategy

        return PPOStrategy.load(Path(path))


class MomentumTemplate:
    name = "momentum_gbm"
    label = "Momentum learner"
    description = "A model learns which stocks tend to rise next month and holds the few it ranks highest."
    params_model = MomentumParams
    cost_units = 1

    def fit(self, train: Panel, spec: ExperimentSpec, train_end: pd.Timestamp) -> Strategy:
        end = check_train_end(train, train_end)
        close = train.fields["close"][traded_symbols(train, spec)]
        params = MomentumParams.model_validate(spec.params)
        return fit_momentum(close, end, params, seed=spec.seed, freq=FREQ[spec.rebalance])

    def save(self, strategy: Strategy, path: Path) -> None:
        if not isinstance(strategy, MomentumStrategy):
            raise TypeError(f"expected a MomentumStrategy, got {type(strategy).__name__}")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        strategy.save(path)

    def load(self, path: Path) -> Strategy:
        return MomentumStrategy.load(Path(path))


TEMPLATES: dict[str, Template] = {t.name: t for t in (TrendTemplate(), MomentumTemplate(), PPOTemplate())}
