"""Strategy templates: what a user can pick in an ExperimentSpec, and how each one is fitted, saved and loaded.

Registering a template is one line in `TEMPLATES`. `max_weight` and DJIA membership are not applied here: the
engine applies them around the strategy a template returns.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict, Field

from investiq.backtest.sim import CostModel
from investiq.backtest.walkforward import _investable
from investiq.data.dataset import Panel
from investiq.strategies.base import Strategy
from investiq.strategies.baselines import TrendFilter

if TYPE_CHECKING:
    from investiq.experiments.spec import ExperimentSpec

# TrendFilter freq by spec.rebalance: pandas period aliases that `baselines._period_starts` supports.
FREQ = {"monthly": "ME", "weekly": "W"}


class Template(Protocol):
    name: str
    label: str  # shown to the user, e.g. "Trend follower"
    description: str  # one plain sentence
    params_model: type[BaseModel]
    cost_units: int  # quota weight of one run

    def fit(self, train: Panel, spec: ExperimentSpec) -> Strategy: ...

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

    def fit(self, train: Panel, spec: ExperimentSpec) -> Strategy:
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

    def fit(self, train: Panel, spec: ExperimentSpec) -> Strategy:
        from investiq.strategies.ppo import ppo_factory

        return ppo_factory(ppo_config(spec))(train)

    def save(self, strategy: Strategy, path: Path) -> None:
        strategy.save(Path(path))  # type: ignore[attr-defined]  # PPOStrategy

    def load(self, path: Path) -> Strategy:
        from investiq.strategies.ppo import PPOStrategy

        return PPOStrategy.load(Path(path))


# "momentum_gbm" is a valid ExperimentSpec template name that is registered here once its template exists.
TEMPLATES: dict[str, Template] = {t.name: t for t in (TrendTemplate(), PPOTemplate())}
