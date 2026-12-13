"""Strategy protocol shared by rule-based baselines and, later, RL policies (task 2.4)."""

from __future__ import annotations

from typing import Protocol

import pandas as pd


class Strategy(Protocol):
    """Maps closes to target weights for `investiq.backtest.sim.simulate`."""

    name: str

    def target_weights(self, close: pd.DataFrame) -> pd.DataFrame:
        """Return weights with the same index and columns as `close`.

        Row t is decided at bar t's close and may only use `close` rows <= t: calling this on `close[:cut]`
        must give the same rows <= cut as calling it on the full frame. NaN means "keep the current position".
        Weights are non-negative and each row sums to <= 1.
        """
        ...
