"""Close-only observations for the RL portfolio environment (task 2.5).

Row t of the output depends only on `close` rows <= t. No scaling is fitted on data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def n_features(window: int) -> int:
    """Per symbol: `window` log returns, rolling volatility, availability flag."""
    return window + 2


def make_observations(close: pd.DataFrame, window: int = 20) -> np.ndarray:
    """Return an array of shape (n_bars, n_symbols, window + 2), float64.

    Features per symbol at row t, in order:
      - log returns of rows t-window+1 .. t (oldest first),
      - standard deviation of those returns (needs >= 2 valid returns),
      - 1.0 if close[t] exists, else 0.0.
    NaN (symbol not trading yet, warm-up) becomes 0.
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    if not isinstance(close, pd.DataFrame):
        raise ValueError("close must be a DataFrame")
    returns = np.log(close.astype(float)).diff()
    lags = [returns.shift(window - 1 - k).to_numpy() for k in range(window)]
    vol = returns.rolling(window, min_periods=2).std().to_numpy()
    available = close.notna().to_numpy(dtype=float)
    out = np.stack([*lags, vol, available], axis=-1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
