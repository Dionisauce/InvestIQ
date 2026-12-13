"""Momentum learner (task H1.5): gradient boosting that ranks stocks by their next-21-session return.

Features use closes <= t only. The model predicts the cross-sectional percentile rank of the forward 21-session
return; on each rebalance bar the strategy holds the `k` best-ranked stocks at 1/k each. Rebalance bars follow the
baselines: the first bar of each calendar period (`investiq.strategies.baselines._period_starts`).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import HistGradientBoostingRegressor

from investiq.features.indicators import _rsi
from investiq.strategies.baselines import _on_rows, _period_starts

HORIZON = 21  # sessions between the decision bar and the bar that fixes the label
FEATURES = [
    "ret_5", "ret_21", "ret_63", "ret_126", "ret_252",
    "vol_21", "vol_63", "rsi_14", "dist_ma50", "dist_ma200",
]  # fmt: skip


class MomentumParams(BaseModel):
    """Knobs of the momentum learner, with the ranges the UI offers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    k: int = Field(5, ge=3, le=15, title="Stocks held", description="How many stocks it holds at a time.")
    max_iter: int = Field(
        150, ge=50, le=300, title="Learning rounds", description="How many small decision trees it adds."
    )
    learning_rate: float = Field(
        0.05, ge=0.02, le=0.3, title="Learning speed", description="How strongly each new tree corrects the last."
    )
    max_depth: int = Field(
        3, ge=2, le=6, title="Tree depth", description="How many yes/no questions each tree may chain."
    )


def _stack(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide frames (date x symbol) -> one frame indexed by (date, symbol), one column per feature."""
    out = pd.concat({name: f.stack(future_stack=True) for name, f in frames.items()}, axis=1)
    out.index.names = ["date", "symbol"]
    return out


def make_features(close: pd.DataFrame) -> pd.DataFrame:
    """Features indexed by (date, symbol); row (t, s) only uses `close[s]` rows <= t."""
    daily = close.pct_change(fill_method=None)
    rsi = pd.DataFrame(
        {s: _rsi(close[s].dropna()).reindex(close.index) for s in close.columns}, index=close.index
    )  # per symbol on its own listed closes: a leading NaN would poison the recursive average
    frames = {f"ret_{n}": close / close.shift(n) - 1 for n in (5, 21, 63, 126, 252)}
    frames |= {f"vol_{n}": daily.rolling(n).std() for n in (21, 63)}
    frames["rsi_14"] = rsi
    frames |= {f"dist_ma{n}": close / close.rolling(n).mean() - 1 for n in (50, 200)}
    return _stack(frames)[FEATURES]


def make_labels(close: pd.DataFrame) -> pd.Series:
    """Percentile rank (0-1) across symbols of the forward return `close[t+HORIZON] / close[t] - 1`."""
    forward = close.shift(-HORIZON) / close - 1
    ranked = forward.rank(axis=1, pct=True)
    out = ranked.stack(future_stack=True)
    out.index.names = ["date", "symbol"]
    return out.rename("label")


def training_rows(close: pd.DataFrame, train_end: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """Complete (features, labels) rows whose label is fixed by data before `train_end`.

    Raises ValueError when `close` reaches `train_end` (test data was passed in). Rows later than
    `close.index[-1 - HORIZON]` are dropped: their label would need the bars at or after the test start.
    """
    end = pd.Timestamp(train_end)
    if close.index.tz is not None and end.tz is None:
        end = end.tz_localize(close.index.tz)
    if len(close) and close.index.max() >= end:
        raise ValueError(f"close reaches train_end ({close.index.max()} >= {end}); pass training data only")
    if len(close) <= HORIZON:
        return pd.DataFrame(columns=FEATURES), pd.Series(dtype=float, name="label")
    data = make_features(close).join(make_labels(close), how="inner")
    data = data[data.index.get_level_values("date") <= close.index[-1 - HORIZON]].dropna()
    return data[FEATURES], data["label"]


class MomentumStrategy:
    """Holds the `k` stocks the fitted model ranks highest on each rebalance bar (1/k each, rest cash).

    Pickles are only loaded from our own artefact store: never `load` a file from anywhere else.
    """

    name = "momentum_gbm"

    def __init__(self, model: HistGradientBoostingRegressor, params: MomentumParams, freq: str, symbols: list[str]):
        _period_starts(pd.DatetimeIndex([]), freq)  # validate freq early
        self.model = model
        self.params = params
        self.freq = freq
        self.symbols = list(symbols)

    def target_weights(self, close: pd.DataFrame) -> pd.DataFrame:
        rows = _period_starts(close.index, self.freq)
        weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        feats = make_features(close)
        feats = feats[feats.index.get_level_values("date").isin(close.index[rows])].dropna()
        feats = feats[close.stack(future_stack=True).reindex(feats.index).notna()]
        if len(feats):
            feats = feats.assign(score=self.model.predict(feats[FEATURES].to_numpy()))
            for date, day in feats.groupby(level="date", sort=False):
                order = np.argsort(-day["score"].to_numpy(), kind="stable")[: self.params.k]
                picked = day.index.get_level_values("symbol")[order]
                weights.loc[date, picked] = 1.0 / self.params.k
        return _on_rows(close, rows, weights)

    def save(self, path: str | Path) -> None:
        """Write the pickled model to `path` and a JSON sidecar `<path>.json` (params, freq, symbols, version)."""
        path = Path(path)
        path.write_bytes(pickle.dumps(self.model, protocol=5))
        meta = {
            "params": self.params.model_dump(),
            "freq": self.freq,
            "symbols": self.symbols,
            "sklearn_version": sklearn.__version__,
        }
        _sidecar(path).write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> MomentumStrategy:
        """Read a strategy written by `save`; raises if scikit-learn differs from the version that fitted it."""
        path = Path(path)
        meta = json.loads(_sidecar(path).read_text())
        if meta["sklearn_version"] != sklearn.__version__:
            raise ValueError(
                f"model was fitted with scikit-learn {meta['sklearn_version']}, installed is {sklearn.__version__}"
            )
        model = pickle.loads(path.read_bytes())  # noqa: S301  (our own artefact store only)
        return cls(model, MomentumParams(**meta["params"]), meta["freq"], meta["symbols"])


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".json")


def fit_momentum(
    train_close: pd.DataFrame,
    train_end: pd.Timestamp,
    params: MomentumParams | None = None,
    seed: int = 0,
    freq: str = "ME",
) -> MomentumStrategy:
    """Fit the ranking model on `train_close` (all dated before `train_end`)."""
    params = params or MomentumParams()
    x, y = training_rows(train_close, train_end)
    if x.empty:
        raise ValueError("no complete training rows: need more than 252 + 21 sessions of history")
    model = HistGradientBoostingRegressor(
        max_iter=params.max_iter,
        learning_rate=params.learning_rate,
        max_depth=params.max_depth,
        early_stopping=False,  # max_iter is a user-facing setting: it must mean exactly that many trees
        random_state=seed,
    )
    model.fit(x.to_numpy(), y.to_numpy())
    return MomentumStrategy(model, params, freq, list(train_close.columns))
