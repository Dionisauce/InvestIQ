import time

import numpy as np
import pandas as pd
import pytest

import investiq.strategies.momentum_gbm as mg
from investiq.features.indicators import _rsi
from investiq.strategies import Strategy
from investiq.strategies.momentum_gbm import (
    HORIZON,
    MomentumParams,
    MomentumStrategy,
    fit_momentum,
    make_features,
    make_labels,
    training_rows,
)

DRIFTERS = ["S0", "S1", "S2"]


def panel(n_symbols: int = 10, n_days: int = 900, drifters: int = 3, seed: int = 1) -> pd.DataFrame:
    """Random-walk closes; the first `drifters` symbols have a persistent positive drift."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-01", periods=n_days)
    drift = np.where(np.arange(n_symbols) < drifters, 0.003, 0.0)
    returns = rng.normal(0.0, 0.01, (n_days, n_symbols)) + drift
    return pd.DataFrame(100 * np.exp(returns.cumsum(axis=0)), index=index, columns=[f"S{i}" for i in range(n_symbols)])


@pytest.fixture(scope="module")
def close() -> pd.DataFrame:
    return panel()


@pytest.fixture(scope="module")
def split(close):
    half = len(close) // 2
    return close.iloc[:half], close.index[half]


@pytest.fixture(scope="module")
def strategy(split) -> MomentumStrategy:
    train, train_end = split
    return fit_momentum(train, train_end, MomentumParams(k=3, max_iter=60), seed=0)


def test_params_ranges_and_metadata():
    p = MomentumParams()
    assert (p.k, p.max_iter, p.learning_rate, p.max_depth) == (5, 150, 0.05, 3)
    for bad in ({"k": 2}, {"k": 16}, {"max_iter": 49}, {"learning_rate": 0.31}, {"max_depth": 7}, {"nope": 1}):
        with pytest.raises(ValueError):
            MomentumParams(**bad)
    with pytest.raises(ValueError):
        p.k = 4  # frozen
    for name, field in MomentumParams.model_fields.items():
        assert field.title and field.description, name


def test_features_are_causal_and_rsi_is_reused(close):
    feats = make_features(close)
    assert list(feats.columns) == mg.FEATURES
    assert feats.index.names == ["date", "symbol"]
    t = close.index[400]
    row = feats.loc[(t, "S4")]
    assert row["ret_5"] == pytest.approx(close.loc[t, "S4"] / close["S4"].iloc[395] - 1)
    assert row["dist_ma50"] == pytest.approx(close["S4"].iloc[351:401].pipe(lambda s: s.iloc[-1] / s.mean() - 1))
    assert row["rsi_14"] == pytest.approx(_rsi(close["S4"]).loc[t])
    cut = close.iloc[:401]
    pd.testing.assert_frame_equal(make_features(cut), feats[feats.index.get_level_values(0) <= t])


def test_labels_are_forward_return_ranks(close):
    labels = make_labels(close)
    t = close.index[100]
    fwd = close.iloc[100 + HORIZON] / close.iloc[100] - 1
    assert labels.loc[t].rank(pct=True).equals(fwd.rank(pct=True))
    assert labels.loc[t].between(0, 1).all()
    assert labels.loc[close.index[-1]].isna().all()


def test_training_rows_raise_when_data_reaches_train_end(close):
    with pytest.raises(ValueError, match="train_end"):
        training_rows(close.iloc[:500], close.index[499])
    with pytest.raises(ValueError, match="train_end"):
        training_rows(close.iloc[:500], close.index[300])
    x, y = training_rows(close.iloc[:500], close.index[500])
    assert len(x) == len(y) > 0


def test_training_rows_keep_nothing_after_the_label_horizon_cut(close):
    train = close.iloc[:500]
    x, y = training_rows(train, close.index[500])
    last = x.index.get_level_values("date").max()
    assert last <= train.index[-1 - HORIZON]
    assert y.index.equals(x.index) and not x.isna().any().any() and not y.isna().any()


@pytest.mark.parametrize("freq", ["ME", "W"])
def test_no_look_ahead(strategy, close, freq):
    strat = MomentumStrategy(strategy.model, strategy.params, freq, strategy.symbols)
    checked: Strategy = strat  # noqa: F841  (structural typing check)
    assert not leaks(strat, close)


def leaks(strat: MomentumStrategy, close: pd.DataFrame) -> bool:
    """True when `target_weights(close[:cut])` differs from the full call's rows <= cut for any cut."""
    full = strat.target_weights(close)
    starts = np.flatnonzero(full.notna().any(axis=1))[::3]
    for cut in [*starts[starts > 300], *(starts[starts > 300] + 1)]:  # on and just after rebalance bars
        part = strat.target_weights(close.iloc[: cut + 1])
        try:
            pd.testing.assert_frame_equal(part, full.iloc[: cut + 1])
        except AssertionError:
            return True
    return False


def test_leak_check_catches_a_future_feature(strategy, close, monkeypatch):
    original = mg.make_features

    def leaky(c: pd.DataFrame) -> pd.DataFrame:
        feats = original(c)
        peek = (c.shift(-1) / c - 1).stack(future_stack=True)  # tomorrow's return
        for col in ("ret_5", "ret_21", "ret_63"):
            feats[col] = 100 * peek.reindex(feats.index).fillna(0.0).to_numpy()
        return feats

    monkeypatch.setattr(mg, "make_features", leaky)
    assert leaks(strategy, close)


def test_weights_shape_and_rebalance_rows(strategy, close):
    w = strategy.target_weights(close)
    assert w.index.equals(close.index) and w.columns.equals(close.columns)
    on = w.notna().any(axis=1)
    assert on.sum() == close.index.to_period("M").nunique()
    rows = w[on]
    assert (rows >= 0).all().all() and (rows.sum(axis=1) <= 1 + 1e-9).all()
    late = rows.iloc[-5:]  # fully warmed up: exactly k holdings of 1/k
    assert ((late > 0).sum(axis=1) == 3).all() and np.allclose(late.sum(axis=1), 1.0)


def test_fewer_eligible_symbols_than_k_leave_cash(strategy, close):
    sparse = close.copy()
    sparse.iloc[:, 2:] = np.nan  # only two symbols have closes
    w = strategy.target_weights(sparse).iloc[-60:].dropna(how="all")
    assert (w > 0).sum(axis=1).eq(2).all() and np.allclose(w.sum(axis=1), 2 / 3)


def test_learns_the_drifting_stocks(strategy, close):
    w = strategy.target_weights(close)
    second_half = w.iloc[len(close) // 2 :].dropna(how="all")
    share = second_half[DRIFTERS].sum(axis=1).mean() / second_half.sum(axis=1).mean()
    assert share > 0.6  # chance level is 0.3


def test_deterministic_for_a_fixed_seed(split, strategy, close):
    train, train_end = split
    again = fit_momentum(train, train_end, MomentumParams(k=3, max_iter=60), seed=0)
    pd.testing.assert_frame_equal(strategy.target_weights(close), again.target_weights(close))


def test_save_load_round_trip(strategy, close, tmp_path):
    strategy.save(tmp_path / "m.pkl")
    loaded = MomentumStrategy.load(tmp_path / "m.pkl")
    assert (loaded.params, loaded.freq, loaded.symbols) == (strategy.params, strategy.freq, strategy.symbols)
    pd.testing.assert_frame_equal(strategy.target_weights(close), loaded.target_weights(close))


def test_load_refuses_a_different_scikit_learn_version(strategy, tmp_path, monkeypatch):
    strategy.save(tmp_path / "m.pkl")
    monkeypatch.setattr(mg.sklearn, "__version__", "0.0.1")
    with pytest.raises(ValueError, match="scikit-learn"):
        MomentumStrategy.load(tmp_path / "m.pkl")


def test_fit_time_on_30_symbols_x_500_sessions():
    big = panel(n_symbols=30, n_days=500, drifters=5, seed=2)
    start = time.perf_counter()
    fit_momentum(big.iloc[:-1], big.index[-1], MomentumParams())
    elapsed = time.perf_counter() - start
    print(f"fit 30x500: {elapsed:.2f}s")
    assert elapsed < 30
