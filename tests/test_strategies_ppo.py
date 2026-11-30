"""PPO strategy: trained tiny on synthetic prices (CPU, a few hundred steps)."""

import numpy as np
import pandas as pd
import pytest

from investiq.backtest import CostModel, simulate
from investiq.backtest.walkforward import make_folds, run_walk_forward
from investiq.data.dataset import Panel
from investiq.envs import PortfolioEnv, make_observations
from investiq.strategies.ppo import PPOConfig, PPOStrategy, ppo_factory, train_ppo

COSTS = CostModel(commission_bps=10.0, slippage_bps=5.0, min_commission=0.5)
WINDOW = 5


def make_prices(n=300, seed=1, late_start=40):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, name="t")
    walk = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, 3)), axis=0))
    close = pd.DataFrame(walk, index=idx, columns=["A", "B", "C"])
    open_ = close.shift(1).fillna(close.iloc[0]) * np.exp(rng.normal(0, 0.005, (n, 3)))
    close.iloc[:late_start, 2] = np.nan  # C is listed late
    open_.iloc[:late_start, 2] = np.nan
    return open_, close


def tiny_config(**kw):
    args = dict(total_timesteps=128, window=WINDOW, n_steps=64, batch_size=32, costs=COSTS, seed=3)
    return PPOConfig(**{**args, **kw})


@pytest.fixture(scope="module")
def data():
    return make_prices()


@pytest.fixture(scope="module")
def strategy(data):
    return train_ppo(*data, tiny_config())


def test_target_weights_match_the_env_stepped_with_the_policy_actions(data, strategy):
    open_, close = data
    weights = strategy.target_weights(close)
    sim = simulate(open_, close, weights, initial_cash=10_000.0, costs=COSTS)

    obs = make_observations(close, WINDOW)
    env = PortfolioEnv(
        open_.iloc[WINDOW:], close.iloc[WINDOW:], observations=obs[WINDOW:], costs=COSTS, window=WINDOW,
        include_weights=False,
    )  # fmt: skip
    state, _ = env.reset(seed=0)
    equity = [env.initial_cash]
    truncated = False
    while not truncated:
        normed = strategy.normalizer.normalize_obs(state[None, :])
        action, _ = strategy.model.predict(normed, deterministic=True)
        state, _, _, truncated, info = env.step(action[0])
        equity.append(info["equity"])

    assert len(equity) == len(close) - WINDOW
    np.testing.assert_allclose(sim.equity.to_numpy()[WINDOW:], equity, rtol=1e-9, atol=0)
    assert not np.allclose(equity, env.initial_cash)  # the policy actually traded


def test_normaliser_is_frozen_and_inference_leaves_its_statistics_alone(data, strategy):
    assert strategy.normalizer.training is False
    assert strategy.normalizer.norm_reward is False
    mean, var, count = (strategy.normalizer.obs_rms.mean.copy(), strategy.normalizer.obs_rms.var.copy(),
                        strategy.normalizer.obs_rms.count)  # fmt: skip
    first = strategy.target_weights(data[1])
    second = strategy.target_weights(data[1])
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    np.testing.assert_array_equal(strategy.normalizer.obs_rms.mean, mean)
    np.testing.assert_array_equal(strategy.normalizer.obs_rms.var, var)
    assert strategy.normalizer.obs_rms.count == count
    assert count > 1  # statistics were learned during training


def test_same_seed_gives_identical_weights(data, strategy):
    again = train_ppo(*data, tiny_config())
    pd.testing.assert_frame_equal(strategy.target_weights(data[1]), again.target_weights(data[1]), check_exact=True)


def test_save_load_round_trip(tmp_path, data, strategy):
    strategy.save(tmp_path / "run")
    for name in ("model.zip", "vecnormalize.pkl", "ppo_config.json"):
        assert (tmp_path / "run" / name).is_file()
    loaded = PPOStrategy.load(tmp_path / "run")
    assert loaded.symbols == strategy.symbols and loaded.config == strategy.config
    assert loaded.normalizer.training is False
    pd.testing.assert_frame_equal(strategy.target_weights(data[1]), loaded.target_weights(data[1]), check_exact=True)


def test_rows_before_the_warm_up_are_nan_and_the_rest_are_not(data, strategy):
    weights = strategy.target_weights(data[1])
    assert weights.iloc[:WINDOW].isna().all().all()
    assert weights.iloc[WINDOW:].notna().all().all()


def test_no_look_ahead_cutting_the_data_leaves_earlier_rows_unchanged(data, strategy):
    close = data[1]
    full = strategy.target_weights(close)
    for cut in (WINDOW + 1, 41, 100, 187, 299):
        part = strategy.target_weights(close.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_exact=True)


def test_weights_are_long_only_sum_to_at_most_one_and_skip_unavailable_symbols(data, strategy):
    close = data[1]
    w = strategy.target_weights(close).iloc[WINDOW:]
    assert (w >= 0).all().all()
    assert (w.sum(axis=1) <= 1 + 1e-9).all()
    assert (w.loc[close["C"].isna().reindex(w.index, fill_value=False), "C"] == 0).all()
    assert close["C"].iloc[WINDOW:40].isna().all()  # the check above covered real rows


def test_wrong_columns_are_refused(data, strategy):
    with pytest.raises(ValueError, match="columns"):
        strategy.target_weights(data[1][["A", "B"]])


def test_too_little_data_to_train_is_refused(data):
    with pytest.raises(ValueError, match="at least"):
        train_ppo(data[0].iloc[:5], data[1].iloc[:5], tiny_config())


def test_walk_forward_with_ppo_gives_fold_metrics():
    n = 3 * 365
    idx = pd.date_range("2020-01-01", periods=n, freq="D", name="t")
    rng = np.random.default_rng(5)
    walk = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (n, 2)), axis=0))
    close = pd.DataFrame(walk, index=idx, columns=["A", "B"])
    open_ = close.shift(1).fillna(close.iloc[0])
    panel = Panel("1D", {"open": open_, "high": close, "low": close, "close": close, "volume": close * 0 + 1.0})
    folds = make_folds(idx, train_years=1, test_months=6, step_months=6)
    config = tiny_config(total_timesteps=256)

    result = run_walk_forward({"ppo": ppo_factory(config)}, panel, folds, COSTS, 10_000.0, 365.0)

    ppo_rows = result.table[result.table["strategy"] == "ppo"]
    assert len(folds) >= 2 and len(ppo_rows) == len(folds)
    assert np.isfinite(ppo_rows["total_return"]).all()
    assert (ppo_rows["bars"] > 100).all()
    assert "ppo" in result.stitched_metrics
