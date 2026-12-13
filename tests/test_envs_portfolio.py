"""PortfolioEnv must execute exactly like simulate()."""

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from investiq.backtest import CostModel, simulate
from investiq.envs import PortfolioEnv
from investiq.envs.portfolio_env import softmax_weights

COSTS = CostModel(commission_bps=10.0, slippage_bps=5.0, min_commission=0.5)
CASH = 10_000.0
WINDOW = 5


def make_prices(n=50, seed=1, late_start=None):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    cols = ["A", "B", "C"]
    close = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, 3)), axis=0)), index=idx, columns=cols)
    open_ = close.shift(1).fillna(close.iloc[0]) * np.exp(rng.normal(0, 0.005, (n, 3)))
    if late_start is not None:
        close.iloc[:late_start, 2] = np.nan
        open_.iloc[:late_start, 2] = np.nan
    return open_, close


def make_env(open_, close, **kw):
    return PortfolioEnv(open_, close, initial_cash=CASH, costs=COSTS, window=WINDOW, **kw)


def run_env(env, actions, start=0):
    env.reset(seed=0, start_index=start)
    rewards, infos = [], []
    for a in actions:
        _, r, terminated, truncated, info = env.step(a)
        rewards.append(r)
        infos.append(info)
    return rewards, infos


def test_check_env():
    open_, close = make_prices()
    check_env(make_env(open_, close), skip_render_check=True)


def test_softmax_weights_nonnegative_and_sum_to_one():
    rng = np.random.default_rng(3)
    for _ in range(20):
        avail = rng.random(3) > 0.4
        w = softmax_weights(rng.normal(0, 5, 4), avail)
        assert (w >= 0).all()
        assert w.sum() == pytest.approx(1.0, abs=1e-12)
        assert (w[:-1][~avail] == 0).all()


def test_matches_simulate():
    open_, close = make_prices()
    rng = np.random.default_rng(7)
    n = len(close)
    actions = rng.normal(0, 2, (n - 1, 4)).astype(np.float32)
    avail = close.notna().to_numpy()
    weights = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for t in range(n - 1):
        weights.iloc[t] = softmax_weights(actions[t], avail[t])[:-1]

    ref = simulate(open_, close, weights, CASH, COSTS)
    env = make_env(open_, close)
    _, infos = run_env(env, actions)

    equity = np.array([CASH] + [i["equity"] for i in infos])
    cash = np.array([CASH] + [i["cash"] for i in infos])
    np.testing.assert_allclose(equity, ref.equity.to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(cash, ref.cash.to_numpy(), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(env._state.shares, ref.positions.iloc[-1].to_numpy(), rtol=1e-9)

    trades = pd.DataFrame([tr for i in infos for tr in i["trades"]], columns=ref.trades.columns)
    assert len(ref.trades) > 10  # the fixture really trades
    assert (trades[["time", "symbol", "side"]] == ref.trades[["time", "symbol", "side"]]).all().all()
    for c in ["shares", "fill_price", "notional", "cost"]:
        np.testing.assert_allclose(trades[c].to_numpy(), ref.trades[c].to_numpy(), rtol=1e-9)


def test_reward_sums_to_log_equity_ratio():
    open_, close = make_prices()
    rng = np.random.default_rng(11)
    rewards, infos = run_env(make_env(open_, close), rng.normal(0, 2, (len(close) - 1, 4)))
    assert sum(rewards) == pytest.approx(np.log(infos[-1]["equity"] / CASH), rel=1e-9)


def test_episode_ends_at_last_row_and_start_index():
    open_, close = make_prices(n=12)
    env = make_env(open_, close)
    env.reset(start_index=8)
    flags = [env.step(np.zeros(4))[3] for _ in range(3)]
    assert flags == [False, False, True]
    with pytest.raises(RuntimeError):
        env.step(np.zeros(4))
    with pytest.raises(ValueError):
        env.reset(start_index=11)


def test_late_symbol_has_zero_weight_and_no_trades_before_it_trades():
    open_, close = make_prices(late_start=25)
    n = len(close)
    # strongly favour the late symbol C on every step
    actions = np.tile(np.array([0.0, 0.0, 10.0, 0.0]), (n - 1, 1))
    env = make_env(open_, close)
    _, infos = run_env(env, actions)
    first_c = close.index[25]
    c_trades = [tr for i in infos for tr in i["trades"] if tr["symbol"] == "C"]
    assert c_trades and min(tr["time"] for tr in c_trades) > first_c
    for step, info in enumerate(infos):  # info after step t -> now at row t+1
        if step + 1 < 25:
            assert info["weights"][2] == 0.0
    assert all(tr["time"] > first_c or tr["symbol"] != "C" for i in infos for tr in i["trades"])


def test_observation_has_no_lookahead():
    open_, close = make_prices()
    changed = close.copy()
    changed.iloc[30:] *= 2.0
    a, b = make_env(open_, close), make_env(open_, changed)
    obs_a, _ = a.reset(start_index=0)
    obs_b, _ = b.reset(start_index=0)
    for _ in range(29):  # rows 1..29 must not see rows >= 30
        obs_a = a.step(np.zeros(4))[0]
        obs_b = b.step(np.zeros(4))[0]
        np.testing.assert_array_equal(obs_a, obs_b)
