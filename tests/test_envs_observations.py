"""Observation builder: shape, NaN handling and the no-look-ahead guarantee."""

import numpy as np
import pandas as pd

from investiq.envs.observations import make_observations, n_features

WINDOW = 5


def make_close(n=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 3)), axis=0)), index=idx, columns=["A", "B", "C"]
    )
    close.loc[idx[:20], "C"] = np.nan  # symbol that starts late
    return close


def test_shape_and_finite():
    close = make_close()
    obs = make_observations(close, WINDOW)
    assert obs.shape == (60, 3, n_features(WINDOW))
    assert np.isfinite(obs).all()


def test_values_and_availability_flag():
    close = make_close()
    obs = make_observations(close, WINDOW)
    t = 30
    expected = np.log(close["A"].iloc[t - WINDOW + 1 : t + 1].to_numpy() / close["A"].iloc[t - WINDOW : t].to_numpy())
    np.testing.assert_allclose(obs[t, 0, :WINDOW], expected, rtol=1e-12)
    np.testing.assert_allclose(obs[t, 0, WINDOW], np.std(expected, ddof=1), rtol=1e-12)
    assert obs[t, 0, -1] == 1.0
    assert (obs[:20, 2, :] == 0).all()  # late symbol: all zeros, availability 0
    assert (obs[20:, 2, -1] == 1.0).all()


def test_observations_do_not_depend_on_future_rows():
    close = make_close()
    full = make_observations(close, WINDOW)
    for cut in range(10, 60, 5):
        np.testing.assert_array_equal(make_observations(close.iloc[:cut], WINDOW)[:cut], full[:cut])


def test_changing_future_prices_leaves_past_unchanged():
    close = make_close()
    base = make_observations(close, WINDOW)
    changed = close.copy()
    changed.iloc[40:] *= 3.0
    np.testing.assert_array_equal(make_observations(changed, WINDOW)[:40], base[:40])
