import numpy as np
import pandas as pd
import pytest

from investiq.data.dataset import Panel
from investiq.experiments.spec import ExperimentSpec
from investiq.experiments.templates import FREQ, TEMPLATES, PPOParams, TrendParams, ppo_config
from investiq.strategies.baselines import TrendFilter, _period_starts


END = pd.Timestamp("2030-01-01", tz="UTC")  # after every synthetic bar


def synthetic_panel(days: int = 400, symbols=("AAA", "BBB", "CCC")) -> Panel:
    index = pd.bdate_range("2020-01-01", periods=days, tz="UTC", name="t")
    rng = np.random.default_rng(3)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, (days, len(symbols))), axis=0)),
        index=index,
        columns=list(symbols),
    )
    return Panel("1D", {"open": close.shift(1).bfill(), "close": close})


def test_registry_has_trend_momentum_and_ppo():
    assert set(TEMPLATES) == {"trend", "momentum_gbm", "ppo"}
    assert (TEMPLATES["trend"].cost_units, TEMPLATES["momentum_gbm"].cost_units, TEMPLATES["ppo"].cost_units) == (
        1,
        1,
        3,
    )
    for name, template in TEMPLATES.items():
        assert template.name == name and template.label and template.description


def test_frequencies_are_supported_by_the_engine():
    for freq in FREQ.values():
        _period_starts(pd.DatetimeIndex([]), freq)  # raises on an alias the engine does not know
    index = pd.bdate_range("2021-01-04", periods=15)
    assert _period_starts(index, FREQ["weekly"]).sum() == 3  # weeks of Jan 4, 11, 18
    assert _period_starts(index, FREQ["monthly"]).sum() == 1


@pytest.mark.parametrize("rebalance", ["weekly", "monthly"])
def test_trend_fit_is_causal(rebalance):
    panel = synthetic_panel()
    spec = ExperimentSpec(template="trend", rebalance=rebalance, params={"lookback": 60})
    strategy = TEMPLATES["trend"].fit(panel, spec, END)
    assert isinstance(strategy, TrendFilter)
    assert strategy.lookback_bars == 60 and strategy.freq == FREQ[rebalance]
    assert strategy.weights == pytest.approx({s: 1 / 3 for s in panel.symbols})
    close = panel.fields["close"]
    full = strategy.target_weights(close)
    assert full.notna().any().any()
    # Weights only change on rebalance rows, so each cut ends ON a rebalance row (after warm-up): a peek at the
    # next bar would change that last row. Arbitrary cuts alone can miss a leak (non-rebalance rows are NaN).
    rebalance_rows = np.flatnonzero(_period_starts(close.index, strategy.freq))
    cuts = [int(r) + 1 for r in rebalance_rows if r >= 60][:8]
    assert len(cuts) >= 3
    for cut in (*cuts, 80, 150, 301):
        pd.testing.assert_frame_equal(strategy.target_weights(close.iloc[:cut]), full.iloc[:cut])


def test_trend_fit_skips_symbols_without_training_prices():
    panel = synthetic_panel()
    panel.fields["close"]["CCC"] = np.nan
    strategy = TEMPLATES["trend"].fit(panel, ExperimentSpec(template="trend"), END)
    assert strategy.weights == pytest.approx({"AAA": 0.5, "BBB": 0.5})


def test_trend_fit_refuses_an_empty_training_window():
    panel = synthetic_panel()
    panel.fields["close"][:] = np.nan
    with pytest.raises(ValueError, match="no prices"):
        TEMPLATES["trend"].fit(panel, ExperimentSpec(template="trend"), END)


def test_trend_save_load_round_trip(tmp_path):
    template = TEMPLATES["trend"]
    strategy = template.fit(synthetic_panel(), ExperimentSpec(template="trend", rebalance="weekly"), END)
    template.save(strategy, tmp_path / "m")
    loaded = template.load(tmp_path / "m")
    assert (loaded.weights, loaded.lookback_bars, loaded.freq) == (strategy.weights, 200, "W")
    close = synthetic_panel().fields["close"]
    pd.testing.assert_frame_equal(loaded.target_weights(close), strategy.target_weights(close))


def test_param_models_bounds():
    assert TrendParams().lookback == 200 and PPOParams().timesteps == 50_000 and PPOParams().window == 20
    for bad in ({"lookback": 49}, {"lookback": 301}):
        with pytest.raises(ValueError):
            TrendParams(**bad)
    for bad in ({"timesteps": 9_999}, {"timesteps": 100_001}, {"window": 9}, {"window": 61}):
        with pytest.raises(ValueError):
            PPOParams(**bad)


def test_ppo_config_comes_from_the_spec():
    pytest.importorskip("stable_baselines3")
    spec = ExperimentSpec(
        template="ppo", params={"timesteps": 12_000, "window": 30}, seed=7, slippage_bps=9, commission_bps=1.5
    )
    config = ppo_config(spec)
    assert (config.total_timesteps, config.window, config.seed) == (12_000, 30, 7)
    assert (config.costs.slippage_bps, config.costs.commission_bps) == (9, 1.5)
