import math

import numpy as np
import pytest

from investiq.backtest.honesty import (
    Verdict,
    Warning,
    deflated_sharpe,
    expected_max_sharpe,
    psr,
    psr_from_moments,
    sharpe_estimator_variance,
    sharpe_per_period,
    verdict,
)


def normal_returns(seed=0, n=500, mu=0.001, sigma=0.01):
    return np.random.default_rng(seed).normal(mu, sigma, n)


# ---------------------------------------------------------------- statistics


def test_sharpe_per_period_is_mean_over_sample_std():
    r = np.array([0.01, -0.02, 0.03, 0.0])
    assert sharpe_per_period(r) == pytest.approx(r.mean() / r.std(ddof=1))


def test_sharpe_per_period_undefined_cases_are_nan():
    assert math.isnan(sharpe_per_period([0.01]))
    assert math.isnan(sharpe_per_period([]))
    assert math.isnan(sharpe_per_period([0.01, 0.01, 0.01]))


def test_sharpe_estimator_variance_formula():
    r = normal_returns(1, 300)
    sr = sharpe_per_period(r)
    d = r - r.mean()
    m2, m3, m4 = (np.mean(d**k) for k in (2, 3, 4))
    g3, g4 = m3 / m2**1.5, m4 / m2**2
    expected = (1 - g3 * sr + (g4 - 1) / 4 * sr**2) / (len(r) - 1)
    assert sharpe_estimator_variance(r) == pytest.approx(expected, rel=1e-12)


def test_expected_max_sharpe_matches_monte_carlo():
    """(F: drop the second term of the formula and this goes red.)"""
    variance = 0.04
    for n_trials in (10, 100):
        rng = np.random.default_rng(42)
        draws = rng.normal(0.0, math.sqrt(variance), size=(20_000, n_trials)).max(axis=1)
        assert expected_max_sharpe(n_trials, variance) == pytest.approx(draws.mean(), rel=0.03)


def test_expected_max_sharpe_edges():
    assert expected_max_sharpe(1, 0.5) == 0.0
    assert expected_max_sharpe(5, 0.0) == 0.0
    with pytest.raises(ValueError):
        expected_max_sharpe(0, 0.1)
    with pytest.raises(ValueError):
        expected_max_sharpe(10, -0.1)


def test_deflated_sharpe_with_one_trial_is_psr_zero():
    r = normal_returns(3)
    assert deflated_sharpe(r, 1) == pytest.approx(psr(r, 0.0), rel=1e-12)


def test_deflated_sharpe_decreases_with_trials():
    r = normal_returns(3)
    values = [deflated_sharpe(r, n) for n in (1, 2, 10, 100)]
    assert values[0] > values[1] > values[2] > values[3]


def test_deflated_sharpe_uses_the_larger_variance():
    r = normal_returns(3)
    own = sharpe_estimator_variance(r)
    assert deflated_sharpe(r, 10, own / 4) == pytest.approx(deflated_sharpe(r, 10))
    assert deflated_sharpe(r, 10, own * 4) < deflated_sharpe(r, 10)


def test_psr_against_own_sharpe_is_one_half():
    r = normal_returns(5)
    assert psr(r, sharpe_per_period(r)) == 0.5


def test_psr_is_unbiased_on_zero_mean_noise():
    values = [psr(normal_returns(seed, 500, mu=0.0)) for seed in range(200)]
    assert 0.45 <= float(np.mean(values)) <= 0.55


def test_more_negative_skew_gives_lower_psr_at_equal_sharpe():
    sr, n = 0.1, 1000
    kurt = 5.0
    skews = (0.5, 0.0, -1.0, -3.0)
    values = [psr_from_moments(sr, 0.0, n, g3, kurt) for g3 in skews]
    assert values == sorted(values, reverse=True)
    assert len(set(values)) == len(values)


def test_negative_skew_lowers_psr_on_real_series():
    """Same mean and std, one series with a crash tail: lower PSR."""
    rng = np.random.default_rng(7)
    sym = rng.normal(0.001, 0.01, 1000)
    skewed = sym.copy()
    skewed[:5] = -0.06  # a few crashes, then re-centre to the same mean and std
    skewed = (skewed - skewed.mean()) / skewed.std(ddof=1) * sym.std(ddof=1) + sym.mean()
    assert sharpe_per_period(skewed) == pytest.approx(sharpe_per_period(sym))
    assert psr(skewed) < psr(sym)


def test_bailey_lopez_de_prado_2014_worked_example():
    """Numerical example, Bailey and Lopez de Prado (2014), "The Deflated Sharpe Ratio", Journal of Portfolio
    Management, p. 9-10: N=100, V[SR]=1/2 (annualised, 250 obs/year), T=1250, skew -3, kurtosis 10, annualised SR
    2.5. The paper gives SR0 = 0.1132 and DSR = 0.9004 (< 0.95); with N=46 DSR = 0.9505; with normal returns
    (skew 0, kurtosis 3) DSR = 0.9505 after N=88.
    """
    sr = 2.5 / math.sqrt(250)
    variance = 1 / (2 * 250)
    sr0 = expected_max_sharpe(100, variance)
    assert round(sr0, 4) == 0.1132
    assert round(psr_from_moments(sr, sr0, 1250, -3, 10), 4) == 0.9004
    assert round(psr_from_moments(sr, expected_max_sharpe(46, variance), 1250, -3, 10), 4) == 0.9505
    assert round(psr_from_moments(sr, expected_max_sharpe(88, variance), 1250, 0, 3), 4) == 0.9505


# ------------------------------------------------------------------- verdict


def m(total_return=0.0, max_drawdown=-0.1, turnover=5.0):
    return {"total_return": total_return, "max_drawdown": max_drawdown, "turnover": turnover}


def window(cand, index, buy_hold=0.0, rebalance=0.0, trend=0.0):
    return {
        "candidate": m(cand),
        "index_etf": m(index),
        "buy_hold": m(buy_hold),
        "rebalance": m(rebalance),
        "trend": m(trend),
    }


def quiet_chained(**cand):
    return {"candidate": m(**cand), "index_etf": m(max_drawdown=-0.2)}


FOUR = [window(0.1, 0.0)] * 4


def test_no_window_headline():
    v = verdict([], {}, tries=3, dsr=0.7)
    assert isinstance(v, Verdict)
    assert v.headline == "No test window: the period is too short to judge this bot."
    assert (v.beats_index_windows, v.beats_best_baseline_windows, v.n_windows) == (0, 0, 0)
    assert v.warnings == [Warning("few_windows", "Only 0 test windows: too few to trust the result.")]


def test_headline_counts_strictly_better_windows():
    windows = [
        window(0.10, 0.05, buy_hold=0.20, rebalance=0.01, trend=0.0),  # beats index, not best rule
        window(0.10, 0.10, buy_hold=0.0),  # tie with the index: not a win; beats every rule
        window(0.10, 0.20, trend=0.10),  # loses to the index; tie with best rule: not a win
        window(0.10, 0.0, rebalance=0.09),  # beats both
    ]
    v = verdict(windows, quiet_chained(), tries=1, dsr=0.9)
    assert v.n_windows == 4
    assert v.beats_index_windows == 2
    assert v.beats_best_baseline_windows == 2
    assert v.headline == (
        "Beats the index ETF after costs in 2 of 4 test windows. Beats the best simple rule in 2 of 4."
    )


def test_best_simple_rule_is_the_best_baseline_per_window():
    v = verdict([window(0.05, 0.0, buy_hold=0.04, rebalance=0.06, trend=0.01)] * 4, quiet_chained(), 1, 0.9)
    assert v.beats_best_baseline_windows == 0
    assert v.beats_index_windows == 4


def test_luck_sentences_and_boundaries():
    cases = [
        (0.95, "unlikely to be luck"),
        (0.9500001, "unlikely to be luck"),
        (0.9499999, "possibly luck"),
        (0.5, "possibly luck"),
        (0.4999999, "likely luck"),
        (0.0, "likely luck"),
        (1.0, "unlikely to be luck"),
    ]
    for dsr, reading in cases:
        v = verdict(FOUR, quiet_chained(), tries=7, dsr=dsr)
        assert v.luck_reading == reading, dsr
        assert v.luck_sentence == f"With 7 tries, a result this good is {reading}."


def test_luck_sentence_singular_and_plural():
    assert verdict(FOUR, quiet_chained(), 1, 0.96).luck_sentence == (
        "With 1 try, a result this good is unlikely to be luck."
    )
    assert verdict(FOUR, quiet_chained(), 2, 0.6).luck_sentence == "With 2 tries, a result this good is possibly luck."
    assert verdict(FOUR, quiet_chained(), 30, 0.1).luck_sentence == "With 30 tries, a result this good is likely luck."


def test_few_windows_boundary():
    three = verdict(FOUR[:3], quiet_chained(), 1, 0.9)
    assert three.warnings == [Warning("few_windows", "Only 3 test windows: too few to trust the result.")]
    assert verdict(FOUR, quiet_chained(), 1, 0.9).warnings == []


def test_high_turnover_boundary_and_sentence():
    assert verdict(FOUR, quiet_chained(turnover=20.0), 1, 0.9).warnings == []
    v = verdict(FOUR, quiet_chained(turnover=20.4), 1, 0.9)
    assert v.warnings == [
        Warning("high_turnover", "Trades a lot: the portfolio turns over 20 times a year, so costs matter.")
    ]
    v = verdict(FOUR, quiet_chained(turnover=37.6), 1, 0.9)
    assert v.warnings[0].text == "Trades a lot: the portfolio turns over 38 times a year, so costs matter."


def test_drawdown_worse_than_index_boundary_and_sentence():
    equal = {"candidate": m(max_drawdown=-0.2), "index_etf": m(max_drawdown=-0.2)}
    assert verdict(FOUR, equal, 1, 0.9).warnings == []
    shallower = {"candidate": m(max_drawdown=-0.1), "index_etf": m(max_drawdown=-0.2)}
    assert verdict(FOUR, shallower, 1, 0.9).warnings == []
    deeper = {"candidate": m(max_drawdown=-0.35), "index_etf": m(max_drawdown=-0.2)}
    assert verdict(FOUR, deeper, 1, 0.9).warnings == [
        Warning("drawdown_worse_than_index", "Its worst fall (35%) was deeper than the index ETF's (20%).")
    ]


def test_never_trades():
    assert verdict(FOUR, quiet_chained(turnover=0.0), 1, 0.9).warnings == [
        Warning("never_trades", "Never trades: it holds cash the whole time.")
    ]
    assert verdict(FOUR, quiet_chained(turnover=0.001), 1, 0.9).warnings == []


def test_all_warnings_in_order():
    chained = {"candidate": m(max_drawdown=-0.5, turnover=0.0), "index_etf": m(max_drawdown=-0.1)}
    v = verdict(FOUR[:2], chained, 1, 0.9)
    assert [w.code for w in v.warnings] == ["few_windows", "drawdown_worse_than_index", "never_trades"]
    chained = {"candidate": m(max_drawdown=-0.5, turnover=25.0), "index_etf": m(max_drawdown=-0.1)}
    v = verdict(FOUR[:2], chained, 1, 0.9)
    assert [w.code for w in v.warnings] == ["few_windows", "high_turnover", "drawdown_worse_than_index"]


def test_missing_strategies_raise_naming_them():
    with pytest.raises(ValueError, match="trend"):
        verdict([{k: v for k, v in window(0, 0).items() if k != "trend"}], quiet_chained(), 1, 0.9)
    with pytest.raises(ValueError, match="index_etf"):
        verdict(FOUR, {"candidate": m()}, 1, 0.9)
    with pytest.raises(ValueError, match="candidate"):
        verdict(FOUR, {"index_etf": m()}, 1, 0.9)


def test_custom_names():
    w = {"bot": m(0.2), "spy": m(0.1), "a": m(0.3)}
    c = {"bot": m(), "spy": m()}
    v = verdict([w], c, 1, 0.9, candidate="bot", index="spy", baselines=("a",))
    assert (v.beats_index_windows, v.beats_best_baseline_windows) == (1, 0)
