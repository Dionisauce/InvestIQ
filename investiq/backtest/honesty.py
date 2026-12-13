"""Honesty metrics and the plain-language verdict (H1.3).

Probabilistic Sharpe ratio (Bailey and Lopez de Prado, 2012), expected maximum Sharpe over N trials and the
deflated Sharpe ratio (Bailey and Lopez de Prado, 2014). Pure functions on a 1-D array of per-period simple
returns. Every Sharpe ratio here is per period (e.g. daily), never annualised, so the formulas stay consistent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_NORMAL = NormalDist()
EULER_MASCHERONI = 0.5772156649


def sharpe_per_period(r) -> float:
    """mean / std (ddof=1) of per-period returns. NaN with fewer than 2 returns or a zero std."""
    x = np.asarray(r, dtype=float)
    if x.size < 2:
        return float("nan")
    std = float(x.std(ddof=1))
    if std == 0.0 or not math.isfinite(std):
        return float("nan")
    return float(x.mean()) / std


def _skew_kurtosis(x: np.ndarray) -> tuple[float, float]:
    """Skew m3 / m2**1.5 and kurtosis m4 / m2**2 (NOT excess: a normal has 3); m_k = k-th central moment / T."""
    d = x - x.mean()
    m2 = float(np.mean(d**2))
    return float(np.mean(d**3)) / m2**1.5, float(np.mean(d**4)) / m2**2


def _sharpe_variance_term(x: np.ndarray, sr: float) -> float:
    g3, g4 = _skew_kurtosis(x)
    return 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2


def sharpe_estimator_variance(r) -> float:
    """Variance of the Sharpe estimate: (1 - g3*SR + (g4 - 1)/4 * SR**2) / (T - 1). NaN if the Sharpe is undefined."""
    x = np.asarray(r, dtype=float)
    sr = sharpe_per_period(x)
    if math.isnan(sr):
        return float("nan")
    return _sharpe_variance_term(x, sr) / (x.size - 1)


def psr_from_moments(sr: float, sr_benchmark: float, n_obs: int, g3: float, g4: float) -> float:
    """PSR from a per-period Sharpe `sr`, `n_obs` returns, skew `g3` and (non-excess) kurtosis `g4`."""
    term = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2
    if term <= 0.0:
        return float("nan")
    return _NORMAL.cdf((sr - sr_benchmark) * math.sqrt(n_obs - 1) / math.sqrt(term))


def psr(r, sr_benchmark: float = 0.0) -> float:
    """Probability that the true Sharpe exceeds `sr_benchmark`, given skew and kurtosis of the sample."""
    x = np.asarray(r, dtype=float)
    sr = sharpe_per_period(x)
    if math.isnan(sr):
        return float("nan")
    g3, g4 = _skew_kurtosis(x)
    return psr_from_moments(sr, sr_benchmark, x.size, g3, g4)


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum Sharpe of `n_trials` independent trials with zero true Sharpe and the given variance."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be at least 1, got {n_trials}")
    if sharpe_variance < 0:
        raise ValueError(f"sharpe_variance must not be negative, got {sharpe_variance}")
    if n_trials == 1:
        return 0.0
    g = EULER_MASCHERONI
    return math.sqrt(sharpe_variance) * (
        (1.0 - g) * _NORMAL.inv_cdf(1.0 - 1.0 / n_trials) + g * _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    )


def deflated_sharpe(r, n_trials: int, sharpe_variance: float | None = None) -> float:
    """PSR against the Sharpe that `n_trials` tries would reach by luck alone."""
    variance = max(sharpe_variance or 0.0, sharpe_estimator_variance(r))
    if math.isnan(variance):
        return float("nan")
    return psr(r, expected_max_sharpe(n_trials, variance))


@dataclass(frozen=True)
class Warning:
    code: str
    text: str


@dataclass(frozen=True)
class Verdict:
    headline: str
    beats_index_windows: int
    beats_best_baseline_windows: int
    n_windows: int
    luck_reading: str
    luck_sentence: str
    warnings: list[Warning]


def _luck_reading(dsr: float) -> str:
    if dsr >= 0.95:
        return "unlikely to be luck"
    if dsr >= 0.5:
        return "possibly luck"
    return "likely luck"


def _require(results: dict[str, dict], names: list[str], where: str) -> None:
    missing = [n for n in names if n not in results]
    if missing:
        raise ValueError(f"missing strategies in {where}: {', '.join(missing)}")


def verdict(
    windows: list[dict[str, dict]],
    chained: dict[str, dict],
    tries: int,
    dsr: float,
    candidate: str = "candidate",
    index: str = "index_etf",
    baselines: tuple[str, ...] = ("buy_hold", "rebalance", "trend"),
) -> Verdict:
    """Plain-language verdict from per-window and chained `compute_metrics` dicts.

    Uses the keys `total_return`, `max_drawdown` and `turnover`. "Beats" = strictly higher total return in that window.
    """
    n = len(windows)
    for i, window in enumerate(windows):
        _require(window, [candidate, index, *baselines], f"window {i}")
    if n:
        _require(chained, [candidate, index], "chained")

    beats_index = beats_baseline = 0
    for window in windows:
        ret = window[candidate]["total_return"]
        beats_index += ret > window[index]["total_return"]
        beats_baseline += ret > max(window[b]["total_return"] for b in baselines)

    if n == 0:
        headline = "No test window: the period is too short to judge this bot."
    else:
        headline = (
            f"Beats the index ETF after costs in {beats_index} of {n} test windows. "
            f"Beats the best simple rule in {beats_baseline} of {n}."
        )

    reading = _luck_reading(dsr)
    luck_sentence = f"With {tries} {'try' if tries == 1 else 'tries'}, a result this good is {reading}."

    warnings: list[Warning] = []
    if n < 4:
        warnings.append(Warning("few_windows", f"Only {n} test windows: too few to trust the result."))
    if n:  # chained results exist only when there is at least one test window
        cand, idx = chained[candidate], chained[index]
        if cand["turnover"] > 20:
            warnings.append(
                Warning(
                    "high_turnover",
                    f"Trades a lot: the portfolio turns over {cand['turnover']:.0f} times a year, so costs matter.",
                )
            )
        if cand["max_drawdown"] < idx["max_drawdown"]:  # drawdowns are <= 0, so smaller = deeper
            warnings.append(
                Warning(
                    "drawdown_worse_than_index",
                    f"Its worst fall ({abs(cand['max_drawdown']):.0%}) was deeper than the index ETF's "
                    f"({abs(idx['max_drawdown']):.0%}).",
                )
            )
        if cand["turnover"] == 0:
            warnings.append(Warning("never_trades", "Never trades: it holds cash the whole time."))

    return Verdict(headline, int(beats_index), int(beats_baseline), n, reading, luck_sentence, warnings)
