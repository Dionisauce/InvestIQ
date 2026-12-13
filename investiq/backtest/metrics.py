"""Performance metrics for a `SimResult` (task 2.2).

Pure functions: no I/O, no globals mutated, no printing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investiq.backtest.sim import SimResult

# Bars per year by bar size. Hourly = 7 session-aligned bars per regular session.
BARS_PER_YEAR = {"1D": 252, "1H": 252 * 7}

# Ratios whose denominator (a volatility, as a fraction) is below this are undefined (NaN),
# so float noise on a constant-growth curve never turns into a huge Sharpe.
_EPS = 1e-12


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Drawdown at each bar: equity / running peak of equity - 1 (0 at a new high, otherwise negative)."""
    return equity / equity.cummax() - 1.0


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > _EPS else float("nan")


def _cagr(first: float, last: float, n_returns: int, bars_per_year: float) -> float:
    return float((last / first) ** (bars_per_year / n_returns) - 1.0)


def _drawdown_dates(equity: pd.Series) -> tuple[float, str | None, str | None, str | None]:
    values = equity.to_numpy(dtype=float)
    peak = np.maximum.accumulate(values)
    dd = values / peak - 1.0
    trough = int(np.argmin(dd))  # first bar of the deepest drawdown
    if dd[trough] >= 0.0:
        return 0.0, None, None, None
    peak_level = peak[trough]
    start = int(np.flatnonzero(values[: trough + 1] == peak_level)[-1])  # last bar at the peak
    after = np.flatnonzero(values[trough:] >= peak_level)
    recovery = equity.index[trough + int(after[0])].isoformat() if len(after) else None
    return float(dd[trough]), equity.index[start].isoformat(), equity.index[trough].isoformat(), recovery


def compute_metrics(
    result: SimResult,
    bars_per_year: float,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = 0.0,
) -> dict:
    """Summarise a simulation. All rates are fractions (0.05 = 5%), dates are ISO-8601 strings.

    Notation: E_0..E_n is the equity curve (n >= 1 bar returns), r_t = E_t / E_{t-1} - 1,
    B = `bars_per_year`, rf_bar = `risk_free_rate` / B, std = sample std (ddof=1).

    - total_return = E_n / E_0 - 1
    - cagr = (E_n / E_0) ** (B / n) - 1
    - volatility = std(r) * sqrt(B)
    - sharpe = (mean(r) - rf_bar) / std(r) * sqrt(B)
    - sortino = (mean(r) - rf_bar) / DD * sqrt(B), DD = sqrt(mean(min(r - rf_bar, 0) ** 2)) over all n returns
    - drawdown_t = E_t / max(E_0..E_t) - 1; max_drawdown is its minimum (<= 0).
      drawdown_start = last bar at the peak before the trough, drawdown_trough = first bar of the minimum,
      drawdown_recovery = first later bar with E >= that peak (None if never). All None when max_drawdown is 0.
    - calmar = cagr / |max_drawdown|
    - turnover = (sum of trade notional, buys + sells) / mean(E) / (n / B), i.e. annual traded notional per
      unit of mean equity. A full round trip (buy then sell everything) counts 2.
    - exposure = mean over all bars of (E_t - cash_t) / E_t, the net invested fraction
    - trades = number of fills; total_costs = sum of trades.cost (slippage + commission, in currency)

    With a `benchmark` (a price or equity level series; it must cover the equity index), with b_t its bar returns
    and a_t = r_t - b_t:

    - excess_cagr = cagr - benchmark_cagr
    - tracking_error = std(a) * sqrt(B)
    - information_ratio = mean(a) * B / tracking_error

    Ratios with a zero denominator (constant equity: Sharpe, Sortino, Calmar, information ratio, ...) are NaN,
    not 0: they are undefined, and 0 would read as "no edge". `report.write_report` stores NaN as null.
    """
    equity = result.equity.astype(float)
    if len(equity) < 2:
        raise ValueError("need at least 2 equity points to compute metrics")
    if (equity <= 0).any() or equity.isna().any():
        raise ValueError("equity must be positive and finite")

    n = len(equity) - 1
    returns = equity.pct_change().iloc[1:]
    rf_bar = risk_free_rate / bars_per_year
    excess = returns - rf_bar
    sqrt_b = float(np.sqrt(bars_per_year))

    first, last = float(equity.iloc[0]), float(equity.iloc[-1])
    cagr = _cagr(first, last, n, bars_per_year)
    std = float(returns.std(ddof=1))  # NaN with a single return, which makes the dependent ratios NaN
    downside = float(np.sqrt(np.mean(np.minimum(excess.to_numpy(), 0.0) ** 2)))
    max_dd, dd_start, dd_trough, dd_recovery = _drawdown_dates(equity)

    trades = result.trades
    years = n / bars_per_year
    out = {
        "start": equity.index[0].isoformat(),
        "end": equity.index[-1].isoformat(),
        "bars": n,
        "total_return": last / first - 1.0,
        "cagr": cagr,
        "volatility": std * sqrt_b,
        "sharpe": _ratio(float(excess.mean()) * sqrt_b, std),
        "sortino": _ratio(float(excess.mean()) * sqrt_b, downside),
        "max_drawdown": max_dd,
        "drawdown_start": dd_start,
        "drawdown_trough": dd_trough,
        "drawdown_recovery": dd_recovery,
        "calmar": _ratio(cagr, abs(max_dd)),
        "turnover": float(trades["notional"].sum() / equity.mean() / years),
        "exposure": float(((equity - result.cash) / equity).mean()),
        "trades": int(len(trades)),
        "total_costs": float(trades["cost"].sum()),
    }
    if benchmark is not None:
        bench = benchmark.reindex(equity.index).astype(float)
        if bench.isna().any() or (bench <= 0).any():
            raise ValueError("benchmark must be positive and cover every equity timestamp")
        active = returns - bench.pct_change().iloc[1:]
        te = float(active.std(ddof=1)) * sqrt_b
        out["benchmark_cagr"] = _cagr(float(bench.iloc[0]), float(bench.iloc[-1]), n, bars_per_year)
        out["excess_cagr"] = cagr - out["benchmark_cagr"]
        out["tracking_error"] = te
        out["information_ratio"] = _ratio(float(active.mean()) * bars_per_year, te)
    return out
