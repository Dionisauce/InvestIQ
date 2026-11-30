import json
import math

import numpy as np
import pandas as pd
import pytest

from investiq.backtest.metrics import BARS_PER_YEAR, compute_metrics, drawdown_series
from investiq.backtest.report import write_report
from investiq.backtest.sim import CostModel, SimResult, simulate

_TRADE_COLUMNS = ["time", "symbol", "side", "shares", "fill_price", "notional", "cost"]


def make_result(equity, cash=None, trades=None) -> SimResult:
    index = pd.date_range("2024-01-01", periods=len(equity), freq="D")
    eq = pd.Series(equity, index=index, dtype=float)
    cash_s = pd.Series(equity if cash is None else cash, index=index, dtype=float)
    positions = pd.DataFrame({"AAA": np.zeros(len(index))}, index=index)
    return SimResult(eq, cash_s, positions, pd.DataFrame(trades or [], columns=_TRADE_COLUMNS))


def test_bars_per_year():
    assert BARS_PER_YEAR == {"1D": 252, "1H": 252 * 7}


def test_constant_equity_has_zero_vol_and_undefined_ratios():
    m = compute_metrics(make_result([100.0] * 6), bars_per_year=252)
    assert m["total_return"] == 0.0
    assert m["cagr"] == 0.0
    assert m["volatility"] == 0.0
    assert m["max_drawdown"] == 0.0
    assert m["drawdown_start"] is None and m["drawdown_trough"] is None and m["drawdown_recovery"] is None
    # undefined ratios are NaN (not 0)
    for key in ("sharpe", "sortino", "calmar"):
        assert math.isnan(m[key]), key
    assert m["trades"] == 0 and m["total_costs"] == 0.0 and m["turnover"] == 0.0


def test_geometric_series_has_exact_cagr():
    equity = [100.0 * 1.01**k for k in range(253)]  # 252 bars of +1%
    m = compute_metrics(make_result(equity), bars_per_year=252)
    assert m["cagr"] == pytest.approx(1.01**252 - 1, rel=1e-12)
    assert m["total_return"] == pytest.approx(1.01**252 - 1, rel=1e-12)
    assert m["volatility"] == pytest.approx(0.0, abs=1e-12)
    assert m["max_drawdown"] == 0.0
    # half a year of the same growth: (1.01^126)^(252/126) - 1 is the same annualised rate
    half = compute_metrics(make_result(equity[:127]), bars_per_year=252)
    assert half["cagr"] == pytest.approx(1.01**252 - 1, rel=1e-12)


def test_two_return_curve_hand_computed():
    # equity 100 -> 110 -> 99: r = +0.10, -0.10; bars_per_year = 4, risk-free 4% (0.01 per bar)
    m = compute_metrics(make_result([100.0, 110.0, 99.0]), bars_per_year=4, risk_free_rate=0.04)
    sd = math.sqrt(0.02)  # sample std of (+0.1, -0.1) = sqrt((0.01 + 0.01) / 1)
    assert m["total_return"] == pytest.approx(-0.01, rel=1e-12)
    assert m["cagr"] == pytest.approx(0.99**2 - 1, rel=1e-12)  # 2 bars at 4 bars/year = half a year
    assert m["volatility"] == pytest.approx(sd * 2, rel=1e-12)
    assert m["sharpe"] == pytest.approx((0.0 - 0.01) * 2 / sd, rel=1e-12)
    downside = math.sqrt((0.0**2 + (-0.10 - 0.01) ** 2) / 2)  # r - rf_bar = +0.09, -0.11
    assert m["sortino"] == pytest.approx((0.0 - 0.01) * 2 / downside, rel=1e-12)
    assert m["max_drawdown"] == pytest.approx(99 / 110 - 1, rel=1e-12)
    assert m["calmar"] == pytest.approx((0.99**2 - 1) / abs(99 / 110 - 1), rel=1e-12)
    assert m["drawdown_recovery"] is None


def test_max_drawdown_depth_and_dates():
    # peak 121 on Jan 3, trough 96.8 on Jan 4 (-20%), back to 121 on Jan 6; a later shallower dip does not count
    equity = [100.0, 110.0, 121.0, 96.8, 110.0, 121.0, 130.0, 125.0]
    m = compute_metrics(make_result(equity), bars_per_year=252)
    assert m["max_drawdown"] == pytest.approx(-0.2, rel=1e-12)
    assert m["drawdown_start"] == "2024-01-03T00:00:00"
    assert m["drawdown_trough"] == "2024-01-04T00:00:00"
    assert m["drawdown_recovery"] == "2024-01-06T00:00:00"
    dd = drawdown_series(make_result(equity).equity)
    assert dd.iloc[2] == 0.0
    assert dd.iloc[3] == pytest.approx(-0.2, rel=1e-12)
    assert dd.iloc[7] == pytest.approx(125 / 130 - 1, rel=1e-12)


def test_turnover_exposure_trades_and_costs_from_hand_built_frames():
    # 5 equity points = 4 bars; 4 bars/year -> exactly one year. Mean equity 100.
    trades = [
        {"time": pd.Timestamp("2024-01-02"), "symbol": "AAA", "side": "buy", "shares": 5.0,
         "fill_price": 10.0, "notional": 50.0, "cost": 0.1},
        {"time": pd.Timestamp("2024-01-04"), "symbol": "AAA", "side": "sell", "shares": 3.0,
         "fill_price": 10.0, "notional": 30.0, "cost": 0.2},
    ]  # fmt: skip
    cash = [100.0, 50.0, 50.0, 70.0, 70.0]  # invested fraction 0, .5, .5, .3, .3
    m = compute_metrics(make_result([100.0] * 5, cash=cash, trades=trades), bars_per_year=4)
    assert m["turnover"] == pytest.approx(80.0 / 100.0 / 1.0, rel=1e-12)
    assert m["exposure"] == pytest.approx((0 + 0.5 + 0.5 + 0.3 + 0.3) / 5, rel=1e-12)
    assert m["trades"] == 2
    assert m["total_costs"] == pytest.approx(0.3, rel=1e-12)
    # two years of bars halves the annualised turnover
    m2 = compute_metrics(make_result([100.0] * 5, cash=cash, trades=trades), bars_per_year=2)
    assert m2["turnover"] == pytest.approx(0.4, rel=1e-12)


def test_benchmark_metrics_hand_computed():
    result = make_result([100.0, 110.0, 99.0])
    bench = pd.Series([100.0, 105.0, 105.0], index=result.equity.index)  # b = +0.05, 0
    m = compute_metrics(result, bars_per_year=4, benchmark=bench)
    # active a = (+0.05, -0.10): mean -0.025, sample std sqrt(0.01125)
    te = math.sqrt(0.01125) * 2
    assert m["benchmark_cagr"] == pytest.approx(1.05**2 - 1, rel=1e-12)
    assert m["excess_cagr"] == pytest.approx((0.99**2 - 1) - (1.05**2 - 1), rel=1e-12)
    assert m["tracking_error"] == pytest.approx(te, rel=1e-12)
    assert m["information_ratio"] == pytest.approx(-0.025 * 4 / te, rel=1e-12)
    assert "excess_cagr" not in compute_metrics(result, bars_per_year=4)


def test_benchmark_must_cover_equity_index():
    result = make_result([100.0, 110.0, 99.0])
    with pytest.raises(ValueError, match="benchmark"):
        compute_metrics(result, 4, benchmark=pd.Series([100.0, 105.0], index=result.equity.index[:2]))


def test_needs_two_points():
    with pytest.raises(ValueError, match="at least 2"):
        compute_metrics(make_result([100.0]), 252)


def _fixture(n=60, seed=7):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-02", periods=n, freq="B")
    close = pd.DataFrame({"AAA": 100 * np.cumprod(1 + rng.normal(0, 0.01, n))}, index=index)
    open_ = close.shift(1).fillna(close.iloc[0]) * (1 + rng.normal(0, 0.003, (n, 1)))
    return open_, close


def test_end_to_end_buy_and_hold_cagr_matches_open_to_close_growth():
    open_, close = _fixture()
    weights = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    weights.iloc[0] = 1.0
    result = simulate(open_, close, weights, 10_000.0, CostModel(commission_bps=0.0, slippage_bps=0.0))
    m = compute_metrics(result, bars_per_year=252)
    # bought at open of bar 1, marked at the last close; equity[0] is the initial cash
    growth = close["AAA"].iloc[-1] / open_["AAA"].iloc[1]
    n = len(close) - 1
    assert m["cagr"] == pytest.approx(growth ** (252 / n) - 1, rel=1e-9)
    assert m["trades"] == 1
    assert m["total_costs"] == 0.0
    assert 0.0 < m["exposure"] < 1.0  # in cash on bar 0


def test_write_report_creates_four_files(tmp_path):
    open_, close = _fixture()
    weights = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    weights.iloc[0] = 1.0
    results = {"bh": simulate(open_, close, weights, 10_000.0), "cash": make_result([1.0] * 5)}
    metrics = {name: compute_metrics(r, 252, benchmark=r.equity) for name, r in results.items()}
    out = tmp_path / "nested" / "report"
    write_report(results, metrics, out)
    for name in ("metrics.json", "metrics.md", "equity.png", "drawdown.png"):
        assert (out / name).stat().st_size > 0, name
    assert (out / "equity.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    loaded = json.loads((out / "metrics.json").read_text())  # strict JSON: NaN stored as null
    assert loaded["cash"]["sharpe"] is None
    assert loaded["bh"]["trades"] == 1
    md = (out / "metrics.md").read_text().splitlines()
    assert len(md) == 2 + 2 and md[2].startswith("| bh |") and "Info ratio" in md[0]


def test_write_report_rejects_mismatched_names(tmp_path):
    with pytest.raises(ValueError, match="same strategy names"):
        write_report({"a": make_result([1.0, 2.0])}, {}, tmp_path)
