"""Formula tests: independent plain-loop references and hand-computed known answers."""

import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from investiq.features.build_features import add_indicators
from investiq.features.indicators import _adx, _macd, _rsi

NAN = float("nan")
TOL = 1e-6


# --- reference implementations: plain Python loops, no pandas ---------------------------------------------


def ref_rsi(close, n=14):
    """Wilder RSI via smoothed sums U, D: RSI = 100 * U / (U + D)."""
    out = [NAN] * len(close)
    ups = [max(close[i] - close[i - 1], 0.0) for i in range(1, len(close))]
    downs = [max(close[i - 1] - close[i], 0.0) for i in range(1, len(close))]
    if len(close) <= n:
        return out
    up, down = sum(ups[:n]), sum(downs[:n])  # n changes -> row n
    for row in range(n, len(close)):
        if row > n:
            up = up - up / n + ups[row - 1]
            down = down - down / n + downs[row - 1]
        out[row] = 50.0 if up + down == 0 else 100.0 * up / (up + down)
    return out


def ref_macd(close, fast=12, slow=26, sig=9):
    """EMA_t = a * x_t + (1 - a) * EMA_{t-1}, a = 2 / (span + 1), seeded with the first value."""

    def ema(values, span):
        a = 2.0 / (span + 1)
        res = [values[0]]
        for v in values[1:]:
            res.append(a * v + (1 - a) * res[-1])
        return res

    ef, es = ema(close, fast), ema(close, slow)
    line = [ef[i] - es[i] if i >= slow - 1 else NAN for i in range(len(close))]
    first = slow - 1
    sg = ema(line[first:], sig)
    signal = [NAN] * first + [v if i >= sig - 1 else NAN for i, v in enumerate(sg)]
    hist = [line[i] - signal[i] for i in range(len(close))]
    return line, signal, hist


def ref_adx(high, low, close, n=14):
    """Wilder ADX with averaged TR/DM: avg_t = (avg_{t-1} * (n - 1) + x_t) / n."""
    size = len(close)
    tr, pdm, mdm = [], [], []
    for i in range(1, size):
        tr.append(max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1])))
        up, down = high[i] - high[i - 1], low[i - 1] - low[i]
        pdm.append(up if up > down and up > 0 else 0.0)
        mdm.append(down if down > up and down > 0 else 0.0)
    plus_di, minus_di, dx = [NAN] * size, [NAN] * size, [NAN] * size
    atr, apdm, amdm = sum(tr[:n]) / n, sum(pdm[:n]) / n, sum(mdm[:n]) / n
    for row in range(n, size):
        if row > n:
            atr = (atr * (n - 1) + tr[row - 1]) / n
            apdm = (apdm * (n - 1) + pdm[row - 1]) / n
            amdm = (amdm * (n - 1) + mdm[row - 1]) / n
        plus_di[row] = 100 * apdm / atr if atr else 0.0
        minus_di[row] = 100 * amdm / atr if atr else 0.0
        total = plus_di[row] + minus_di[row]
        dx[row] = 100 * abs(plus_di[row] - minus_di[row]) / total if total else 0.0
    adx = [NAN] * size
    if size >= 2 * n:
        adx[2 * n - 1] = sum(dx[n : 2 * n]) / n
        for row in range(2 * n, size):
            adx[row] = (adx[row - 1] * (n - 1) + dx[row]) / n
    return adx, plus_di, minus_di


# --- fixtures ----------------------------------------------------------------------------------------------


def random_walk(n=400, seed=11):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0.1, 1.0, n)
    low = close - rng.uniform(0.1, 1.0, n)
    return close, high, low


def assert_close(actual, expected, label):
    actual = list(actual)
    assert len(actual) == len(expected)
    for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
        if math.isnan(e):
            assert math.isnan(a), f"{label}[{i}]: expected NaN, got {a}"
        else:
            assert a == pytest.approx(e, abs=TOL), f"{label}[{i}]: {a} != {e}"


# --- reference comparison ----------------------------------------------------------------------------------


def test_rsi_matches_reference():
    close, _, _ = random_walk()
    assert_close(_rsi(pd.Series(close)), ref_rsi(list(close)), "RSI")


def test_macd_matches_reference():
    close, _, _ = random_walk()
    line, signal, hist = ref_macd(list(close))
    out = _macd(pd.Series(close))
    assert_close(out["MACD_line"], line, "MACD_line")
    assert_close(out["signal_line"], signal, "signal_line")
    assert_close(out["MACD_histogram"], hist, "MACD_histogram")


def test_adx_matches_reference():
    close, high, low = random_walk()
    adx, plus_di, minus_di = ref_adx(list(high), list(low), list(close))
    out = _adx(pd.Series(high), pd.Series(low), pd.Series(close))
    assert_close(out["ADX"], adx, "ADX")
    assert_close(out["plus_di"], plus_di, "plus_di")
    assert_close(out["minus_di"], minus_di, "minus_di")


def test_add_indicators_hours_match_reference():
    close, high, low = random_walk()
    t = pd.date_range("2024-03-01", periods=len(close), freq="h", tz="UTC")
    out = add_indicators(pd.DataFrame({"t": t, "c": close, "h": high, "l": low}))
    adx, plus_di, minus_di = ref_adx(list(high), list(low), list(close))
    line, signal, hist = ref_macd(list(close))
    expected = {
        "RSI": ref_rsi(list(close)),
        "MACD_line": line,
        "signal_line": signal,
        "MACD_histogram": hist,
        "ADX": adx,
        "plus_di": plus_di,
        "minus_di": minus_di,
    }
    for base, values in expected.items():
        assert_close(out[f"{base}_hours"], values, f"{base}_hours")


def test_add_indicators_days_match_reference_on_ny_sessions():
    n_sessions = 60
    t = pd.date_range("2024-03-04 00:00", periods=24 * n_sessions, freq="h", tz="America/New_York")
    rng = np.random.default_rng(5)
    close = 100 + np.cumsum(rng.normal(0, 1, len(t)))
    high = close + rng.uniform(0.1, 1.0, len(t))
    low = close - rng.uniform(0.1, 1.0, len(t))
    df = pd.DataFrame({"t": t.tz_convert("UTC"), "c": close, "h": high, "l": low})
    out = add_indicators(df)

    # Daily bars by plain loops over the NY session date.
    order, bars = [], {}
    for ts, c, h, lo in zip(t, close, high, low, strict=True):
        key = ts.date()
        if key not in bars:
            order.append(key)
            bars[key] = [c, h, lo]
        else:
            bars[key] = [c, max(bars[key][1], h), min(bars[key][2], lo)]
    dc, dh, dl = ([bars[k][i] for k in order] for i in range(3))
    adx, plus_di, minus_di = ref_adx(dh, dl, dc)
    line, signal, hist = ref_macd(dc)
    expected = {
        "RSI": ref_rsi(dc), "MACD_line": line, "signal_line": signal, "MACD_histogram": hist,
        "ADX": adx, "plus_di": plus_di, "minus_di": minus_di,
    }  # fmt: skip
    session_of_row = [order.index(ts.date()) for ts in t]
    for base, values in expected.items():
        # previous completed session: shift by one, first session NaN
        shifted = [NAN] + values[:-1]
        assert_close(out[f"{base}_days"], [shifted[s] for s in session_of_row], f"{base}_days")


# --- hand-computed known answers ---------------------------------------------------------------------------


def test_rsi_known_answer():
    """Closes 10, 11, 10, 12, 13 with period 3.

    Changes +1, -1, +2, +1. Seed (first 3 changes): avg gain = (1 + 0 + 2) / 3 = 1, avg loss = (0 + 1 + 0) / 3 = 1/3.
    Row 3: RS = 3, RSI = 75.
    Row 4: avg gain = (1 * 2 + 1) / 3 = 1, avg loss = (1/3 * 2 + 0) / 3 = 2/9, RS = 4.5, RSI = 100 - 100 / 5.5.
    """
    rsi = _rsi(pd.Series([10.0, 11.0, 10.0, 12.0, 13.0]), period=3)
    assert rsi.iloc[:3].isna().all()
    assert rsi.iloc[3] == pytest.approx(75.0, abs=1e-9)
    assert rsi.iloc[4] == pytest.approx(100 - 100 / 5.5, abs=1e-9)


def test_rsi_extremes():
    up = _rsi(pd.Series([float(i) for i in range(20)]))
    flat = _rsi(pd.Series([5.0] * 20))
    assert up.iloc[14:].eq(100.0).all()
    assert flat.iloc[14:].eq(50.0).all()


def test_macd_known_answer():
    """Closes 1, 2, 4, 3 with spans fast=2 (a=2/3), slow=3 (a=1/2), signal=2 (a=2/3), adjust=False.

    fast: 1, 5/3, 29/9, 83/27.  slow: 1, 3/2, 11/4, 23/8.
    line (from row 2): 29/9 - 11/4 = 17/36;  row 3: 83/27 - 23/8 = 43/216.
    signal (first at row 3): 17/36 + 2/3 * (43/216 - 17/36) = 47/162.  histogram: 43/216 - 47/162 = -59/648.
    """
    out = _macd(pd.Series([1.0, 2.0, 4.0, 3.0]), short=2, long=3, signal=2)
    assert out["MACD_line"].iloc[:2].isna().all()
    assert out["MACD_line"].iloc[2] == pytest.approx(float(Fraction(17, 36)), abs=1e-12)
    assert out["MACD_line"].iloc[3] == pytest.approx(float(Fraction(43, 216)), abs=1e-12)
    assert out["signal_line"].iloc[:3].isna().all()
    assert out["signal_line"].iloc[3] == pytest.approx(float(Fraction(47, 162)), abs=1e-12)
    assert out["MACD_histogram"].iloc[3] == pytest.approx(float(Fraction(-59, 648)), abs=1e-12)


def test_adx_known_answer():
    """Period 2 on five bars (high, low, close): (10, 8, 9) (11, 9, 10) (12, 10, 11) (11, 9, 9.5) (13, 11, 12).

    Rows 1-4: TR = 2, 2, 2, 3.5;  +DM = 1, 1, 0, 2;  -DM = 0, 0, 1, 0.
    Row 2: sums TR 4, +DM 2, -DM 0 -> +DI 50, -DI 0, DX 100.
    Row 3: TR 4 - 2 + 2 = 4, +DM 2 - 1 + 0 = 1, -DM 0 - 0 + 1 = 1 -> +DI 25, -DI 25, DX 0; ADX = mean(100, 0) = 50.
    Row 4: TR 4 - 2 + 3.5 = 5.5, +DM 1 - 0.5 + 2 = 2.5, -DM 1 - 0.5 + 0 = 0.5
           -> +DI 100 * 2.5 / 5.5, -DI 100 * 0.5 / 5.5, DX = 100 * 2 / 3;  ADX = (50 + 200 / 3) / 2 = 175 / 3.
    """
    high = pd.Series([10.0, 11.0, 12.0, 11.0, 13.0])
    low = pd.Series([8.0, 9.0, 10.0, 9.0, 11.0])
    close = pd.Series([9.0, 10.0, 11.0, 9.5, 12.0])
    out = _adx(high, low, close, period=2)
    assert out["plus_di"].iloc[:2].isna().all()
    assert out["plus_di"].iloc[2] == pytest.approx(50.0)
    assert out["minus_di"].iloc[2] == pytest.approx(0.0)
    assert out["plus_di"].iloc[3] == pytest.approx(25.0)
    assert out["minus_di"].iloc[3] == pytest.approx(25.0)
    assert out["plus_di"].iloc[4] == pytest.approx(100 * 2.5 / 5.5)
    assert out["minus_di"].iloc[4] == pytest.approx(100 * 0.5 / 5.5)
    assert out["ADX"].iloc[:3].isna().all()
    assert out["ADX"].iloc[3] == pytest.approx(50.0)
    assert out["ADX"].iloc[4] == pytest.approx(175 / 3)


def test_adx_equal_up_and_down_move_counts_for_neither_side():
    """Outside bar: high +1 and low -1 -> up move == down move -> +DM = -DM = 0 (Wilder rule)."""
    out = _adx(pd.Series([10.0, 11.0]), pd.Series([8.0, 7.0]), pd.Series([9.0, 9.0]), period=1)
    assert out["plus_di"].iloc[1] == 0.0
    assert out["minus_di"].iloc[1] == 0.0
