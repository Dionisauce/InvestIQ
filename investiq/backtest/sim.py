"""Shared execution simulator (task 2.1).

Weights decided at bar t's close fill at bar t+1's open, with slippage and commission.
Pure function: no I/O, no globals, no printing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

_SUM_TOL = 1e-9
_CASH_TOL = 1e-9


@dataclass(frozen=True)
class CostModel:
    commission_bps: float = 0.0  # on traded notional
    slippage_bps: float = 5.0  # buys fill at open*(1+s), sells at open*(1-s)
    min_commission: float = 0.0  # per trade


@dataclass
class SimResult:
    equity: pd.Series  # indexed by bar time, value after the bar's close
    cash: pd.Series
    positions: pd.DataFrame  # shares per symbol after each bar
    trades: pd.DataFrame  # time, symbol, side, shares, fill_price, notional, cost


_TRADE_COLUMNS = ["time", "symbol", "side", "shares", "fill_price", "notional", "cost"]


def _commission(notional: float, costs: CostModel) -> float:
    if notional <= 0:
        return 0.0
    return max(costs.min_commission, notional * costs.commission_bps / 1e4)


def _validate(open_, close, target_weights, initial_cash, costs, allow_short, min_trade_notional) -> None:
    frames = {"open_": open_, "close": close, "target_weights": target_weights}
    for name, frame in frames.items():
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{name} must be a DataFrame")
    if len(open_) == 0 or len(open_.columns) == 0:
        raise ValueError("price frames must not be empty")
    if not open_.index.is_unique or not open_.index.is_monotonic_increasing:
        raise ValueError("index must be sorted ascending and unique")
    for name in ("close", "target_weights"):
        if not frames[name].index.equals(open_.index):
            raise ValueError(f"{name} index does not match open_ index")
        if not frames[name].columns.equals(open_.columns):
            raise ValueError(f"{name} columns do not match open_ columns")
    if not open_.columns.is_unique:
        raise ValueError("columns must be unique")
    if not np.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("initial_cash must be positive and finite")
    if min(costs.commission_bps, costs.slippage_bps, costs.min_commission, min_trade_notional) < 0:
        raise ValueError("costs and min_trade_notional must be non-negative")
    for name in ("open_", "close"):
        values = frames[name].to_numpy(dtype=float)
        if (values[~np.isnan(values)] <= 0).any() or np.isinf(values).any():
            raise ValueError(f"{name} prices must be positive and finite (NaN allowed)")
    w = target_weights.to_numpy(dtype=float)
    if np.isinf(w).any():
        raise ValueError("target_weights must be finite (NaN allowed)")
    if not allow_short and (w < 0).any():
        raise ValueError("negative target weights require allow_short=True")
    # shortcut: NaN weights count as 0, so carried positions can push a partly-NaN row past 1; revisit with RL (2.5)
    if (np.nansum(w, axis=1) > 1 + _SUM_TOL).any():
        raise ValueError("target weights sum to more than 1 (no leverage)")


@dataclass(frozen=True)
class ExecState:
    """Portfolio state carried between bars. Arrays are never mutated in place by `execute_bar`."""

    cash: float
    shares: np.ndarray
    pending: np.ndarray  # latest target weight not yet executed (NaN = none)
    last_px: np.ndarray  # last known price per symbol
    initial_cash: float  # only scales the cash tolerance


def _marked_value(shares: np.ndarray, px: np.ndarray) -> float:
    return float(np.sum(np.where(shares != 0, shares * np.nan_to_num(px), 0.0)))


def portfolio_value(state: ExecState) -> float:
    """Cash plus positions marked at the last known prices."""
    return state.cash + _marked_value(state.shares, state.last_px)


def mark_to_close(state: ExecState, close_row: np.ndarray) -> ExecState:
    """Update last known prices with a bar's close (NaN closes keep the previous price)."""
    return replace(state, last_px=np.where(np.isnan(close_row), state.last_px, close_row))


def execute_bar(
    state: ExecState,
    open_row: np.ndarray,
    target_row: np.ndarray,
    costs: CostModel,
    allow_short: bool,
    min_trade_notional: float,
    time,
    symbols: list,
) -> tuple[ExecState, list[dict]]:
    """Execute the targets decided at the previous close at this bar's open. Pure: returns a new state."""
    cash = state.cash
    shares = state.shares.copy()
    op = open_row
    pending = np.where(np.isnan(target_row), state.pending, target_row)
    tradable = ~np.isnan(op) & ~np.isnan(pending)
    mark_open = np.where(np.isnan(op), state.last_px, op)
    equity_open = cash + _marked_value(shares, mark_open)
    slip = costs.slippage_bps / 1e4
    trades: list[dict] = []

    sells, buys = [], []  # (symbol idx, shares, fill price)
    for i in np.flatnonzero(tradable):
        delta = pending[i] * equity_open / op[i] - shares[i]
        if not allow_short:
            delta = max(delta, -shares[i])
        if abs(delta) * op[i] < min_trade_notional or delta == 0:
            pending[i] = np.nan
            continue
        if delta < 0:
            sells.append((i, -delta, op[i] * (1 - slip)))
        else:
            buys.append((i, delta, op[i] * (1 + slip)))

    def record(i: int, side: str, qty: float, fill: float, commission: float) -> None:
        trades.append(
            {
                "time": time,
                "symbol": symbols[i],
                "side": side,
                "shares": qty,
                "fill_price": fill,
                "notional": qty * fill,
                "cost": qty * abs(fill - op[i]) + commission,
            }
        )

    for i, qty, fill in sells:
        commission = _commission(qty * fill, costs)
        if commission > qty * fill:  # proceeds cannot pay the commission: skip (cash must stay >= 0)
            continue
        cash += qty * fill - commission
        shares[i] -= qty
        record(i, "sell", qty, fill, commission)
        pending[i] = np.nan

    def total_cost(k: float) -> float:
        return sum(k * q * f + _commission(k * q * f, costs) for _, q, f in buys)

    scale = 1.0
    if buys and total_cost(1.0) > cash:
        scale = max(0.0, cash) / total_cost(1.0)  # exact when commission is proportional
        if total_cost(scale) > cash:  # min_commission is not proportional: bisect
            lo, hi = 0.0, scale
            for _ in range(100):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if total_cost(mid) <= cash else (lo, mid)
            scale = lo
    for i, qty, fill in buys:
        qty *= scale
        if qty * fill < min_trade_notional or qty == 0:
            continue
        commission = _commission(qty * fill, costs)
        cash -= qty * fill + commission
        shares[i] += qty
        record(i, "buy", qty, fill, commission)
        pending[i] = np.nan

    if scale < 1.0:
        cash = max(cash, 0.0) if cash > -_CASH_TOL * state.initial_cash else cash
    assert cash >= 0.0, f"cash went negative ({cash}) at {time}"
    new_state = ExecState(cash, shares, pending, np.where(np.isnan(op), state.last_px, op), state.initial_cash)
    return new_state, trades


def simulate(
    open_: pd.DataFrame,
    close: pd.DataFrame,
    target_weights: pd.DataFrame,
    initial_cash: float,
    costs: CostModel = CostModel(),
    allow_short: bool = False,
    min_trade_notional: float = 1.0,
) -> SimResult:
    """Simulate trading `target_weights` (decided at each bar's close) filled at the next bar's open."""
    _validate(open_, close, target_weights, initial_cash, costs, allow_short, min_trade_notional)

    index, symbols = open_.index, list(open_.columns)
    opens = open_.to_numpy(dtype=float)
    closes = close.to_numpy(dtype=float)
    weights = target_weights.to_numpy(dtype=float)
    n_bars, n_sym = opens.shape

    state = ExecState(
        cash=float(initial_cash),
        shares=np.zeros(n_sym),
        pending=np.full(n_sym, np.nan),  # latest target not yet executed (carries over NaN opens)
        last_px=closes[0].copy(),  # last known price per symbol, used to mark positions with NaN prices
        initial_cash=float(initial_cash),
    )

    cash_out = np.empty(n_bars)
    equity_out = np.empty(n_bars)
    pos_out = np.zeros((n_bars, n_sym))
    trades: list[dict] = []

    for t in range(n_bars):
        if t >= 1:
            state, bar_trades = execute_bar(
                state, opens[t], weights[t - 1], costs, allow_short, min_trade_notional, index[t], symbols
            )
            trades.extend(bar_trades)

        state = mark_to_close(state, closes[t])
        cash_out[t] = state.cash
        pos_out[t] = state.shares
        equity_out[t] = portfolio_value(state)

    return SimResult(
        equity=pd.Series(equity_out, index=index, name="equity"),
        cash=pd.Series(cash_out, index=index, name="cash"),
        positions=pd.DataFrame(pos_out, index=index, columns=open_.columns),
        trades=pd.DataFrame(trades, columns=_TRADE_COLUMNS),
    )
