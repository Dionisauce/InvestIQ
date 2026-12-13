"""Forward-test paper ledger: one bot's state, advanced one NYSE session at a time.

Execution goes through `investiq.backtest.sim.execute_bar` / `mark_to_close`, so fills, costs and cash rules are the
backtest's. Weights decided after day D's close fill at day D+1's open. Pure functions: no I/O.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from investiq.backtest.sim import CostModel, ExecState, execute_bar, mark_to_close, portfolio_value

_SUM_TOL = 1e-9
_RESCALE_TOL = 1e-6
_MIN_TRADE_NOTIONAL = 1.0

Decide = Callable[[], Mapping[str, float]]


@dataclass(frozen=True)
class BotState:
    """Everything a paper bot owns. `pending` holds last evening's targets: symbol -> weight; a missing symbol keeps
    its position, and empty means no trade (the same rule as a NaN weight in `simulate`)."""

    bot_id: str
    symbols: tuple[str, ...]
    initial_cash: float
    costs: CostModel
    last_date: date | None
    cash: float
    shares: dict[str, float]
    pending: dict[str, float]
    last_close: dict[str, float]  # only symbols that have had a price
    history: tuple[tuple[date, float], ...]  # (date, equity after the close)

    def to_json(self) -> str:
        """Serialise exactly: dates as ISO strings, floats as `repr` strings (lossless, NaN-safe)."""
        r = _fstr
        payload = {
            "bot_id": self.bot_id,
            "symbols": list(self.symbols),
            "initial_cash": r(self.initial_cash),
            "costs": {k: r(v) for k, v in vars(self.costs).items()},
            "last_date": None if self.last_date is None else self.last_date.isoformat(),
            "cash": r(self.cash),
            "shares": {k: r(v) for k, v in self.shares.items()},
            "pending": {k: r(v) for k, v in self.pending.items()},
            "last_close": {k: r(v) for k, v in self.last_close.items()},
            "history": [[d.isoformat(), r(v)] for d, v in self.history],
        }
        return json.dumps(payload)

    @classmethod
    def from_json(cls, text: str) -> BotState:
        p = json.loads(text)
        return cls(
            bot_id=p["bot_id"],
            symbols=tuple(p["symbols"]),
            initial_cash=float(p["initial_cash"]),
            costs=CostModel(**{k: float(v) for k, v in p["costs"].items()}),
            last_date=None if p["last_date"] is None else date.fromisoformat(p["last_date"]),
            cash=float(p["cash"]),
            shares={k: float(v) for k, v in p["shares"].items()},
            pending={k: float(v) for k, v in p["pending"].items()},
            last_close={k: float(v) for k, v in p["last_close"].items()},
            history=tuple((date.fromisoformat(d), float(v)) for d, v in p["history"]),
        )


def _fstr(x: float) -> str:
    return repr(float(x))


def new_bot(
    bot_id: str, symbols: tuple[str, ...] | list[str], initial_cash: float = 10_000.0, costs: CostModel = CostModel()
) -> BotState:
    symbols = tuple(symbols)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("symbols must be non-empty and unique")
    if not math.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("initial_cash must be positive and finite")
    return BotState(
        bot_id=bot_id,
        symbols=symbols,
        initial_cash=float(initial_cash),
        costs=costs,
        last_date=None,
        cash=float(initial_cash),
        shares={s: 0.0 for s in symbols},
        pending={},
        last_close={},
        history=(),
    )


def _validated(decision: Mapping[str, float], symbols: tuple[str, ...]) -> dict[str, float]:
    """Return the targets that were given (a missing symbol keeps its position, as a NaN weight does in `simulate`;
    `{}` means no trade; going to cash is an explicit 0 for every held symbol) or raise ValueError."""
    unknown = set(decision) - set(symbols)
    if unknown:
        raise ValueError(f"decision names unknown symbols: {sorted(unknown)}")
    weights = {s: float(decision[s]) for s in symbols if s in decision}
    if not all(math.isfinite(w) for w in weights.values()):
        raise ValueError("decision weights must be finite")
    if any(w < 0 for w in weights.values()):
        raise ValueError("decision weights must be >= 0 (no shorting)")
    if sum(weights.values()) > 1 + _SUM_TOL:
        raise ValueError("decision weights sum to more than 1 (no leverage)")
    return weights


def _row(values: Mapping[str, float], symbols: tuple[str, ...]) -> np.ndarray:
    return np.array([values.get(s, np.nan) for s in symbols], dtype=float)


def step_day(
    state: BotState,
    day: date,
    open_row: Mapping[str, float],
    close_row: Mapping[str, float],
    prev_close_now: Mapping[str, float],
    decide: Decide,
) -> BotState:
    """Advance one session. `decide()` returns tomorrow's targets (symbol -> weight; missing = keep the position).

    `prev_close_now` is the previous session's close as freshly downloaded (adjusted); it drives the corporate-action
    rescale. A date <= `last_date` returns `state` unchanged.
    """
    if state.last_date is not None and day <= state.last_date:
        return state
    symbols = state.symbols
    cash, shares, last_close = state.cash, dict(state.shares), dict(state.last_close)

    if state.last_date is not None:
        # 1. Corporate-action rescale: keep position value unchanged when the past was re-adjusted.
        for s in symbols:
            now = prev_close_now.get(s, np.nan)
            if shares[s] != 0 and s in last_close and np.isfinite(now) and now > 0:
                factor = last_close[s] / now
                if abs(factor - 1) > _RESCALE_TOL:
                    shares[s] *= factor
                    last_close[s] = float(now)
        # 2. Fill yesterday's decision at today's open.
        if state.pending:
            exec_state = ExecState(
                cash=cash,
                shares=_row(shares, symbols),
                pending=np.full(len(symbols), np.nan),
                last_px=_row(last_close, symbols),
                initial_cash=state.initial_cash,
            )
            exec_state, _ = execute_bar(
                exec_state,
                _row(open_row, symbols),
                _row(state.pending, symbols),
                state.costs,
                False,
                _MIN_TRADE_NOTIONAL,
                day,
                list(symbols),
            )
            cash, shares = float(exec_state.cash), {s: float(x) for s, x in zip(symbols, exec_state.shares)}
            last_close = {s: float(p) for s, p in zip(symbols, exec_state.last_px) if np.isfinite(p)}
        # An unfilled open (NaN) must not move last_px: execute_bar already keeps the previous price for those.

    # 3. Mark to today's close.
    nan_pending = np.full(len(symbols), np.nan)
    marked = mark_to_close(
        ExecState(cash, _row(shares, symbols), nan_pending, _row(last_close, symbols), state.initial_cash),
        _row(close_row, symbols),
    )
    last_close = {s: float(p) for s, p in zip(symbols, marked.last_px) if np.isfinite(p)}
    equity = float(portfolio_value(marked))  # a new bot holds only its initial cash

    # 4. Decide tomorrow's weights.
    pending = _validated(decide(), symbols)

    return replace(
        state,
        last_date=day,
        cash=cash,
        shares=shares,
        pending=pending,
        last_close=last_close,
        history=state.history + ((day, equity),),
    )


def _as_date(ts) -> date:
    return pd.Timestamp(ts).date()


def catch_up(
    state: BotState,
    open_: pd.DataFrame,
    close: pd.DataFrame,
    decide_from_history: Callable[[pd.DataFrame], Mapping[str, float]],
) -> BotState:
    """Step every session in `close.index` after `state.last_date`, in order.

    `close` is the freshly downloaded adjusted history; `decide_from_history` receives `close.loc[:day]` (bot symbols).
    """
    missing = [s for s in state.symbols if s not in close.columns or s not in open_.columns]
    if missing:
        raise ValueError(f"price frames lack symbols: {missing}")
    if not open_.index.equals(close.index):
        raise ValueError("open_ and close must share the same index")
    cols = list(state.symbols)
    open_, close = open_[cols], close[cols]
    days = [_as_date(t) for t in close.index]
    if len(set(days)) != len(days):
        raise ValueError("close index has duplicate dates")

    if state.last_date is None:
        start = 0
    else:
        if state.last_date not in days:
            raise ValueError(f"last_date {state.last_date} is not in the downloaded history")
        start = days.index(state.last_date) + 1
    for k in range(start, len(days)):
        prev = close.iloc[k - 1].to_dict() if k > 0 else {}
        history = close.iloc[: k + 1]
        state = step_day(
            state,
            days[k],
            open_.iloc[k].to_dict(),
            close.iloc[k].to_dict(),
            prev,
            lambda history=history: decide_from_history(history),
        )
    return state


def index_bot(
    bot_id: str = "index",
    symbol: str = "DIA",
    initial_cash: float = 10_000.0,
    costs: CostModel = CostModel(),
) -> tuple[BotState, Callable[[pd.DataFrame], dict[str, float]]]:
    """A buy-and-hold bot: new state plus its `decide_from_history` (always 100% `symbol`)."""
    return new_bot(bot_id, (symbol,), initial_cash, costs), lambda _history: {symbol: 1.0}
