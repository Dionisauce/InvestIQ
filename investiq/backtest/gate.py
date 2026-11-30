"""Gate G2: may a strategy go to paper trading? (task list, G2)

Two rules, both on out-of-sample (test window) results after costs:

1. Sharpe: the candidate's Sharpe beats the best baseline's Sharpe in STRICTLY more than `min_fold_share` of folds.
   Exactly half is a fail. An undefined (NaN) Sharpe never counts as a win; undefined baseline Sharpes are ignored
   when picking the best baseline, and a fold where all of them are undefined is not a win either.
2. Drawdown: the candidate's worst single-fold max drawdown is no deeper than `max_drawdown_limit`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from investiq.backtest.walkforward import WalkForwardResult


@dataclass
class GateDecision:
    passed: bool
    reasons: list[str]  # one sentence per rule, saying whether it was met
    table: pd.DataFrame  # per fold: candidate and best-baseline Sharpe, win flag, candidate max drawdown


def evaluate_g2(
    wf_result: WalkForwardResult,
    candidate: str,
    baselines: list[str],
    max_drawdown_limit: float,
    min_fold_share: float = 0.5,
) -> GateDecision:
    """`max_drawdown_limit` is a positive fraction (0.25 allows a fold to lose up to 25% from its peak)."""
    if not baselines:
        raise ValueError("need at least one baseline")
    if candidate in baselines:
        raise ValueError("the candidate cannot also be a baseline")
    if not 0 < max_drawdown_limit <= 1:
        raise ValueError("max_drawdown_limit must be a fraction in (0, 1]")
    if not 0 <= min_fold_share < 1:
        raise ValueError("min_fold_share must be in [0, 1)")
    table = wf_result.table
    missing = sorted({candidate, *baselines} - set(table["strategy"]))
    if missing:
        raise ValueError(f"not in the walk-forward results: {missing}")

    sharpe = table.pivot(index="fold", columns="strategy", values="sharpe")
    best = sharpe[baselines].max(axis=1)  # NaN-skipping; NaN only when every baseline is undefined
    wins = (sharpe[candidate] > best).fillna(False).astype(bool)  # NaN comparisons are already False
    per_fold = pd.DataFrame(
        {
            "candidate_sharpe": sharpe[candidate],
            "best_baseline_sharpe": best,
            "candidate_beats_baseline": wins,
            "candidate_max_drawdown": table[table["strategy"] == candidate].set_index("fold")["max_drawdown"],
        }
    )

    n = len(per_fold)
    won = int(wins.sum())
    share_ok = won > min_fold_share * n
    sharpe_reason = (
        f"Sharpe rule {'met' if share_ok else 'failed'}: '{candidate}' beat the best of {', '.join(baselines)} "
        f"in {won} of {n} folds ({won / n:.0%}); it must win strictly more than {min_fold_share:.0%} of folds."
    )
    worst = float(per_fold["candidate_max_drawdown"].min())
    dd_ok = bool(np.isfinite(worst) and -worst <= max_drawdown_limit)
    dd_reason = (
        f"Drawdown rule {'met' if dd_ok else 'failed'}: the worst fold max drawdown of '{candidate}' is "
        f"{-worst:.1%}; the limit is {max_drawdown_limit:.1%}."
    )
    return GateDecision(share_ok and dd_ok, [sharpe_reason, dd_reason], per_fold)
