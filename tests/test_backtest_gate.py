import math

import pandas as pd
import pytest

from investiq.backtest.gate import evaluate_g2
from investiq.backtest.walkforward import WalkForwardResult


def result(candidate_sharpe, baseline_sharpes, candidate_dd=None):
    """Hand-built fold table. `baseline_sharpes` maps a baseline name to its per-fold Sharpe list."""
    n = len(candidate_sharpe)
    candidate_dd = candidate_dd or [-0.05] * n
    rows = []
    for i in range(n):
        rows.append({"fold": i, "strategy": "cand", "sharpe": candidate_sharpe[i], "max_drawdown": candidate_dd[i]})
        for name, values in baseline_sharpes.items():
            rows.append({"fold": i, "strategy": name, "sharpe": values[i], "max_drawdown": -0.10})
    return WalkForwardResult([], pd.DataFrame(rows), {}, {}, {}, None)


def test_passes_when_it_wins_more_than_half_and_drawdown_is_within_limit():
    wf = result([1.0, 1.0, 1.0, 0.0], {"a": [0.5] * 4, "b": [0.2] * 4})
    decision = evaluate_g2(wf, "cand", ["a", "b"], max_drawdown_limit=0.20)
    assert decision.passed
    assert decision.table["candidate_beats_baseline"].tolist() == [True, True, True, False]
    assert any("Sharpe rule met" in r and "3 of 4" in r for r in decision.reasons)
    assert any("Drawdown rule met" in r for r in decision.reasons)


def test_exactly_half_of_the_folds_is_a_fail():
    wf = result([1.0, 1.0, 0.0, 0.0], {"a": [0.5] * 4})
    decision = evaluate_g2(wf, "cand", ["a"], max_drawdown_limit=0.20)
    assert not decision.passed
    reasons = " ".join(decision.reasons)
    assert "Sharpe rule failed" in reasons and "2 of 4" in reasons and "strictly more than 50%" in reasons


def test_it_must_beat_the_best_baseline_not_the_average():
    wf = result([1.0] * 4, {"weak": [0.0] * 4, "strong": [2.0, 2.0, 2.0, 0.5]})
    decision = evaluate_g2(wf, "cand", ["weak", "strong"], max_drawdown_limit=0.20)
    assert decision.table["best_baseline_sharpe"].tolist() == [2.0, 2.0, 2.0, 0.5]
    assert not decision.passed


def test_fails_on_the_worst_fold_drawdown():
    wf = result([1.0] * 4, {"a": [0.0] * 4}, candidate_dd=[-0.05, -0.30, -0.02, 0.0])
    decision = evaluate_g2(wf, "cand", ["a"], max_drawdown_limit=0.25)
    assert not decision.passed
    assert any("Drawdown rule failed" in r and "30.0%" in r and "25.0%" in r for r in decision.reasons)
    assert any("Sharpe rule met" in r for r in decision.reasons)  # only the drawdown rule fails


def test_drawdown_exactly_at_the_limit_is_within_it():
    wf = result([1.0] * 2, {"a": [0.0] * 2}, candidate_dd=[-0.25, -0.1])
    assert evaluate_g2(wf, "cand", ["a"], max_drawdown_limit=0.25).passed


def test_undefined_sharpe_is_never_a_win():
    nan = math.nan
    wf = result([nan, nan, 1.0, 1.0], {"a": [0.0, 0.0, 0.0, nan]})
    decision = evaluate_g2(wf, "cand", ["a"], max_drawdown_limit=0.5)
    beats = decision.table["candidate_beats_baseline"].tolist()
    assert beats == [False, False, True, False]  # fold 3: the baseline Sharpe is undefined
    assert not decision.passed
    wf = result([1.0, 1.0], {"a": [nan, nan]})
    assert not evaluate_g2(wf, "cand", ["a"], max_drawdown_limit=0.5).passed  # best baseline undefined


@pytest.mark.parametrize(
    ("candidate", "baselines", "limit"),
    [("cand", [], 0.2), ("cand", ["cand"], 0.2), ("ghost", ["a"], 0.2), ("cand", ["a"], 0.0), ("cand", ["a"], -0.1)],
)
def test_bad_arguments_raise(candidate, baselines, limit):
    wf = result([1.0, 1.0], {"a": [0.0, 0.0]})
    with pytest.raises(ValueError):
        evaluate_g2(wf, candidate, baselines, limit)
