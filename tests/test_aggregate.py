import math

import numpy as np
import pandas as pd
import pytest
from test_fold_api import make_panel, make_spec

from investiq.backtest.honesty import deflated_sharpe, psr
from investiq.backtest.walkforward import _stitch
from investiq.experiments.aggregate import aggregate, chain, to_sim_result
from investiq.experiments.fold import STRATEGIES, FoldResult, plan_folds, run_fold
from investiq.experiments.report_v1 import ReportV1


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    panel, spec = make_panel(), make_spec()
    tasks = plan_folds(spec, panel, "run1", "2026-12-22")
    results = [run_fold(t, panel, tmp_path_factory.mktemp("art")) for t in tasks]
    return spec, results


def test_chained_curves_equal_stitch_of_the_windows(run):
    spec, results = run
    tests = [r for r in results if r.kind == "test"]
    report = aggregate(spec, results, "run1", "2026-12-22")
    for name in STRATEGIES:
        parts = [to_sim_result(r.strategies[name]) for r in tests]
        expected = _stitch(parts, 10_000.0).equity
        np.testing.assert_allclose(report.chained.curves[name], (expected / expected.iloc[0] * 100).to_numpy())
        # a window's growth is what the strategy made in that window, whatever came before
        growth = np.prod([p.equity.iloc[-1] / p.equity.iloc[0] for p in parts])
        assert report.chained.curves[name][-1] == pytest.approx(100 * growth)
    assert len(report.chained.curves["dates"]) == len(report.chained.curves["candidate"])


def test_report_fields_and_honesty_numbers(run):
    spec, results = run
    report = aggregate(spec, results, "run1", "2026-12-22", tries=14)
    assert ReportV1.model_validate_json(report.to_json()) == report
    assert (report.report_version, report.run_id, report.data_snapshot) == (1, "run1", "2026-12-22")
    assert report.disclaimer == "Simulated results on past data. Not investment advice."
    assert report.spec == spec.model_dump(mode="json") and len(report.spec_hash) == 64
    tests = [r for r in results if r.kind == "test"]
    assert [f.k for f in report.folds] == [r.k for r in tests]
    assert set(report.folds[0].metrics) == set(STRATEGIES) == set(report.chained.metrics)
    returns = np.concatenate(
        [to_sim_result(r.strategies["candidate"]).equity.pct_change().iloc[1:].to_numpy() for r in tests]
    )
    assert report.verdict.psr == pytest.approx(psr(returns))
    assert report.verdict.dsr == pytest.approx(deflated_sharpe(returns, 14))
    assert report.verdict.tries == 14 and report.verdict.n_windows == len(tests)
    assert f"in {report.verdict.beats_index_windows} of {len(tests)} test windows" in report.verdict.headline


def test_more_tries_never_raise_the_deflated_sharpe(run):
    spec, results = run
    dsr = [aggregate(spec, results, "r", "s", tries=n).verdict.dsr for n in (1, 5, 50)]
    assert dsr[0] >= dsr[1] >= dsr[2]


def test_few_windows_warning(run):
    spec, results = run
    report = aggregate(spec, results[:2] + results[-1:], "r", "s")  # two test windows and the final task
    assert [w.code for w in report.warnings].count("few_windows") == 1


def test_aggregate_needs_a_test_window(run):
    spec, results = run
    with pytest.raises(ValueError, match="no test windows"):
        aggregate(spec, [r for r in results if r.kind == "final"], "r", "s")


def test_chain_follows_k_not_the_order_given(run):
    _, results = run
    tests = [r for r in results if r.kind == "test"]
    a, b = chain(tests), chain(tests[::-1])
    pd.testing.assert_series_equal(a["candidate"].equity, b["candidate"].equity)


def test_undefined_numbers_are_null_not_nan(run):
    spec, results = run
    report = aggregate(spec, results, "r", "s")
    assert "NaN" not in report.to_json() and "Infinity" not in report.to_json()
    assert math.isfinite(report.chained.curves["candidate"][-1])
    assert isinstance(FoldResult.model_validate_json(results[0].model_dump_json()), FoldResult)


def test_verdict_carries_the_fixed_luck_sentence(run):
    spec, results = run
    report = aggregate(spec, results, "r", "s", tries=14)
    assert report.verdict.luck_sentence == f"With 14 tries, a result this good is {report.verdict.luck_reading}."
