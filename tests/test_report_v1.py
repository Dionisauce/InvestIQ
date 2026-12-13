import json

import numpy as np
import pandas as pd
import pytest

from investiq.data.dataset import Panel
from investiq.experiments.aggregate import aggregate, chain
from investiq.experiments.fold import STRATEGIES, plan_folds, run_fold
from investiq.experiments.report_v1 import MAX_POINTS, ReportV1, weekly_curves
from investiq.experiments.spec import ExperimentSpec

SESSIONS = 2_400


@pytest.fixture(scope="module")
def big_run(tmp_path_factory):
    """30 stocks and the index ETF over 2,400 sessions: more than nine test windows."""
    index = pd.bdate_range("2018-01-02", periods=SESSIONS, tz="America/New_York", name="t")
    columns = [f"S{i:02d}" for i in range(30)] + ["DIA"]
    rng = np.random.default_rng(11)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (SESSIONS, len(columns))), axis=0)),
        index=index,
        columns=columns,
    )
    panel = Panel("1D", {"open": close.shift(1).bfill(), "close": close})
    spec = ExperimentSpec(template="trend", train_years=1, test_months=6, rebalance="weekly", params={"lookback": 60})
    member = pd.DataFrame(True, index=index, columns=columns)  # the synthetic names are not Dow members
    art = tmp_path_factory.mktemp("art")
    results = [run_fold(t, panel, art, membership=member) for t in plan_folds(spec, panel, "run1", "2026-12-22")]
    return spec, results


def test_compact_report_is_small_and_valid(big_run):
    spec, results = big_run
    assert sum(r.kind == "test" for r in results) >= 9
    full = aggregate(spec, results, "run1", "2026-12-22")
    compact = full.compact()
    text = compact.to_json()
    assert len(text.encode()) <= 60_000
    assert ReportV1.model_validate_json(text) == compact
    curves = compact.chained.curves
    assert set(curves) == {"dates", *STRATEGIES}
    for name, values in curves.items():
        assert len(values) <= MAX_POINTS == 600 and len(values) == len(curves["dates"])
        if name != "dates":
            assert values[0] == 100
    dates = pd.DatetimeIndex(curves["dates"])
    assert dates.is_monotonic_increasing and dates.is_unique
    assert dates[0] == pd.Timestamp(full.chained.curves["dates"][0])
    assert len(dates) < len(full.chained.curves["dates"]) / 4  # weekly, not daily


def test_weekly_points_are_the_last_session_of_each_week(big_run):
    spec, results = big_run
    full = aggregate(spec, results, "run1", "s")
    weekly = weekly_curves(full.chained.curves)
    daily = pd.DatetimeIndex(full.chained.curves["dates"])
    last_of_week = pd.Series(daily, index=daily).groupby(daily.to_period("W")).last()
    assert set(weekly["dates"][1:]) <= set(last_of_week.dt.strftime("%Y-%m-%d"))
    assert weekly["dates"][0] == daily[0].strftime("%Y-%m-%d")
    for name in STRATEGIES:  # the sampled points are points of the full curve (rounded to 2 decimals)
        lookup = dict(zip(full.chained.curves["dates"], full.chained.curves[name], strict=True))
        assert [lookup[d] for d in weekly["dates"]] == pytest.approx(weekly[name], abs=0.006)


def test_curves_are_thinned_to_600_points():
    dates = pd.bdate_range("2000-01-03", periods=6_000)
    curves = {"dates": [d.strftime("%Y-%m-%d") for d in dates], "candidate": list(np.linspace(100, 200, len(dates)))}
    out = weekly_curves(curves)
    assert len(out["dates"]) <= 600 and out["dates"][0] == "2000-01-03" and out["dates"][-1] == curves["dates"][-1]


def test_chained_curves_match_stitch_and_full_report_keeps_daily_points(big_run):
    spec, results = big_run
    full = aggregate(spec, results, "run1", "s")
    stitched = chain(results)
    assert len(full.chained.curves["dates"]) == len(stitched["candidate"].equity)
    assert json.loads(full.to_json())["chained"]["curves"]["candidate"][0] == 100
