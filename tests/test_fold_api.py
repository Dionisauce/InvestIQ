from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from investiq.backtest.sim import CostModel
from investiq.backtest.walkforward import BASELINES, make_folds, run_walk_forward
from investiq.data.dataset import Panel
from investiq.experiments import fold as fold_module
from investiq.experiments.fold import FoldResult, FoldTask, plan_folds, run_fold
from investiq.experiments.spec import ExperimentSpec
from investiq.experiments.templates import TEMPLATES

SYMBOLS = ["AAPL", "MSFT", "JPM", "KO", "PG"]  # Dow members over the whole synthetic period


def make_panel(sessions: int = 1000, start: str = "2018-01-02") -> Panel:
    index = pd.bdate_range(start, periods=sessions, tz="America/New_York", name="t")
    rng = np.random.default_rng(5)
    columns = [*SYMBOLS, "DIA"]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (sessions, len(columns))), axis=0)),
        index=index,
        columns=columns,
    )
    return Panel("1D", {"open": close.shift(1).bfill(), "close": close})


def make_spec(**fields) -> ExperimentSpec:
    base = {"template": "trend", "train_years": 1, "test_months": 6, "rebalance": "weekly", "params": {"lookback": 60}}
    return ExperimentSpec(**(base | fields))


def first_test_task(spec, panel) -> FoldTask:
    return plan_folds(spec, panel, "run1", "2026-12-22")[0]


def test_plan_folds_gives_test_windows_then_one_final():
    panel, spec = make_panel(), make_spec()
    tasks = plan_folds(spec, panel, "run1", "2026-12-22")
    *tests, final = tasks
    assert [t.k for t in tasks] == list(range(len(tasks))) and len(tests) >= 3
    assert all(t.kind == "test" and t.train_end == t.test_start and t.test_end > t.test_start for t in tests)
    assert all(a.test_end == b.test_start for a, b in zip(tests, tests[1:], strict=False))
    assert final.kind == "final" and final.test_end is None
    assert final.train_end == panel.index[-1].to_pydatetime() + timedelta(days=1)
    assert final.train_start > panel.index[0].to_pydatetime()


def test_plan_folds_respects_start_and_end():
    spec = make_spec(start="2018-06-01", end="2020-06-30")
    tasks = plan_folds(spec, make_panel(), "run1", "s")
    assert min(t.train_start for t in tasks).date().isoformat() >= "2018-06-01"
    assert max(t.train_end for t in tasks).date().isoformat() <= "2020-07-01"


def test_plan_folds_refuses_a_panel_too_short_for_one_fold():
    with pytest.raises(ValueError, match="no folds"):
        plan_folds(make_spec(), make_panel(200), "run1", "s")


def test_task_and_result_json_round_trips_are_exact(tmp_path):
    panel, spec = make_panel(), make_spec()
    for task in plan_folds(spec, panel, "run1", "2026-12-22"):
        assert FoldTask.model_validate_json(task.model_dump_json()) == task
        result = run_fold(task, panel, tmp_path)
        assert FoldResult.model_validate_json(result.model_dump_json()) == result
    test = run_fold(first_test_task(spec, panel), panel, tmp_path)
    assert set(test.strategies) == {"candidate", "buy_hold", "rebalance", "trend", "index_etf"}
    for strategy in test.strategies.values():
        assert len(strategy.dates) == len(strategy.values) == len(strategy.cash) and strategy.values[0] == 10_000


def test_final_task_saves_the_model(tmp_path):
    panel, spec = make_panel(), make_spec()
    final = plan_folds(spec, panel, "run1", "s")[-1]
    result = run_fold(final, panel, tmp_path)
    assert result.kind == "final" and not result.strategies
    assert result.model_path == str(tmp_path / "run1" / "model")
    assert (tmp_path / "run1" / "model" / "trend.json").is_file()


def test_index_etf_buys_dia_with_the_same_costs(tmp_path):
    panel, spec = make_panel(), make_spec(slippage_bps=20, commission_bps=10)
    etf = run_fold(first_test_task(spec, panel), panel, tmp_path).strategies["index_etf"]
    assert etf.trades == 1 and etf.fills[0]["symbol"] == "DIA" and etf.fills[0]["side"] == "buy"
    assert etf.costs > 0 and etf.metrics["total_costs"] == etf.costs
    assert etf.fills[0]["cost"] / etf.fills[0]["notional"] == pytest.approx(
        30 / 1e4, rel=0.01
    )  # 20 slippage + 10 commission


class _Hold:
    """Asks for 100% in the first symbol on the first row, then holds."""

    name = "all_in"

    def target_weights(self, close):
        weights = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        weights.iloc[0] = 0.0
        weights.iloc[0, 0] = 1.0
        return weights


class _AllIn:
    name = "all_in"
    label, description, params_model, cost_units = "x", "x", TEMPLATES["trend"].params_model, 1

    def fit(self, train, spec, train_end):
        return _Hold()


def test_max_weight_caps_every_position(tmp_path, monkeypatch):
    monkeypatch.setitem(TEMPLATES, "trend", _AllIn())
    panel = make_panel()
    capped = run_fold(first_test_task(make_spec(max_weight=0.25), panel), panel, tmp_path).strategies["candidate"]
    free = run_fold(first_test_task(make_spec(max_weight=1.0), panel), panel, tmp_path).strategies["candidate"]
    held = lambda r: 1 - np.array(r.cash[2:]) / np.array(r.values[2:])  # noqa: E731  (fraction in stock, after the fill)
    assert held(capped).max() < 0.25 * 1.25  # 25% plus price drift of one stock over six months
    assert held(capped).min() > 0.15
    assert held(free).min() > 0.9  # without the cap the same strategy is fully invested


def test_membership_end_zeroes_the_weight_and_sells(tmp_path):
    panel, spec = make_panel(), make_spec()
    task = first_test_task(spec, panel)
    rows = panel.index[(panel.index >= task.test_start) & (panel.index < task.test_end)]
    cutoff = rows[60]
    member = pd.DataFrame(True, index=rows, columns=SYMBOLS)
    member.loc[member.index >= cutoff, "AAPL"] = False

    with_mask = run_fold(task, panel, tmp_path, membership=member).strategies["buy_hold"]
    sells = [f for f in with_mask.fills if f["symbol"] == "AAPL" and f["side"] == "sell"]
    assert len(sells) == 1 and pd.Timestamp(sells[0]["time"]) > cutoff
    assert not [
        f for f in with_mask.fills if f["symbol"] == "AAPL" and pd.Timestamp(f["time"]) > cutoff and f["side"] == "buy"
    ]

    default = run_fold(task, panel, tmp_path).strategies["buy_hold"]  # AAPL stays a member: buy-and-hold never sells
    assert not [f for f in default.fills if f["side"] == "sell"]


def test_a_stock_that_joined_later_is_outside_the_universe(tmp_path):
    """NVDA joined the Dow on 2024-11-08: in a 2019 test window it is not traded, and the baselines spread their
    weight over the real members instead of leaving NVDA's share in cash."""
    base = make_panel()
    rng = np.random.default_rng(9)
    nvda = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, len(base.index))))
    fields = {}
    for name, frame in base.fields.items():
        frame = frame.copy()
        frame.insert(len(SYMBOLS), "NVDA", nvda if name == "close" else np.r_[nvda[0], nvda[:-1]])
        fields[name] = frame
    panel = Panel("1D", fields)
    spec = make_spec(max_weight=1.0)
    task = first_test_task(spec, panel)
    result = run_fold(task, panel, tmp_path).strategies["buy_hold"]
    assert not [f for f in result.fills if f["symbol"] == "NVDA"]
    # fully invested among the 5 members after the first fill (not 5/6 invested with NVDA's sixth in cash)
    assert result.cash[5] / result.values[5] < 0.02
    final = run_fold(plan_folds(spec, panel, "run1", "s")[-1], panel, tmp_path)
    assert final.model_path is not None


def test_run_fold_refuses_a_train_window_that_reaches_the_test_window(tmp_path):
    panel, spec = make_panel(), make_spec()
    task = first_test_task(spec, panel)
    leaky = task.model_copy(update={"train_end": task.test_start + timedelta(days=30)})
    with pytest.raises(ValueError, match="training window ends after"):
        run_fold(leaky, panel, tmp_path)


@pytest.mark.parametrize("name", ["trend", "momentum_gbm", "ppo"])
def test_every_template_refuses_overlapping_training_data(name):
    panel = make_panel(400)
    spec = ExperimentSpec(template=name)
    train_end = panel.index[100]
    with pytest.raises(ValueError, match="reaches train_end"):
        TEMPLATES[name].fit(panel, spec, train_end)  # the panel runs past train_end
    with pytest.raises(ValueError, match="reaches train_end"):
        TEMPLATES[name].fit(panel, spec, panel.index[-1])  # the last bar itself is not before train_end


def test_run_fold_matches_run_walk_forward(tmp_path):
    panel, spec = make_panel(), make_spec(max_weight=1.0)
    task = first_test_task(spec, panel)
    traded = Panel("1D", {n: f[SYMBOLS] for n, f in panel.fields.items()})
    folds = make_folds(panel.index, spec.train_years, spec.test_months, spec.test_months)
    costs = CostModel(commission_bps=spec.commission_bps, slippage_bps=spec.slippage_bps)
    reference = run_walk_forward(
        {"trend": BASELINES["trend"], "buy_hold": BASELINES["buy-hold"]}, traded, folds, costs, 10_000.0, 252
    )
    result = run_fold(task, panel, tmp_path)
    for name in ("trend", "buy_hold"):
        expected = reference.fold_results[name][0].equity.to_numpy()
        np.testing.assert_allclose(result.strategies[name].values, expected, rtol=1e-9, atol=0)
        assert result.strategies[name].trades == len(reference.fold_results[name][0].trades)


def test_module_exports_one_window_path():
    from investiq.backtest import walkforward

    assert fold_module._run_window is walkforward._run_window
