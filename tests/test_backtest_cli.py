import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from investiq.cli import app
from investiq.data.dataset import Panel, save_panel

runner = CliRunner()


def tiny_panel() -> Panel:
    index = pd.bdate_range("2020-01-01", "2023-06-30", name="t")
    rng = np.random.default_rng(1)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (len(index), 3)), axis=0)),
        index=index,
        columns=["AAA", "BBB", "SPY"],
    )
    open_ = close.shift(1).fillna(close.iloc[0])
    return Panel("1D", {"open": open_, "high": close, "low": close, "close": close, "volume": close * 0 + 1.0})


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INVESTIQ_DATA_DIR", str(tmp_path / "data"))
    return tmp_path


@pytest.fixture
def saved_panel(workdir):
    save_panel(tiny_panel(), workdir / "data")
    return workdir


def run_dirs(root):
    return sorted((root / "reports").iterdir())


def test_backtest_end_to_end(saved_panel):
    result = runner.invoke(app, ["backtest", "--timeframe", "1D", "--benchmark", "SPY", "--symbols", "AAA,BBB"])
    assert result.exit_code == 0, result.output
    (run,) = run_dirs(saved_panel)
    for name in ("config.json", "metrics.json", "metrics.md", "folds.md", "equity.png", "drawdown.png"):
        assert (run / name).is_file(), name
    assert str(run) in result.output or run.name in result.output
    assert "buy-hold" in result.output and "trend" in result.output
    config = json.loads((run / "config.json").read_text())
    assert config["config"]["symbols"] == ["AAA", "BBB"]
    assert config["config"]["benchmark"] == "SPY"
    assert len(config["data_hash"]) == 64
    assert len(json.loads((run / "metrics.json").read_text())) == 3
    assert "| fold | strategy |" in (run / "folds.md").read_text()
    assert not (run / "gate.md").exists()


def test_two_runs_on_the_same_data_have_the_same_data_hash_and_metrics(saved_panel):
    for _ in range(2):
        assert runner.invoke(app, ["backtest"]).exit_code == 0
    first, second = run_dirs(saved_panel)
    hashes = [json.loads((d / "config.json").read_text())["data_hash"] for d in (first, second)]
    assert hashes[0] == hashes[1]
    assert (first / "metrics.json").read_text() == (second / "metrics.json").read_text()
    assert (first / "folds.md").read_text() == (second / "folds.md").read_text()


def test_candidate_runs_gate_g2(saved_panel):
    args = ["backtest", "--strategies", "buy-hold,trend", "--candidate", "trend", "--max-drawdown", "0.9"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "G2 " in result.output and "Sharpe rule" in result.output and "Drawdown rule" in result.output
    (run,) = run_dirs(saved_panel)
    assert "Sharpe rule" in (run / "gate.md").read_text()


def test_missing_panel_exits_1_with_a_message(workdir):
    result = runner.invoke(app, ["backtest"])
    assert result.exit_code == 1
    assert "features build" in result.output
    assert not (workdir / "reports").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--strategies", "nope"],
        ["--candidate", "trend"],  # no --max-drawdown
        ["--max-drawdown", "0.2"],  # no --candidate
        ["--candidate", "buy-hold", "--max-drawdown", "0.2", "--strategies", "buy-hold"],  # no baseline
        ["--candidate", "nope", "--max-drawdown", "0.2"],
    ],
)
def test_bad_options_exit_2_before_any_run(saved_panel, args):
    result = runner.invoke(app, ["backtest", *args])
    assert result.exit_code == 2
    assert not (saved_panel / "reports").exists()


@pytest.mark.parametrize("args", [["--symbols", "ZZZ"], ["--benchmark", "ZZZ"], ["--train-years", "5"]])
def test_unusable_inputs_exit_1_without_creating_a_run(saved_panel, args):
    result = runner.invoke(app, ["backtest", *args])
    assert result.exit_code == 1, result.output
    assert not (saved_panel / "reports").exists()


def test_help_lists_the_options():
    result = runner.invoke(app, ["backtest", "--help"], terminal_width=200)
    assert result.exit_code == 0
    for option in (
        "--timeframe", "--symbols", "--strategies", "--benchmark", "--initial-cash", "--slippage-bps",
        "--commission-bps", "--train-years", "--test-months", "--candidate", "--max-drawdown",
    ):  # fmt: skip
        assert option in result.output
