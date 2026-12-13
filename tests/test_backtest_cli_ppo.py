"""`investiq backtest --strategies ...,ppo` and `investiq train ppo` on a tiny saved panel."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from investiq.cli import app
from investiq.data.dataset import Panel, save_panel
from investiq.strategies.ppo import PPOStrategy

runner = CliRunner()


def tiny_panel() -> Panel:
    index = pd.bdate_range("2020-01-01", "2022-12-30", name="t")
    rng = np.random.default_rng(1)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (len(index), 3)), axis=0)),
        index=index,
        columns=["AAA", "BBB", "SPY"],
    )
    open_ = close.shift(1).fillna(close.iloc[0])
    return Panel("1D", {"open": open_, "high": close, "low": close, "close": close, "volume": close * 0 + 1.0})


@pytest.fixture
def saved_panel(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INVESTIQ_DATA_DIR", str(tmp_path / "data"))
    save_panel(tiny_panel(), tmp_path / "data")
    return tmp_path


def test_backtest_with_ppo_exits_0_and_reports_ppo(saved_panel):
    args = ["backtest", "--strategies", "buy-hold,ppo", "--symbols", "AAA,BBB", "--train-years", "1",
            "--ppo-timesteps", "256", "--seed", "4"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "ppo" in result.output and "buy-hold" in result.output
    (run,) = (saved_panel / "reports").iterdir()
    config = json.loads((run / "config.json").read_text())["config"]
    assert config["ppo_timesteps"] == 256 and config["seed"] == 4
    assert "ppo" in json.loads((run / "metrics.json").read_text())


def test_ppo_can_be_the_gate_candidate(saved_panel):
    args = ["backtest", "--strategies", "buy-hold,ppo", "--candidate", "ppo", "--max-drawdown", "0.99",
            "--train-years", "1", "--ppo-timesteps", "256"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "G2 " in result.output and "ppo" in (next((saved_panel / "reports").iterdir()) / "gate.md").read_text()


def test_bad_ppo_timesteps_exit_2_before_any_run(saved_panel):
    result = runner.invoke(app, ["backtest", "--strategies", "ppo", "--ppo-timesteps", "0"])
    assert result.exit_code == 2
    assert not (saved_panel / "reports").exists()


def test_train_ppo_writes_a_loadable_run_folder_under_models(saved_panel):
    args = ["train", "ppo", "--symbols", "AAA,BBB", "--timeframe", "1D", "--start", "2020-03-01",
            "--end", "2021-03-01", "--timesteps", "128", "--seed", "2"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    (run,) = (saved_panel / "models").iterdir()
    assert run.name.endswith("-ppo") and run.name in result.output
    for name in ("model.zip", "vecnormalize.pkl", "ppo_config.json", "config.json"):
        assert (run / name).is_file(), name
    record = json.loads((run / "config.json").read_text())["config"]
    assert record["symbols"] == ["AAA", "BBB"] and record["timesteps"] == 128 and record["seed"] == 2
    strategy = PPOStrategy.load(run)
    weights = strategy.target_weights(tiny_panel().fields["close"][["AAA", "BBB"]])
    assert weights.iloc[25:].notna().all().all()
    assert record["bars"] == len(pd.bdate_range("2020-03-01", "2021-02-28"))  # end is exclusive


class _Untrained:
    def save(self, path):
        pass


def test_train_ppo_passes_the_costs_into_the_config(saved_panel, monkeypatch):
    from investiq.strategies import ppo

    seen = []
    monkeypatch.setattr(ppo, "train_ppo", lambda open_, close, config: seen.append(config) or _Untrained())
    base = ["train", "ppo", "--symbols", "AAA", "--timesteps", "10"]

    assert runner.invoke(app, [*base, "--slippage-bps", "12", "--commission-bps", "3"]).exit_code == 0
    assert runner.invoke(app, base).exit_code == 0
    assert (seen[0].costs.slippage_bps, seen[0].costs.commission_bps) == (12.0, 3.0)
    assert (seen[1].costs.slippage_bps, seen[1].costs.commission_bps) == (5.0, 0.0)  # same defaults as backtest
    record = json.loads(next((saved_panel / "models").glob("*-ppo")).joinpath("config.json").read_text())["config"]
    assert "slippage_bps" in record and "commission_bps" in record


@pytest.mark.parametrize(
    "args",
    [["--symbols", "ZZZ"], ["--start", "2023-01-01"], ["--start", "2020-03-01", "--end", "2020-03-05"]],
)
def test_train_ppo_unusable_inputs_exit_1_without_a_run(saved_panel, args):
    result = runner.invoke(app, ["train", "ppo", "--timesteps", "64", *args])
    assert result.exit_code == 1, result.output
    assert not (saved_panel / "models").exists()


def test_train_ppo_bad_date_exits_2(saved_panel):
    assert runner.invoke(app, ["train", "ppo", "--start", "yesterday-ish"]).exit_code == 2


def test_help_lists_the_ppo_options():
    out = runner.invoke(app, ["backtest", "--help"], terminal_width=200).output
    assert "--ppo-timesteps" in out and "--seed" in out
    out = runner.invoke(app, ["train", "ppo", "--help"], terminal_width=200).output
    for option in ("--symbols", "--timeframe", "--start", "--end", "--timesteps", "--seed", "--slippage-bps",
                   "--commission-bps"):  # fmt: skip
        assert option in out


def test_model_run_dirs_are_git_ignored():
    paths = ["models/20250101T000000Z-abc1234-ppo/model.zip", "models/20250101T000000Z-abc1234-ppo/vecnormalize.pkl"]
    done = subprocess.run(["git", "check-ignore", *paths], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0 and len(done.stdout.split()) == len(paths)
