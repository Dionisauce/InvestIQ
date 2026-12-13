import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from investiq.cli import app
from investiq.data.dataset import Panel, save_panel

runner = CliRunner()


def tiny_panel() -> Panel:
    index = pd.bdate_range(
        "2020-01-01", "2022-12-30", name="t", tz="America/New_York"
    )  # daily bars start at New York midnight
    rng = np.random.default_rng(1)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (len(index), 4)), axis=0)),
        index=index,
        columns=["AAA", "BBB", "CCC", "DIA"],
    )
    return Panel(
        "1D", {"open": close.shift(1).bfill(), "high": close, "low": close, "close": close, "volume": close * 0 + 1.0}
    )


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_panel(tiny_panel(), tmp_path / "data")
    return tmp_path


def write_spec(workdir, **fields):
    path = workdir / "spec.json"
    path.write_text(json.dumps({"template": "trend", "train_years": 1, "test_months": 6, **fields}))
    return path


def test_run_end_to_end(workdir):
    spec = write_spec(workdir, params={"lookback": 60}, rebalance="weekly")
    result = runner.invoke(app, ["run", str(spec), "--data-dir", str(workdir / "data"), "--out", str(workdir / "out")])
    assert result.exit_code == 0, result.output
    (run,) = (workdir / "out").iterdir()
    assert str(run) in result.output
    for name in ("config.json", "metrics.json", "metrics.md", "folds.md", "equity.png", "spec.json"):
        assert (run / name).is_file(), name
    metrics = json.loads((run / "metrics.json").read_text())
    assert {"candidate", "buy-hold", "rebalance", "trend"} <= set(metrics)
    assert "excess_cagr" in metrics["candidate"]  # DIA is the benchmark
    config = json.loads((run / "config.json").read_text())["config"]
    assert config["spec"]["params"] == {"lookback": 60} and config["spec"]["rebalance"] == "weekly"
    assert json.loads((run / "spec.json").read_text())["template"] == "trend"


def test_run_restricts_to_start_and_end(workdir):
    spec = write_spec(workdir, start="2020-06-01", end="2022-06-30")
    result = runner.invoke(app, ["run", str(spec), "--data-dir", str(workdir / "data"), "--out", str(workdir / "out")])
    assert result.exit_code == 0, result.output
    (run,) = (workdir / "out").iterdir()
    folds = (run / "folds.md").read_text()
    assert "2021-06-01T" in folds  # the first test window starts one training year after `start`
    assert "2022-12" not in folds  # the panel runs to 2022-12-30; `end` cut the last fold


def test_run_refuses_an_invalid_spec(workdir):
    spec = write_spec(workdir, slippage_bps=0)
    result = runner.invoke(app, ["run", str(spec), "--data-dir", str(workdir / "data"), "--out", str(workdir / "out")])
    assert result.exit_code == 1 and "slippage_bps" in result.output
    assert not (workdir / "out").exists()


def test_run_refuses_symbols_missing_from_the_panel(workdir):
    spec = write_spec(workdir, symbols=["AAPL", "MSFT", "JPM", "KO", "WMT"])
    result = runner.invoke(app, ["run", str(spec), "--data-dir", str(workdir / "data"), "--out", str(workdir / "out")])
    assert result.exit_code == 1 and "not in the panel" in result.output


def test_run_without_a_panel_fails_cleanly(workdir):
    result = runner.invoke(app, ["run", str(write_spec(workdir)), "--data-dir", str(workdir / "nodata")])
    assert result.exit_code == 1 and "features build" in result.output
