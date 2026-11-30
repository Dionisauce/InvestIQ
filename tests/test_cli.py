import pytest
from typer.testing import CliRunner

from investiq.cli import app

runner = CliRunner()

SUBCOMMANDS = [
    ["data", "download"],
    ["features", "build"],
    ["train", "lstm"],
    ["train", "ppo-window"],
    ["train", "ppo-indicators"],
    ["train", "ppo-multi"],
    ["backtest"],
    ["trade"],
]


def test_help_lists_command_groups():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in ("data", "features", "train", "backtest", "trade"):
        assert name in result.output


@pytest.mark.parametrize("args", [["data"], ["features"], ["train"], *SUBCOMMANDS], ids=" ".join)
def test_subcommand_help(args):
    result = runner.invoke(app, [*args, "--help"])
    assert result.exit_code == 0


def test_backtest_not_implemented_exits_2():
    result = runner.invoke(app, ["backtest"])
    assert result.exit_code == 2
    assert "not implemented yet" in result.output
