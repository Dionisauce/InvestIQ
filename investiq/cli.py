"""Command line entry point: `investiq data|features|train|backtest|trade`.

Heavy imports (torch, stable-baselines3, tensorflow) happen inside the commands, so `--help` stays fast
and works without the `research` extra.
"""

from enum import Enum

import typer

app = typer.Typer(help="InvestIQ: data, features, training and trading commands.", no_args_is_help=True)
data_app = typer.Typer(help="Download historical data from Alpaca.", no_args_is_help=True)
features_app = typer.Typer(help="Build technical-indicator datasets.", no_args_is_help=True)
train_app = typer.Typer(help="Train and evaluate models.", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(features_app, name="features")
app.add_typer(train_app, name="train")


class Dataset(str, Enum):
    aapl = "aapl"
    djia = "djia"


@data_app.command("download")
def data_download() -> None:
    """Download AAPL and DJIA bars from Alpaca into data/raw (needs API keys in .env)."""
    from investiq.data.download import download_all

    download_all()


@features_app.command("build")
def features_build() -> None:
    """Compute indicators from data/raw into data/processed."""
    from investiq.data.build import build_all

    build_all()


def _train(name: str, dataset: Dataset) -> None:
    from investiq.train.experiments import run_experiment

    run_experiment(name, dataset.value)


_DATASET_OPTION = typer.Option(Dataset.aapl, help="Dataset to train on.")


@train_app.command("lstm")
def train_lstm(dataset: Dataset = _DATASET_OPTION) -> None:
    """Train the LSTM price model (needs `uv sync --extra research`)."""
    try:
        _train("lstm", dataset)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in {"tensorflow", "keras", "sklearn", "joblib"}:
            typer.echo("The LSTM needs the research extra: uv sync --extra research", err=True)
            raise typer.Exit(1) from exc
        raise


@train_app.command("ppo-window")
def train_ppo_window(dataset: Dataset = _DATASET_OPTION) -> None:
    """Train PPO on a sliding window of prices."""
    _train("ppo-window", dataset)


@train_app.command("ppo-indicators")
def train_ppo_indicators(dataset: Dataset = _DATASET_OPTION) -> None:
    """Train PPO on technical indicators."""
    _train("ppo-indicators", dataset)


@train_app.command("ppo-multi")
def train_ppo_multi(dataset: Dataset = _DATASET_OPTION) -> None:
    """Train PPO on several stocks at once."""
    _train("ppo-multi", dataset)


@app.command()
def backtest() -> None:
    """Run a backtest (not implemented yet)."""
    typer.echo("backtest: not implemented yet (task 2.x)", err=True)
    raise typer.Exit(2)


@app.command()
def trade(
    i_understand_live: bool = typer.Option(False, "--i-understand-live", help="Required to trade with real money."),
) -> None:
    """Run the trading loop (not implemented yet). Checks the paper/live gate first."""
    from pydantic import ValidationError

    from investiq.settings import Settings, TradingNotAllowed, check_trading_allowed

    try:
        check_trading_allowed(Settings(), i_understand_live)
    except ValidationError as exc:
        reason = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        typer.echo(f"trade: refused: invalid settings: {reason}", err=True)
        raise typer.Exit(3) from exc
    except TradingNotAllowed as exc:
        typer.echo(f"trade: refused: {exc}", err=True)
        raise typer.Exit(3) from exc
    typer.echo("trade: not implemented yet (task 3.x)", err=True)
    raise typer.Exit(2)
