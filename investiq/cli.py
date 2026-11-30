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
def data_download(
    symbols: str = typer.Option(None, "--symbols", help="Comma-separated tickers (default: the DJIA list)."),
    start: str = typer.Option("2017-01-01", "--start", help="First day to download (YYYY-MM-DD)."),
) -> None:
    """Re-download adjusted 30-minute SIP bars into data/bars/30Min, one Parquet file per symbol (needs API keys)."""
    import pandas as pd

    from investiq.data.bars import MissingApiKeys
    from investiq.data.download import DJIA_SYMBOLS, refresh_all
    from investiq.settings import Settings

    try:
        pd.Timestamp(start)
    except ValueError as exc:
        raise typer.BadParameter(f"{start!r} is not a date", param_hint="--start") from exc
    names = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else DJIA_SYMBOLS
    if not names:
        raise typer.BadParameter("no symbols given", param_hint="--symbols")
    try:
        _, failed = refresh_all(names, Settings(), start=start)
    except MissingApiKeys as exc:
        typer.echo(f"data download: {exc}", err=True)
        raise typer.Exit(1) from exc
    if failed:
        typer.echo(f"data download: failed: {', '.join(failed)}", err=True)
        raise typer.Exit(1)


@data_app.command("download-legacy")
def data_download_legacy() -> None:
    """Old pipeline: AAPL and DJIA 1H/1D bars into data/raw as CSV (needs API keys in .env)."""
    from investiq.data.download import download_all

    download_all()


class Timeframe(str, Enum):
    hourly = "1H"
    daily = "1D"


@features_app.command("build")
def features_build(
    symbols: str = typer.Option(None, "--symbols", help="Comma-separated tickers (default: the DJIA list)."),
    timeframe: Timeframe = typer.Option(Timeframe.hourly, "--timeframe", help="Bar size of the dataset."),
) -> None:
    """Build the point-in-time dataset from data/bars into data/processed/<timeframe> (no backfill)."""
    from investiq.data.dataset import build_panel, gap_report, save_panel
    from investiq.data.download import DJIA_SYMBOLS
    from investiq.settings import Settings

    names = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else DJIA_SYMBOLS
    if not names:
        raise typer.BadParameter("no symbols given", param_hint="--symbols")
    data_dir = Settings().data_dir
    try:
        panel = build_panel(names, data_dir, timeframe.value)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"features build: {exc}", err=True)
        raise typer.Exit(1) from exc
    folder = save_panel(panel, data_dir)
    gaps = gap_report(panel)
    typer.echo(
        f"features build: {len(panel.symbols)} symbols, {len(panel.index)} {timeframe.value} bars "
        f"({panel.index[0]} .. {panel.index[-1]}), {len(panel.fields)} fields -> {folder}"
    )
    typer.echo(f"gaps longer than 1 bar: {len(gaps)} in {gaps['symbol'].nunique()} symbols")
    for symbol, count in gaps.groupby("symbol")["bars_missing"].agg(["count", "sum"]).iterrows():
        typer.echo(f"  {symbol}: {int(count['count'])} gaps, {int(count['sum'])} bars missing")


@features_app.command("build-legacy")
def features_build_legacy() -> None:
    """Old pipeline: compute indicators from data/raw CSV into data/processed (backfills; do not use for new work)."""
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
