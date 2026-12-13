"""Command line entry point: `investiq data|features|train|backtest|trade`.

Heavy imports (torch, stable-baselines3, tensorflow) happen inside the commands, so `--help` stays fast
and works without the `research` extra.
"""

from enum import Enum
from pathlib import Path

import typer

app = typer.Typer(help="InvestIQ: data, features, training and trading commands.", no_args_is_help=True)
data_app = typer.Typer(help="Download historical data from Alpaca.", no_args_is_help=True)
features_app = typer.Typer(help="Build technical-indicator datasets.", no_args_is_help=True)
train_app = typer.Typer(help="Train and evaluate models.", no_args_is_help=True)
live_app = typer.Typer(help="Operate the live trading bot.", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(features_app, name="features")
app.add_typer(train_app, name="train")
spec_app = typer.Typer(help="Experiment spec tools.", no_args_is_help=True)
app.add_typer(live_app, name="live")
app.add_typer(spec_app, name="spec")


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


@train_app.command("ppo")
def train_ppo_command(
    symbols: str = typer.Option(
        None, "--symbols", help="Comma-separated tickers (default: every symbol in the panel)."
    ),
    timeframe: Timeframe = typer.Option(Timeframe.daily, "--timeframe", help="Bar size of the panel."),
    start: str = typer.Option(None, "--start", help="First bar to train on (YYYY-MM-DD; default: the panel start)."),
    end: str = typer.Option(None, "--end", help="Train before this day (YYYY-MM-DD; default: the panel end)."),
    timesteps: int = typer.Option(200_000, "--timesteps", help="PPO environment steps."),
    seed: int = typer.Option(0, "--seed", help="Random seed."),
    slippage_bps: float = typer.Option(5.0, "--slippage-bps", help="Slippage per fill, in basis points."),
    commission_bps: float = typer.Option(
        0.0, "--commission-bps", help="Commission on traded notional, in basis points."
    ),
) -> None:
    """Train the PPO allocation policy on a date range of the processed panel; saves a run folder under models/."""
    import pandas as pd

    from investiq.backtest.registry import new_run
    from investiq.backtest.sim import CostModel
    from investiq.data.dataset import load_panel
    from investiq.settings import Settings
    from investiq.strategies.ppo import PPOConfig, train_ppo

    if timesteps < 1:
        raise typer.BadParameter("must be >= 1", param_hint="--timesteps")
    data_dir = Settings().data_dir
    try:
        panel = load_panel(data_dir, timeframe.value)
    except FileNotFoundError as exc:
        typer.echo(f"train ppo: {exc}", err=True)
        raise typer.Exit(1) from exc
    wanted = [s.upper() for s in _split(symbols)] or panel.symbols
    missing = sorted(set(wanted) - set(panel.symbols))
    if missing:
        typer.echo(f"train ppo: not in the panel: {', '.join(missing)}", err=True)
        raise typer.Exit(1)

    def bound(value: str | None, name: str) -> pd.Timestamp | None:
        if value is None:
            return None
        try:
            ts = pd.Timestamp(value)
        except ValueError as exc:
            raise typer.BadParameter(f"{value!r} is not a date", param_hint=name) from exc
        return ts if panel.index.tz is None or ts.tzinfo else ts.tz_localize(panel.index.tz)

    first, stop = bound(start, "--start"), bound(end, "--end")
    keep = pd.Series(True, index=panel.index)
    if first is not None:
        keep &= panel.index >= first
    if stop is not None:
        keep &= panel.index < stop
    open_, close = (panel.fields[name].loc[keep.to_numpy(), wanted] for name in ("open", "close"))
    costs = CostModel(commission_bps=commission_bps, slippage_bps=slippage_bps)
    config = PPOConfig(total_timesteps=timesteps, seed=seed, costs=costs)
    try:
        strategy = train_ppo(open_, close, config)
    except ValueError as exc:
        typer.echo(f"train ppo: {exc}", err=True)
        raise typer.Exit(1) from exc

    record = {
        "timeframe": timeframe.value, "symbols": wanted, "start": start, "end": end,
        "timesteps": timesteps, "seed": seed, "bars": len(close),
        "slippage_bps": slippage_bps, "commission_bps": commission_bps,
    }  # fmt: skip
    files = sorted((Path(data_dir) / "processed" / timeframe.value).glob("*.parquet"))
    run = new_run("ppo", record, data_dir, root=Path("models"), data_files=files)
    strategy.save(run.path)
    typer.echo(f"train ppo: {len(close)} bars, {len(wanted)} symbols, {timesteps} steps")
    typer.echo(f"run dir: {run.path}")


def _split(text: str | None) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()] if text else []


@app.command()
def backtest(
    timeframe: Timeframe = typer.Option(Timeframe.daily, "--timeframe", help="Bar size of the panel."),
    symbols: str = typer.Option(
        None, "--symbols", help="Comma-separated tickers to trade (default: every symbol in the panel)."
    ),
    strategies: str = typer.Option(
        "buy-hold,rebalance,trend", "--strategies", help="Comma-separated: buy-hold, rebalance, trend, ppo."
    ),
    benchmark: str = typer.Option(None, "--benchmark", help="Panel symbol to compare against (buy and hold)."),
    initial_cash: float = typer.Option(10_000.0, "--initial-cash", help="Cash at the start of every fold."),
    slippage_bps: float = typer.Option(5.0, "--slippage-bps", help="Slippage per fill, in basis points."),
    commission_bps: float = typer.Option(
        0.0, "--commission-bps", help="Commission on traded notional, in basis points."
    ),
    train_years: int = typer.Option(2, "--train-years", help="Length of each training window."),
    test_months: int = typer.Option(
        6, "--test-months", help="Length of each test window; folds step by the same amount."
    ),
    candidate: str = typer.Option(
        None, "--candidate", help="Strategy to check against gate G2; the other strategies are its baselines."
    ),
    max_drawdown: float = typer.Option(
        None, "--max-drawdown", help="G2 limit on the worst fold drawdown, as a fraction (0.25 = 25%)."
    ),
    ppo_timesteps: int = typer.Option(200_000, "--ppo-timesteps", help="PPO steps per fold (with --strategies ppo)."),
    seed: int = typer.Option(0, "--seed", help="PPO random seed (with --strategies ppo)."),
) -> None:
    """Walk-forward backtest of the baselines and PPO; writes a run folder under reports/."""
    import pandas as pd

    from investiq.backtest.gate import evaluate_g2
    from investiq.backtest.metrics import BARS_PER_YEAR
    from investiq.backtest.registry import new_run
    from investiq.backtest.report import write_report
    from investiq.backtest.sim import CostModel
    from investiq.backtest.walkforward import (
        STRATEGY_NAMES,
        folds_markdown,
        make_factories,
        make_folds,
        run_walk_forward,
    )
    from investiq.data.dataset import Panel, load_panel
    from investiq.settings import Settings

    names = _split(strategies)
    unknown = sorted(set(names) - set(STRATEGY_NAMES))
    if not names or unknown:
        raise typer.BadParameter(f"choose from {', '.join(STRATEGY_NAMES)}", param_hint="--strategies")
    if ppo_timesteps < 1:
        raise typer.BadParameter("must be >= 1", param_hint="--ppo-timesteps")
    if (candidate is None) != (max_drawdown is None):
        raise typer.BadParameter("--candidate and --max-drawdown go together", param_hint="--candidate")
    if candidate is not None and (candidate not in names or len(names) < 2):
        raise typer.BadParameter(
            "the candidate must be one of --strategies, with at least one other as baseline", param_hint="--candidate"
        )

    data_dir = Settings().data_dir
    try:
        panel = load_panel(data_dir, timeframe.value)
    except FileNotFoundError as exc:
        typer.echo(f"backtest: {exc}", err=True)
        raise typer.Exit(1) from exc
    wanted = [s.upper() for s in _split(symbols)] or panel.symbols
    requested = set(wanted) | ({benchmark.upper()} if benchmark else set())
    missing = sorted(requested - set(panel.symbols))
    if missing:
        typer.echo(f"backtest: not in the panel: {', '.join(missing)}", err=True)
        raise typer.Exit(1)
    bench = panel.fields["close"][benchmark.upper()] if benchmark else None
    traded = Panel(timeframe.value, {name: frame[wanted] for name, frame in panel.fields.items()})

    try:
        folds = make_folds(traded.index, train_years=train_years, test_months=test_months, step_months=test_months)
        costs = CostModel(commission_bps=commission_bps, slippage_bps=slippage_bps)
        result = run_walk_forward(
            make_factories(names, costs, initial_cash, ppo_timesteps, seed),
            traded,
            folds,
            costs,
            initial_cash,
            BARS_PER_YEAR[timeframe.value],
            bench,
        )
        decision = None
        if candidate is not None:
            decision = evaluate_g2(result, candidate, [n for n in names if n != candidate], max_drawdown)
    except ValueError as exc:
        typer.echo(f"backtest: {exc}", err=True)
        raise typer.Exit(1) from exc

    config = {
        "timeframe": timeframe.value, "symbols": wanted, "strategies": names, "benchmark": benchmark,
        "initial_cash": initial_cash, "slippage_bps": slippage_bps, "commission_bps": commission_bps,
        "train_years": train_years, "test_months": test_months, "candidate": candidate, "max_drawdown": max_drawdown,
        "ppo_timesteps": ppo_timesteps, "seed": seed,
    }  # fmt: skip
    files = sorted((Path(data_dir) / "processed" / timeframe.value).glob("*.parquet"))
    run = new_run("backtest", config, data_dir, data_files=files)
    write_report(result.stitched, result.stitched_metrics, run.path)
    (run.path / "folds.md").write_text(folds_markdown(result))
    if decision is not None:
        verdict = "PASS" if decision.passed else "FAIL"
        gate = f"G2 {verdict} for {candidate}\n\n" + "\n".join(f"- {r}" for r in decision.reasons) + "\n"
        (run.path / "gate.md").write_text(gate)

    first, last = pd.Timestamp(folds[0].test_start).date(), pd.Timestamp(folds[-1].test_end).date()
    typer.echo(f"backtest: {len(folds)} folds, test windows {first} .. {last}")
    typer.echo(f"run dir: {run.path}")
    typer.echo((run.path / "metrics.md").read_text())
    if decision is not None:
        typer.echo(gate)


@live_app.command("check-heartbeat")
def live_check_heartbeat(
    max_age_minutes: float = typer.Option(90.0, "--max-age-minutes", help="Alert when the heartbeat is older."),
) -> None:
    """Alert and exit 1 when the market is open and the trading loop's heartbeat is missing or stale (for cron)."""
    from datetime import timedelta

    from investiq.live import heartbeat as hb
    from investiq.live.notify import make_notifier, stale_heartbeat_message
    from investiq.settings import Settings

    if max_age_minutes <= 0:
        raise typer.BadParameter("must be > 0", param_hint="--max-age-minutes")
    settings = Settings()
    now = hb.utcnow()
    if not hb.market_is_open(now):
        typer.echo("check-heartbeat: market closed, nothing to check")
        return
    age = hb.Heartbeat(settings.data_dir / "live" / "heartbeat").age(now)
    if age is not None and age <= timedelta(minutes=max_age_minutes):
        typer.echo(f"check-heartbeat: ok, last beat {int(age.total_seconds() // 60)} min ago")
        return
    title, body = stale_heartbeat_message(age)
    make_notifier(settings).send("critical", title, body)
    typer.echo(f"check-heartbeat: {title}: {body}", err=True)
    raise typer.Exit(1)


def _refuse(command: str, message: str) -> typer.Exit:
    typer.echo(f"{command}: refused: {message}", err=True)
    return typer.Exit(3)


@app.command()
def trade(
    strategy: str = typer.Option("rebalance", "--strategy", help="buy-hold, rebalance, trend or ppo."),
    symbols: str = typer.Option(
        None, "--symbols", help="Comma-separated tickers to trade (all in RISK_ALLOWED_SYMBOLS)."
    ),
    weights: str = typer.Option(
        None, "--weights", help="SYMBOL=weight,... for buy-hold, rebalance or trend (default: equal)."
    ),
    model_dir: Path = typer.Option(
        None, "--model-dir", help="Run folder of a trained PPO model (with --strategy ppo)."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Decide and report the planned orders, submit nothing."),
    i_understand_live: bool = typer.Option(False, "--i-understand-live", help="Required to trade with real money."),
    poll_interval: float = typer.Option(60.0, "--poll-interval", help="Seconds between loop iterations."),
) -> None:
    """Run the trading loop until Ctrl-C or the kill switch. Exit 3 when the configuration does not allow it."""
    import logging

    from pydantic import ValidationError

    from investiq.live import runtime
    from investiq.settings import Settings, TradingNotAllowed, check_trading_allowed

    if strategy not in runtime.STRATEGIES:
        raise typer.BadParameter(f"choose from {', '.join(runtime.STRATEGIES)}", param_hint="--strategy")
    if poll_interval <= 0:
        raise typer.BadParameter("must be > 0", param_hint="--poll-interval")
    try:
        settings = Settings()
        check_trading_allowed(settings, i_understand_live)
    except ValidationError as exc:
        reason = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise _refuse("trade", f"invalid settings: {reason}") from exc
    except TradingNotAllowed as exc:
        raise _refuse("trade", str(exc)) from exc
    try:
        names = runtime.parse_symbols(symbols)
        engine = runtime.build_engine(
            settings,
            strategy_name=strategy,
            symbols=names,
            weights=runtime.parse_weights(weights, names),
            model_dir=model_dir,
            dry_run=dry_run,
            confirm_live=i_understand_live,
            poll_interval=poll_interval,
        )
    except runtime.Refused as exc:
        raise _refuse("trade", str(exc)) from exc
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    typer.echo(
        f"trade: {settings.trading_mode.upper()} | strategy {strategy} | symbols {','.join(names)} | "
        f"store {runtime.live_paths(settings).store} | {'DRY RUN, no orders sent' if dry_run else 'orders ARE sent'}"
    )
    if not engine.startup():
        reason = runtime.halt_reason_of(settings) or "startup refused"
        raise _refuse("trade", f"halted: {reason}; fix it, then `investiq live resume --yes`")
    try:
        engine.run()
    except KeyboardInterrupt:
        typer.echo("trade: stopped by Ctrl-C. No kill, no halt: open orders and positions are left as they are.")


@live_app.command("kill")
def live_kill(
    flatten: bool = typer.Option(False, "--flatten", help="Also close every open position."),
) -> None:
    """Kill switch: STOP file, cancel all open orders at the broker, halt the store, alert. Needs no running engine."""
    from investiq.live import runtime
    from investiq.settings import Settings

    problems = runtime.kill_switch(Settings(), flatten=flatten)
    typer.echo("kill: STOP file written, store halted, alert sent" + (" (flatten)" if flatten else ""))
    if problems:
        typer.echo("kill: NOT DONE at the broker: " + "; ".join(problems), err=True)
        typer.echo("kill: a running engine still cancels on its next tick; check the broker by hand.", err=True)
        raise typer.Exit(1)
    typer.echo("kill: all open orders cancelled" + (", all positions closed" if flatten else ""))


@live_app.command("resume")
def live_resume(
    yes: bool = typer.Option(False, "--yes", help="Confirm clearing the STOP file and the halt flag."),
) -> None:
    """Clear the STOP file and the halt flag. Does not start trading."""
    from investiq.live import runtime
    from investiq.settings import Settings

    if not yes:
        typer.echo("resume: refused: pass --yes to clear the STOP file and the halt flag", err=True)
        raise typer.Exit(1)
    cleared = runtime.resume(Settings())
    typer.echo("\n".join(f"resume: {c}" for c in cleared) if cleared else "resume: nothing to clear")
    typer.echo("resume: trading is not started; run `investiq trade` for that")


@live_app.command("status")
def live_status(
    broker: bool = typer.Option(False, "--broker", help="Also ask the broker for account and open orders."),
) -> None:
    """Show mode, halt, STOP file, heartbeat age, pending orders and last equity. Read-only."""
    from investiq.live import runtime
    from investiq.settings import Settings

    lines, ok = runtime.status_lines(Settings(), with_broker=broker)
    typer.echo("\n".join(lines))
    if not ok:
        raise typer.Exit(1)


@spec_app.command("schema")
def spec_schema(
    out: Path = typer.Option(
        Path("web/src/contract"), "--out", help="Folder for experiment.schema.json and templates.json."
    ),
) -> None:
    """Write the JSON contract the web app reads: the ExperimentSpec schema and the template list."""
    from investiq.experiments.spec import write_contract

    for path in write_contract(out):
        typer.echo(f"spec schema: wrote {path}")


@app.command()
def run(
    spec_json: Path = typer.Argument(..., help="ExperimentSpec JSON file."),
    data_dir: Path = typer.Option(Path("data"), "--data-dir", help="Folder with processed/1D."),
    out: Path = typer.Option(Path("reports"), "--out", help="Folder for run folders."),
) -> None:
    """Run one experiment spec as a walk-forward backtest; writes a run folder under --out."""
    import pandas as pd
    from pydantic import ValidationError

    from investiq.backtest.metrics import BARS_PER_YEAR
    from investiq.backtest.registry import new_run
    from investiq.backtest.report import write_report
    from investiq.backtest.sim import CostModel
    from investiq.backtest.walkforward import BASELINES, folds_markdown, make_folds, run_walk_forward
    from investiq.data.dataset import Panel, load_panel
    from investiq.data.universe import SESSION_TZ
    from investiq.experiments.spec import ExperimentSpec, engine_version
    from investiq.experiments.templates import TEMPLATES

    try:
        spec = ExperimentSpec.model_validate_json(spec_json.read_text())
    except ValidationError as exc:
        reason = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        typer.echo(f"run: invalid spec: {reason}", err=True)
        raise typer.Exit(1) from exc
    except OSError as exc:
        typer.echo(f"run: {exc}", err=True)
        raise typer.Exit(1) from exc
    try:
        panel = load_panel(data_dir, "1D")
    except FileNotFoundError as exc:
        typer.echo(f"run: {exc}", err=True)
        raise typer.Exit(1) from exc

    wanted = spec.symbols or [s for s in panel.symbols if s != "DIA"]
    missing = sorted(set(wanted) - set(panel.symbols))
    if missing:
        typer.echo(f"run: not in the panel: {', '.join(missing)}", err=True)
        raise typer.Exit(1)
    index = panel.index
    days = (
        (index.tz_localize("UTC") if index.tz is None else index).tz_convert(SESSION_TZ).tz_localize(None).normalize()
    )
    keep = days >= pd.Timestamp(spec.start)
    if spec.end is not None:
        keep &= days <= pd.Timestamp(spec.end)  # `end` is the last day included
    window = Panel("1D", {name: frame.loc[keep] for name, frame in panel.fields.items()})
    traded = Panel("1D", {name: frame[wanted] for name, frame in window.fields.items()})
    bench = "DIA" if "DIA" in panel.symbols else None
    template = TEMPLATES[spec.template]
    costs = CostModel(commission_bps=spec.commission_bps, slippage_bps=spec.slippage_bps)
    initial_cash = 10_000.0
    factories = {"candidate": lambda train: template.fit(train, spec), **BASELINES}
    try:
        folds = make_folds(
            traded.index, train_years=spec.train_years, test_months=spec.test_months, step_months=spec.test_months
        )
        # the benchmark is looked up in the window panel, which still has DIA
        result = run_walk_forward(
            factories, traded, folds, costs, initial_cash, BARS_PER_YEAR["1D"],
            window.fields["close"][bench] if bench else None,
        )  # fmt: skip
    except ValueError as exc:
        typer.echo(f"run: {exc}", err=True)
        raise typer.Exit(1) from exc

    config = {"spec": spec.model_dump(mode="json"), "engine_version": engine_version(), "initial_cash": initial_cash}
    files = sorted((Path(data_dir) / "processed" / "1D").glob("*.parquet"))
    run_dir = new_run("run", config, data_dir, root=out, data_files=files)
    write_report(result.stitched, result.stitched_metrics, run_dir.path)
    (run_dir.path / "folds.md").write_text(folds_markdown(result))
    (run_dir.path / "spec.json").write_text(spec.model_dump_json(indent=2) + "\n")
    typer.echo(f"run dir: {run_dir.path}")
