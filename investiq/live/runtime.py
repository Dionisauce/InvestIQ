"""Wiring of the live engine for the CLI (task 3.7): build it, and the operator commands kill, resume and status.

Everything here is plain functions so the CLI stays thin and tests can inject a fake broker, data source and notifier.
Files live under `<data_dir>/live`: `investiq.sqlite` (the store), `heartbeat` and `STOP` (the kill-switch file).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from investiq.live import heartbeat as hb
from investiq.live.engine import Engine
from investiq.live.errors import BrokerError
from investiq.live.heartbeat import Heartbeat
from investiq.live.notify import halt_message, make_notifier
from investiq.live.store import LiveStore, default_store_path
from investiq.risk.manager import RiskLimits, RiskManager
from investiq.strategies.baselines import BuyAndHold, PeriodicRebalance, TrendFilter

if TYPE_CHECKING:
    from investiq.live.notify import Notifier
    from investiq.live.types import Broker, DataSource
    from investiq.settings import Settings
    from investiq.strategies.base import Strategy

STRATEGIES = ("buy-hold", "rebalance", "trend", "ppo")
_WEIGHT_TOL = 1e-9


class Refused(Exception):
    """The bot must not start (or could not be built) with this configuration. The message says why."""


@dataclass(frozen=True)
class LivePaths:
    store: Path
    heartbeat: Path
    stop: Path


def live_paths(settings: Settings) -> LivePaths:
    folder = Path(settings.data_dir) / "live"
    return LivePaths(default_store_path(settings.data_dir), folder / "heartbeat", folder / "STOP")


def parse_symbols(text: str | None) -> list[str]:
    symbols = [s.strip().upper() for s in text.split(",") if s.strip()] if text else []
    if not symbols:
        raise Refused("--symbols is required (comma-separated tickers)")
    if len(set(symbols)) != len(symbols):
        raise Refused("--symbols lists a ticker twice")
    return symbols


def parse_weights(text: str | None, symbols: list[str]) -> dict[str, float] | None:
    """`AAPL=0.5,MSFT=0.5` -> {"AAPL": 0.5, "MSFT": 0.5}. None when not given."""
    if not text:
        return None
    weights: dict[str, float] = {}
    for part in text.split(","):
        name, sep, value = part.partition("=")
        name = name.strip().upper()
        try:
            weight = float(value)
        except ValueError:
            weight = float("nan")
        if not sep or not name or not weight >= 0:
            raise Refused(f"--weights: {part.strip()!r} is not SYMBOL=weight with weight >= 0")
        if name in weights:
            raise Refused(f"--weights lists {name} twice")
        weights[name] = weight
    unknown = sorted(set(weights) - set(symbols))
    if unknown:
        raise Refused(f"--weights names symbols not in --symbols: {', '.join(unknown)}")
    if sum(weights.values()) > 1 + _WEIGHT_TOL:
        raise Refused("--weights must sum to at most 1")
    return weights


def _load_ppo(model_dir: Path) -> Strategy:
    from investiq.strategies.ppo import PPOStrategy  # torch and stable-baselines3 load only for this strategy

    return PPOStrategy.load(model_dir)


def make_strategy(name: str, symbols: list[str], weights: dict[str, float] | None, model_dir: Path | None) -> Strategy:
    if name not in STRATEGIES:
        raise Refused(f"unknown strategy {name!r}; choose from {', '.join(STRATEGIES)}")
    if name == "ppo":
        if model_dir is None:
            raise Refused("--strategy ppo needs --model-dir")
        if weights is not None:
            raise Refused("--weights does not apply to --strategy ppo")
        try:
            strategy = _load_ppo(model_dir)
        except (OSError, ValueError, KeyError) as exc:
            raise Refused(f"cannot load the model in {model_dir}: {type(exc).__name__}: {exc}") from exc
        if list(strategy.symbols) != symbols:
            raise Refused(
                f"the model was trained on {', '.join(strategy.symbols)}; --symbols must be exactly these, same order"
            )
        return strategy
    if model_dir is not None:
        raise Refused("--model-dir only applies to --strategy ppo")
    if name == "buy-hold":
        return BuyAndHold(weights or {s: 1.0 / len(symbols) for s in symbols})
    if name == "trend":
        return TrendFilter(weights)
    return PeriodicRebalance(weights)


def _make_broker(settings: Settings, confirm_live: bool) -> Broker:
    from investiq.live.broker_alpaca import AlpacaBroker

    return AlpacaBroker(settings, confirm_live=confirm_live)


def _make_data(settings: Settings) -> DataSource:
    from investiq.live.data_alpaca import AlpacaDataSource

    return AlpacaDataSource(settings)


def build_engine(
    settings: Settings,
    *,
    strategy_name: str,
    symbols: list[str],
    weights: dict[str, float] | None = None,
    model_dir: Path | None = None,
    dry_run: bool = False,
    confirm_live: bool = False,
    poll_interval: float = 60,
    broker: Broker | None = None,
    data: DataSource | None = None,
    notifier: Notifier | None = None,
) -> Engine:
    """Wire the engine. Raises `Refused` when it must not start. Injected parts replace the Alpaca ones."""
    paths = live_paths(settings)
    if paths.stop.exists():
        raise Refused(f"{paths.stop} exists (kill switch was used); run `investiq live resume --yes` first")
    try:
        limits = RiskLimits.from_settings(settings)  # required in paper mode too: same path as live
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    outside = [s for s in symbols if s not in limits.allowed_symbols]
    if outside:
        raise Refused(f"not in RISK_ALLOWED_SYMBOLS: {', '.join(outside)}")
    strategy = make_strategy(strategy_name, symbols, weights, model_dir)
    try:
        broker = broker or _make_broker(settings, confirm_live)
        data = data or _make_data(settings)
    except BrokerError as exc:
        raise Refused(str(exc)) from exc
    return Engine(
        broker,
        data,
        strategy,
        RiskManager(limits),
        LiveStore(paths.store),
        notifier or make_notifier(settings),
        Heartbeat(paths.heartbeat),
        symbols=symbols,
        stop_file=paths.stop,
        poll_interval=poll_interval,
        dry_run=dry_run,
    )


def halt_reason_of(settings: Settings) -> str | None:
    """The store's halt reason, or None when not halted or when there is no store yet."""
    path = live_paths(settings).store
    if not path.exists():
        return None
    store = LiveStore(path)
    try:
        return store.halted()
    finally:
        store.close()


def kill_switch(
    settings: Settings, *, flatten: bool, broker: Broker | None = None, notifier: Notifier | None = None
) -> list[str]:
    """Stop everything now, whether or not an engine is running. Returns the problems met (empty when all went well).

    Order: the STOP file (a running engine kills itself on its next tick), the halt flag (nothing trades again), then
    the broker directly (cancel all orders, with `flatten` also close all positions), then a critical alert. A failing
    step does not skip the later ones.
    """
    paths = live_paths(settings)
    paths.stop.parent.mkdir(parents=True, exist_ok=True)
    paths.stop.write_text("flatten" if flatten else "stop")
    reason = "kill switch: " + ("flatten" if flatten else "stop")
    store = LiveStore(paths.store)
    try:
        store.set_halted(reason)
    finally:
        store.close()

    problems: list[str] = []
    try:
        # confirm_live is True: a live kill must not need the flag that starting live needs.
        broker = broker or _make_broker(settings, True)
        broker.cancel_all_orders()
        if flatten:
            broker.close_all_positions()
    except BrokerError as exc:
        problems.append(f"broker: {type(exc).__name__}: {exc}")

    title, body = halt_message(reason)
    if problems:
        body += "\nNOT DONE: " + "; ".join(problems)
    (notifier or make_notifier(settings)).send("critical", title, body)
    return problems


def resume(settings: Settings) -> list[str]:
    """Remove the STOP file and clear the halt flag. Returns what was cleared. Does not start trading."""
    paths = live_paths(settings)
    cleared = []
    if paths.stop.exists():
        paths.stop.unlink()
        cleared.append(f"removed STOP file {paths.stop}")
    reason = halt_reason_of(settings)
    if reason is not None:
        store = LiveStore(paths.store)
        try:
            store.clear_halted()
        finally:
            store.close()
        cleared.append(f"cleared halt: {reason}")
    return cleared


def _minutes(age: timedelta) -> str:
    return f"{int(age.total_seconds() // 60)} min"


def status_lines(
    settings: Settings, *, broker: Broker | None = None, with_broker: bool = False
) -> tuple[list[str], bool]:
    """Read-only report and whether it is complete. Calls the broker only when `with_broker`."""
    paths = live_paths(settings)
    halted, pending, equity = None, 0, None
    if paths.store.exists():
        store = LiveStore(paths.store)
        try:
            halted = store.halted()
            pending = len(store.pending_orders())
            # shortcut: LiveStore has no accessor for the equity table, so read it directly; add one if that grows.
            equity = store._conn.execute(
                "SELECT timestamp, equity, cash FROM equity ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()
        finally:
            store.close()
    age = Heartbeat(paths.heartbeat).age(hb.utcnow())
    stop = f"present ({paths.stop.read_text().strip()})" if paths.stop.exists() else "no"
    snapshot = "none" if equity is None else f"equity {equity[1]:,.2f}, cash {equity[2]:,.2f} at {equity[0]}"
    lines = [
        f"mode: {settings.trading_mode.upper()}",
        f"halted: {'no' if halted is None else 'YES, ' + halted}",
        f"STOP file: {stop}",
        f"heartbeat: {'none' if age is None else _minutes(age) + ' ago'}",
        f"pending orders: {pending}",
        f"last equity snapshot: {snapshot}",
        f"store: {paths.store}",
    ]
    if not with_broker:
        return lines, True
    try:
        broker = broker or _make_broker(settings, True)  # confirm_live: status only reads
        account = broker.get_account()
        orders = broker.list_open_orders()
    except BrokerError as exc:
        return [*lines, f"broker: {type(exc).__name__}: {exc}"], False
    lines.append(
        f"broker account: equity {account.equity:,.2f}, cash {account.cash:,.2f}, {len(account.positions)} position(s)"
    )
    lines.append(f"broker open orders: {len(orders)}")
    lines += [f"  {o.side.upper()} {o.symbol} [{o.status}] {o.client_order_id}" for o in orders]
    return lines, True
