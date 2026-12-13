"""Lambda entry points. Each takes a JSON-like `event` and returns JSON-like data; `api` returns a Function URL reply.

S3 layout (bucket `INVESTIQ_BUCKET`):
    data/snapshots/<id>/..., data/latest.json     daily data snapshots (`investiq.data.snapshot`)
    runs/<run_id>/folds/<k>.json                  one `FoldResult` per task
    runs/<run_id>/model...                        the final model, as the template saved it
    runs/<run_id>/report.full.json, report_v1.json
    bots/<bot_id>.json                            deployed bot metadata
    forward/<bot_id>.json                         the bot's paper ledger (`BotState`)

Secrets and event ids are the only things logged; never a signature, a key or a request body.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import tempfile
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import boto3
import pandas as pd
from botocore.exceptions import ClientError
from pydantic import ValidationError

from investiq.backtest.sim import CostModel
from investiq.cloud.callback import post_event
from investiq.cloud.config import Config
from investiq.cloud.hmac_auth import HEADER, SignatureError, verify
from investiq.cloud.s3store import S3Store
from investiq.data.bars import make_client
from investiq.data.dataset import Panel
from investiq.data.download import refresh_all, refresh_symbols
from investiq.data.snapshot import build_snapshot, load_snapshot, new_session_available
from investiq.data.universe import SESSION_TZ, members_on
from investiq.experiments.aggregate import aggregate
from investiq.experiments.fold import FoldResult, FoldTask, constrain, members_at, plan_folds, run_fold
from investiq.experiments.spec import ExperimentSpec
from investiq.experiments.templates import INDEX_ETF, TEMPLATES, traded_symbols
from investiq.forward.ledger import BotState, catch_up, index_bot, new_bot
from investiq.settings import Settings

log = logging.getLogger(__name__)

INDEX_BOT = "index"
MAX_FAILED_MEMBERS = 3  # refresh: more current members than this failing fails the step
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")  # also a legal Step Functions execution name
DATA_DIR = Path(tempfile.gettempdir()) / "investiq-data"
_panels: dict[str, Panel] = {}  # per container: the last snapshot panel, by snapshot id


class BadRequest(Exception):
    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field, self.message = field, message


# ---------------------------------------------------------------- helpers


def _reply(status: int, body: dict) -> dict:
    return {"statusCode": status, "headers": {"content-type": "application/json"}, "body": json.dumps(body)}


def _today() -> date:
    return datetime.now(ZoneInfo(SESSION_TZ)).date()


def _store(config: Config, prefix: str = "") -> S3Store:
    return S3Store(config.bucket, prefix)


def _read_json(store: S3Store, key: str):
    return json.loads(store.read_bytes(key))


def _write_json(store: S3Store, key: str, document) -> None:
    store.write_bytes(key, json.dumps(document, sort_keys=True).encode())


def _panel(config: Config, snapshot_id: str) -> Panel:
    if snapshot_id not in _panels:
        _panels.clear()
        _panels[snapshot_id], _ = load_snapshot(_store(config, "data/"), snapshot_id)
    return _panels[snapshot_id]


def _check_id(field: str, value) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise BadRequest(field, f"{field} must be 1-64 letters, digits, '-' or '_'")
    return value


def _spec(raw, field: str = "spec") -> ExperimentSpec:
    if not isinstance(raw, dict):
        raise BadRequest(field, f"{field} must be an object")
    try:
        return ExperimentSpec.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        name = ".".join([field, *(str(p) for p in first["loc"])])
        raise BadRequest(name, first["msg"]) from exc


def _run_inputs(body: dict) -> tuple[str, ExperimentSpec, int, float | None]:
    run_id = _check_id("run_id", body.get("run_id"))
    spec = _spec(body.get("spec"))
    tries = body.get("tries")
    if isinstance(tries, bool) or not isinstance(tries, int) or tries < 1:
        raise BadRequest("tries", "tries must be an integer of 1 or more")
    variance = body.get("sharpe_variance")
    if variance is not None and (isinstance(variance, bool) or not isinstance(variance, (int, float)) or variance < 0):
        raise BadRequest("sharpe_variance", "sharpe_variance must be a number of 0 or more")
    return run_id, spec, tries, variance


# ---------------------------------------------------------------- health


def health(event: dict | None = None, context=None) -> dict:
    """Image smoke test: import the heavy dependencies and report their versions. No config, no AWS calls."""
    import platform

    import exchange_calendars  # noqa: F401
    import pyarrow  # noqa: F401
    import sklearn
    import stable_baselines3  # noqa: F401
    import torch

    from investiq.experiments.spec import engine_version

    return {
        "engine_version": engine_version(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "templates": sorted(TEMPLATES),
    }


# ---------------------------------------------------------------- api


def _start_run(config: Config, body: dict) -> dict:
    run_id, spec, tries, variance = _run_inputs(body)
    payload = {"run_id": run_id, "spec": spec.model_dump(mode="json"), "tries": tries, "sharpe_variance": variance}
    try:
        boto3.client("stepfunctions").start_execution(
            stateMachineArn=config.state_machine_arn, name=run_id, input=json.dumps(payload)
        )
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ExecutionAlreadyExists":
            raise
        log.info("run %s already started", run_id)  # idempotent: a repeat of the same run id is a success
    return _reply(202, {"run_id": run_id})


def _deploy_bot(config: Config, body: dict) -> dict:
    bot_id, run_id = _check_id("bot_id", body.get("bot_id")), _check_id("run_id", body.get("run_id"))
    if bot_id == INDEX_BOT:
        raise BadRequest("bot_id", f"'{INDEX_BOT}' is reserved for the index bot")
    if not isinstance(body.get("name"), str) or not body["name"].strip():
        raise BadRequest("name", "name must be a non-empty string")
    store = _store(config)
    key = f"bots/{bot_id}.json"
    if store.exists(key):
        meta = _read_json(store, key)
        if meta["run_id"] != run_id:
            return _reply(409, {"error": "bot_exists", "message": f"bot {bot_id} already belongs to another run"})
        return _reply(200, {"bot_id": bot_id, "deployed_on": meta["deployed_on"]})
    if not store.list(f"runs/{run_id}/model") or not store.exists(f"runs/{run_id}/report_v1.json"):
        return _reply(409, {"error": "run_not_ready", "message": f"run {run_id} has no model or report yet"})
    spec = _read_json(store, f"runs/{run_id}/report_v1.json")["spec"]
    meta = {
        "bot_id": bot_id,
        "run_id": run_id,
        "template": spec["template"],
        "spec": spec,
        "model_key": f"runs/{run_id}/model",
        "deployed_on": _today().isoformat(),
    }
    _write_json(store, key, meta)
    return _reply(200, {"bot_id": bot_id, "deployed_on": meta["deployed_on"]})


def _retire_bot(config: Config, body: dict) -> dict:
    bot_id = _check_id("bot_id", body.get("bot_id"))
    store, key = _store(config), f"bots/{bot_id}.json"
    if not store.exists(key):
        return _reply(404, {"error": "no_such_bot", "message": f"no bot {bot_id}"})
    meta = _read_json(store, key)
    if not meta.get("retired"):  # kept for history, never deleted
        _write_json(store, key, {**meta, "retired": True, "retired_on": _today().isoformat()})
    return _reply(200, {"bot_id": bot_id, "retired": True})


_ACTIONS = {"start_run": _start_run, "deploy_bot": _deploy_bot, "retire_bot": _retire_bot}


def api(event: dict, context=None) -> dict:
    """Function URL entry point: verify the signature first (401), only then parse the body."""
    config = Config.from_env()
    raw = event.get("body") or ""
    body = base64.b64decode(raw) if event.get("isBase64Encoded") else raw.encode()
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    try:
        verify(config.hmac_in(), body, headers.get(HEADER.lower()), int(time.time()))
    except SignatureError as exc:
        log.warning("refused request: %s", exc.code)
        return _reply(401, {"error": "unauthorized"})
    try:
        try:
            document = json.loads(body)
        except ValueError as exc:
            raise BadRequest("body", "body must be JSON") from exc
        if not isinstance(document, dict):
            raise BadRequest("body", "body must be a JSON object")
        action = _ACTIONS.get(document.get("action"))
        if action is None:
            raise BadRequest("action", f"action must be one of {', '.join(_ACTIONS)}")
        return action(config, document)
    except BadRequest as exc:
        return _reply(400, {"error": "invalid_request", "field": exc.field, "message": exc.message})


# ---------------------------------------------------------------- run path


def plan(event: dict, context=None) -> dict:
    """Plan the walk-forward windows on the latest snapshot."""
    config = Config.from_env()
    run_id, spec, tries, variance = _run_inputs(event)
    _, manifest = load_snapshot(_store(config, "data/"), "latest")
    panel = _panel(config, manifest.snapshot_id)
    tasks = plan_folds(spec, panel, run_id, manifest.snapshot_id)
    return {
        "run_id": run_id,
        "data_snapshot": manifest.snapshot_id,
        "tries": tries,
        "sharpe_variance": variance,
        "tasks": [t.model_dump(mode="json") for t in tasks],
    }


def _upload_tree(store: S3Store, root: Path, prefix: str) -> None:
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        store.write_bytes(prefix + path.relative_to(root).as_posix(), path.read_bytes())


def fold(event: dict, context=None) -> dict:
    """Run one `FoldTask`; a final task also uploads the model."""
    config = Config.from_env()
    task = FoldTask.model_validate(event)
    store = _store(config)
    panel = _panel(config, task.data_snapshot)
    with tempfile.TemporaryDirectory() as tmp:
        result = run_fold(task, panel, Path(tmp))
        if task.kind == "final":
            _upload_tree(store, Path(tmp) / task.run_id, f"runs/{task.run_id}/")
            result = result.model_copy(update={"model_path": f"runs/{task.run_id}/model"})
    key = f"runs/{task.run_id}/folds/{task.k}.json"
    store.write_bytes(key, result.model_dump_json().encode())
    post_event(
        config,
        "run_progress",
        {"run_id": task.run_id, "k": task.k, "kind": task.kind, "status": "done"},
        f"{task.run_id}-fold-{task.k}",
    )
    return {"k": task.k, "kind": task.kind, "key": key}


def aggregate_run(event: dict, context=None) -> dict:
    """Fold every window result into the report, store the full and the compact form, tell the web app."""
    config = Config.from_env()
    run_id, spec, tries, variance = _run_inputs(event)
    store = _store(config)
    results = [FoldResult.model_validate_json(store.read_bytes(r["key"])) for r in event["results"]]
    report = aggregate(spec, results, run_id, event["data_snapshot"], tries, variance)
    compact = report.compact()
    store.write_bytes(f"runs/{run_id}/report.full.json", report.to_json().encode())
    store.write_bytes(f"runs/{run_id}/report_v1.json", compact.to_json().encode())
    post_event(config, "run_done", {"run_id": run_id, "report": json.loads(compact.to_json())}, f"{run_id}-done")
    return {"run_id": run_id, "report_key": f"runs/{run_id}/report_v1.json"}


_REASONS = (
    ("no folds", "The data is shorter than one training window plus one test window; widen the dates or shorten them."),
    ("no test windows", "The data is shorter than one training window plus one test window; widen the dates."),
)
_GENERIC_REASON = "Training failed; this run does not count against your quota."


def run_failed(event: dict, context=None) -> dict:
    """The Step Functions catch: a plain-language reason for the web app, never the raw error."""
    config = Config.from_env()
    run_id = _check_id("run_id", event.get("run_id"))
    text = f"{event.get('error', '')} {event.get('cause', '')}".lower()
    reason = next((sentence for needle, sentence in _REASONS if needle in text), _GENERIC_REASON)
    log.error("run %s failed: %s", run_id, event.get("error"))
    post_event(config, "run_failed", {"run_id": run_id, "reason": reason}, f"{run_id}-failed")
    return {"run_id": run_id, "reason": reason}


# ---------------------------------------------------------------- daily path


def _bots(store: S3Store) -> dict[str, dict]:
    return {
        key[len("bots/") : -len(".json")]: _read_json(store, key)
        for key in store.list("bots/")
        if key.endswith(".json")
    }


def refresh(event: dict, context=None) -> dict:
    """Download the day's bars; when a new session exists, write a snapshot and name the bots to step."""
    config = Config.from_env()
    os.environ["APCA_API_KEY_ID"] = config.secret("alpaca_key_id")
    os.environ["APCA_API_SECRET_KEY"] = config.secret("alpaca_secret")
    os.environ["INVESTIQ_DATA_DIR"] = str(DATA_DIR)
    settings = Settings(_env_file=None)
    symbols = refresh_symbols()
    _, failed = refresh_all(symbols, settings, client=make_client(settings))
    members = set(members_on(_today()))
    lost = [s for s in failed if s in members]
    if INDEX_ETF in failed or len(lost) > MAX_FAILED_MEMBERS:
        raise RuntimeError(f"refresh failed for {len(failed)} symbols: {', '.join(sorted(failed))}")
    data = _store(config, "data/")
    if not new_session_available(data, DATA_DIR, symbols):
        return {"new_session": False, "bots": [], "failed": sorted(failed)}
    manifest = build_snapshot(DATA_DIR, data)
    active = [bot_id for bot_id, meta in sorted(_bots(_store(config)).items()) if not meta.get("retired")]
    return {
        "new_session": True,
        "snapshot_id": manifest.snapshot_id,
        "bots": [INDEX_BOT, *active],
        "failed": sorted(failed),
    }


def _model_symbols(strategy, panel: Panel, spec: ExperimentSpec) -> list[str]:
    """The symbols the model was fitted on (a trend model's weights, a momentum model's symbols)."""
    weights = getattr(strategy, "weights", None)
    if isinstance(weights, dict):
        return list(weights)
    return list(getattr(strategy, "symbols", None) or traded_symbols(panel, spec))


def _load_model(store: S3Store, meta: dict, tmp: Path):
    run_prefix = f"runs/{meta['run_id']}/"
    for key in store.list(meta["model_key"]):
        target = tmp / key[len(run_prefix) :]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(store.read_bytes(key))
    return TEMPLATES[meta["template"]].load(tmp / meta["model_key"][len(run_prefix) :])


def _first_day(index: pd.DatetimeIndex, start: date) -> int:
    """Position of the first session on or after `start` (len(index) when there is none)."""
    days = index.tz_convert(SESSION_TZ).date if index.tz is not None else index.date
    return next((i for i, d in enumerate(days) if d >= start), len(index))


def forward_step(event: dict, context=None) -> dict:
    """Advance one bot's paper ledger over the snapshot; post the days it added."""
    config = Config.from_env()
    bot_id, snapshot_id = _check_id("bot_id", event.get("bot_id")), event.get("snapshot_id")
    store = _store(config)
    panel = _panel(config, snapshot_id)
    open_, close = panel.fields["open"], panel.fields["close"]
    ledger_key = f"forward/{bot_id}.json"
    state = BotState.from_json(store.read_bytes(ledger_key).decode()) if store.exists(ledger_key) else None

    with tempfile.TemporaryDirectory() as tmp:
        if bot_id == INDEX_BOT:
            # the index bot starts with the oldest bot, or on the newest session when there is none yet
            starts = [date.fromisoformat(m["deployed_on"]) for m in _bots(store).values()]
            start = min(starts) if starts else None
            fresh, index_decide = index_bot(INDEX_BOT, INDEX_ETF)
            state = state or fresh

            def decide(history: pd.DataFrame) -> dict[str, float]:
                return index_decide(history)

        else:
            meta = _read_json(store, f"bots/{bot_id}.json")
            spec = ExperimentSpec.model_validate(meta["spec"])
            strategy = _load_model(store, meta, Path(tmp))
            start = date.fromisoformat(meta["deployed_on"])
            symbols = _model_symbols(strategy, panel, spec)
            costs = CostModel(commission_bps=spec.commission_bps, slippage_bps=spec.slippage_bps)
            state = state or new_bot(bot_id, symbols, costs=costs)  # the bot pays the costs it was tested with

            def decide(history: pd.DataFrame) -> dict[str, float]:
                day = history.index[-1]
                cols = list(state.symbols)
                # Same rule as the backtest: NaN = keep the position (no daily rebalancing between rebalance days);
                # a member leaving the index is forced to 0 by `constrain`, which overrides NaN.
                weights = strategy.target_weights(close[cols].loc[:day]).iloc[[-1]]
                members = members_at(cols, day)
                member = pd.DataFrame([[s in members for s in cols]], index=weights.index, columns=cols)
                row = constrain(weights, member, spec.max_weight).iloc[0]
                return {s: float(v) for s, v in row.items() if pd.notna(v)}

        first = _first_day(close.index, start) if start is not None else len(close) - 1
        cols = list(state.symbols)
        before = len(state.history)
        # `decide` reads the whole history itself; catch_up only gets the sessions from the start date on
        state = catch_up(state, open_[cols].iloc[first:], close[cols].iloc[first:], decide)

    added = [{"date": d.isoformat(), "equity": v} for d, v in state.history[before:]]
    if added:  # post first: a crash before the write repeats the post (same event id), never loses it
        post_event(config, "forward_days", {"bot_id": bot_id, "days": added}, f"forward-{bot_id}-{snapshot_id}")
        store.write_bytes(ledger_key, state.to_json().encode())
    return {"bot_id": bot_id, "snapshot_id": snapshot_id, "added": len(added)}


def daily_done(event: dict, context=None) -> dict:
    config = Config.from_env()
    snapshot_id = event.get("snapshot_id")
    post_event(config, "daily_done", {"snapshot_id": snapshot_id}, f"daily-{snapshot_id}")
    return {"snapshot_id": snapshot_id}
