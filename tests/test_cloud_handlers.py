import json
import logging
import time
from datetime import date

import boto3
import numpy as np
import pandas as pd
import pytest
from moto import mock_aws

from investiq.cloud import callback, handlers
from investiq.cloud import config as config_module
from investiq.cloud.hmac_auth import HEADER, sign
from investiq.cloud.s3store import S3Store
from investiq.data import snapshot
from investiq.data.dataset import Panel
from investiq.forward.ledger import BotState

BUCKET, REGION = "iq-bucket", "eu-west-1"
IN_KEY, OUT_KEY = "in-key-SECRET", "out-key-SECRET"
SYMBOLS = ["AAPL", "MSFT", "JPM", "KO", "PG", "HD", "IBM", "MCD", "DIA"]
SPEC = {"template": "trend", "train_years": 1, "test_months": 6, "rebalance": "weekly", "params": {"lookback": 60}}
TODAY = date(2021, 6, 1)


def make_panel(sessions: int = 900) -> Panel:
    index = pd.bdate_range("2018-01-02", periods=sessions, tz="America/New_York", name="t")
    rng = np.random.default_rng(5)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (sessions, len(SYMBOLS))), axis=0)),
        index=index,
        columns=SYMBOLS,
    )
    return Panel("1D", {"open": close.shift(1).bfill(), "close": close})


class Web:
    """The fake HTTP poster: records the events the web app would receive."""

    def __init__(self):
        self.events, self.status = [], 200

    def __call__(self, url, body, headers, timeout):
        self.events.append(json.loads(body))
        return self.status

    def types(self):
        return [e["type"] for e in self.events]


@pytest.fixture
def web(monkeypatch):
    web = Web()
    monkeypatch.setattr(callback, "_urllib_post", web)
    return web


@pytest.fixture(autouse=True)
def aws(monkeypatch):
    env = {
        "AWS_DEFAULT_REGION": REGION,
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_SESSION_TOKEN": "testing",
        "INVESTIQ_BUCKET": BUCKET,
        "INVESTIQ_WEB_EVENTS_URL": "https://web.example/api/events",
        "INVESTIQ_SSM_ALPACA_KEY_ID": "/iq/a",
        "INVESTIQ_SSM_ALPACA_SECRET": "/iq/b",
        "INVESTIQ_SSM_HMAC_IN": "/iq/in",
        "INVESTIQ_SSM_HMAC_OUT": "/iq/out",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    config_module.clear_cache()
    handlers._panels.clear()
    monkeypatch.setattr(handlers, "_today", lambda: TODAY)
    with mock_aws():
        ssm = boto3.client("ssm")
        for name, value in {
            "/iq/a": "alpaca-id-SECRET",
            "/iq/b": "alpaca-secret-SECRET",
            "/iq/in": IN_KEY,
            "/iq/out": OUT_KEY,
        }.items():
            ssm.put_parameter(Name=name, Value=value, Type="SecureString")
        boto3.client("s3").create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION})
        sfn = boto3.client("stepfunctions")
        machine = sfn.create_state_machine(
            name="run",
            definition=json.dumps({"StartAt": "P", "States": {"P": {"Type": "Pass", "End": True}}}),
            roleArn="arn:aws:iam::123456789012:role/r",
        )
        monkeypatch.setenv("INVESTIQ_STATE_MACHINE_ARN", machine["stateMachineArn"])
        yield
    config_module.clear_cache()


def executions() -> list:
    sfn = boto3.client("stepfunctions")
    arn = sfn.list_state_machines()["stateMachines"][0]["stateMachineArn"]
    return sfn.list_executions(stateMachineArn=arn)["executions"]


def request(body: dict | bytes, key: str = IN_KEY, t: int | None = None, header: str | None = None) -> dict:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    header = sign(key.encode(), raw, int(time.time()) if t is None else t) if header is None else header
    return {"body": raw.decode(), "isBase64Encoded": False, "headers": {HEADER.lower(): header}}


def build_snapshot_in_s3(monkeypatch, panel: Panel | None = None) -> str:
    panel = panel or make_panel()
    monkeypatch.setattr(snapshot, "build_panel", lambda *a, **k: panel)
    return snapshot.build_snapshot(None, S3Store(BUCKET, "data/"), symbols=SYMBOLS).snapshot_id


# ---------------------------------------------------------------- api


def test_unsigned_or_badly_signed_requests_get_401_and_start_nothing(web):
    body = {"action": "start_run", "run_id": "r1", "spec": SPEC, "tries": 1}
    bad = [
        {"body": json.dumps(body), "headers": {}},
        request(body, key="wrong-key"),
        request(body, t=int(time.time()) - 301),
        request(body, header="t=1,v1=zz"),
        {**request(body), "body": json.dumps({**body, "run_id": "r2"})},  # tampered after signing
    ]
    for event in bad:
        reply = handlers.api(event)
        assert reply["statusCode"] == 401 and json.loads(reply["body"]) == {"error": "unauthorized"}
    assert executions() == []
    # 401 comes before parsing: a signed-wrongly body that is not even JSON is still a 401, not a 400
    assert handlers.api({"body": "not json", "headers": {}})["statusCode"] == 401


def test_start_run_starts_one_execution_and_a_repeat_is_idempotent():
    event = request({"action": "start_run", "run_id": "r1", "spec": SPEC, "tries": 2, "sharpe_variance": 0.1})
    reply = handlers.api(event)
    assert (reply["statusCode"], json.loads(reply["body"])) == (202, {"run_id": "r1"})
    assert [e["name"] for e in executions()] == ["r1"]
    sent = json.loads(
        boto3.client("stepfunctions").describe_execution(executionArn=executions()[0]["executionArn"])["input"]
    )
    assert sent["tries"] == 2 and sent["sharpe_variance"] == 0.1 and sent["spec"]["template"] == "trend"
    # same run id again (a retry from the web app), even with a different body: still 202, still one execution
    again = request({"action": "start_run", "run_id": "r1", "spec": SPEC, "tries": 3})
    assert handlers.api(again)["statusCode"] == 202
    assert len(executions()) == 1


def test_a_bad_spec_is_a_400_that_names_the_field():
    for spec, field in (
        ({**SPEC, "train_years": 99}, "spec.train_years"),
        ({**SPEC, "colour": "red"}, "spec.colour"),
        ({"train_years": 1}, "spec.template"),
        ("nope", "spec"),
    ):
        reply = handlers.api(request({"action": "start_run", "run_id": "r1", "spec": spec, "tries": 1}))
        assert reply["statusCode"] == 400 and json.loads(reply["body"])["field"] == field, spec
    for body, field in (
        ({"action": "start_run", "run_id": "bad id!", "spec": SPEC, "tries": 1}, "run_id"),
        ({"action": "start_run", "run_id": "r1", "spec": SPEC, "tries": 0}, "tries"),
        ({"action": "start_run", "run_id": "r1", "spec": SPEC}, "tries"),
        ({"action": "fly"}, "action"),
    ):
        assert json.loads(handlers.api(request(body))["body"])["field"] == field
    assert json.loads(handlers.api(request(b"[1]"))["body"])["field"] == "body"
    assert executions() == []


def test_base64_bodies_are_decoded_before_verifying():
    import base64

    raw = json.dumps({"action": "start_run", "run_id": "r9", "spec": SPEC, "tries": 1}).encode()
    event = {**request(raw), "body": base64.b64encode(raw).decode(), "isBase64Encoded": True}
    assert handlers.api(event)["statusCode"] == 202


# ---------------------------------------------------------------- run path and forward path


@pytest.fixture
def finished_run(monkeypatch, web):
    """A snapshot in S3 and run r1 taken through plan -> fold x tasks -> aggregate_run."""
    snapshot_id = build_snapshot_in_s3(monkeypatch)
    planned = handlers.plan({"run_id": "r1", "spec": SPEC, "tries": 3, "sharpe_variance": None})
    assert planned["data_snapshot"] == snapshot_id and planned["tasks"][-1]["kind"] == "final"
    results = [handlers.fold(task) for task in planned["tasks"]]
    out = handlers.aggregate_run(
        {
            "run_id": "r1",
            "spec": SPEC,
            "tries": planned["tries"],
            "sharpe_variance": planned["sharpe_variance"],
            "data_snapshot": planned["data_snapshot"],
            "results": results,
        }
    )
    return snapshot_id, planned, out


def test_run_path_end_to_end(finished_run, web):
    _, planned, out = finished_run
    store = S3Store(BUCKET)
    assert out["report_key"] == "runs/r1/report_v1.json"
    assert store.exists("runs/r1/report.full.json") and store.list("runs/r1/model") == ["runs/r1/model/trend.json"]
    assert store.list("runs/r1/folds/") == [f"runs/r1/folds/{k}.json" for k in range(len(planned["tasks"]))]
    n = len(planned["tasks"])
    assert web.types() == ["run_progress"] * n + ["run_done"]
    assert [e["payload"]["k"] for e in web.events[:n]] == list(range(n))
    done = web.events[-1]["payload"]
    assert done["run_id"] == "r1" and done["report"]["report_version"] == 1
    assert json.loads(store.read_bytes("runs/r1/report_v1.json")) == done["report"]
    full = json.loads(store.read_bytes("runs/r1/report.full.json"))
    assert len(full["chained"]["curves"]["dates"]) > len(
        done["report"]["chained"]["curves"]["dates"]
    )  # compact is thinner


def deploy(bot_id="b1"):
    return handlers.api(request({"action": "deploy_bot", "bot_id": bot_id, "run_id": "r1", "name": "My bot"}))


def test_deploy_needs_a_finished_run_then_is_idempotent_and_retire_keeps_history(finished_run):
    assert (
        handlers.api(request({"action": "deploy_bot", "bot_id": "b0", "run_id": "nope", "name": "x"}))["statusCode"]
        == 409
    )
    assert deploy()["statusCode"] == 200
    store = S3Store(BUCKET)
    meta = json.loads(store.read_bytes("bots/b1.json"))
    assert meta["template"] == "trend" and meta["model_key"] == "runs/r1/model" and meta["deployed_on"] == "2021-06-01"
    assert meta["spec"]["train_years"] == 1 and meta["run_id"] == "r1"
    assert deploy()["statusCode"] == 200
    assert json.loads(store.read_bytes("bots/b1.json")) == meta
    other = handlers.api(request({"action": "deploy_bot", "bot_id": "b1", "run_id": "r2", "name": "x"}))
    assert other["statusCode"] == 409
    assert handlers.api(request({"action": "retire_bot", "bot_id": "b1"}))["statusCode"] == 200
    assert handlers.api(request({"action": "retire_bot", "bot_id": "b1"}))["statusCode"] == 200
    assert json.loads(store.read_bytes("bots/b1.json"))["retired"] is True
    assert handlers.api(request({"action": "retire_bot", "bot_id": "zz"}))["statusCode"] == 404


def test_forward_path_is_idempotent_and_the_index_bot_holds_dia(finished_run, web):
    snapshot_id, _, _ = finished_run
    assert deploy()["statusCode"] == 200
    web.events.clear()
    first = handlers.forward_step({"bot_id": "b1", "snapshot_id": snapshot_id})
    assert first["added"] > 1
    days = web.events[0]["payload"]["days"]
    assert web.types() == ["forward_days"] and len(days) == first["added"] and days[0]["equity"] == 10_000.0
    assert days[0]["date"] >= "2021-06-01"
    ledger = BotState.from_json(S3Store(BUCKET).read_bytes("forward/b1.json").decode())
    assert len(ledger.history) == first["added"] and sum(ledger.shares.values()) > 0
    spec = json.loads(S3Store(BUCKET).read_bytes("bots/b1.json"))["spec"]
    assert (ledger.costs.slippage_bps, ledger.costs.commission_bps) == (spec["slippage_bps"], spec["commission_bps"])

    again = handlers.forward_step({"bot_id": "b1", "snapshot_id": snapshot_id})
    assert again["added"] == 0 and web.types() == ["forward_days"]  # nothing new, nothing posted
    assert BotState.from_json(S3Store(BUCKET).read_bytes("forward/b1.json").decode()) == ledger

    handlers.forward_step({"bot_id": "index", "snapshot_id": snapshot_id})
    index = BotState.from_json(S3Store(BUCKET).read_bytes("forward/index.json").decode())
    assert index.symbols == ("DIA",) and index.shares["DIA"] > 0 and len(index.history) == first["added"]
    assert handlers.forward_step({"bot_id": "index", "snapshot_id": snapshot_id})["added"] == 0


def test_forward_weights_respect_the_max_weight_cap(finished_run):
    snapshot_id, _, _ = finished_run
    deploy()
    handlers.forward_step({"bot_id": "b1", "snapshot_id": snapshot_id})
    ledger = BotState.from_json(S3Store(BUCKET).read_bytes("forward/b1.json").decode())
    assert ledger.pending and max(ledger.pending.values()) <= 0.25 + 1e-9 and sum(ledger.pending.values()) <= 1 + 1e-9


def test_run_failed_and_daily_done_post_plain_events(web):
    out = handlers.run_failed(
        {"run_id": "r1", "error": "ValueError", "cause": '{"errorMessage": "no folds: the data is short"}'}
    )
    assert "shorter than one training window" in out["reason"]
    generic = handlers.run_failed({"run_id": "r2", "error": "States.TaskFailed", "cause": "boom"})
    assert generic["reason"] == "Training failed; this run does not count against your quota."
    handlers.daily_done({"snapshot_id": "2021-10-18"})
    assert [(e["type"], e["payload"]) for e in web.events] == [
        ("run_failed", {"run_id": "r1", "reason": out["reason"]}),
        ("run_failed", {"run_id": "r2", "reason": generic["reason"]}),
        ("daily_done", {"snapshot_id": "2021-10-18"}),
    ]


def test_secrets_never_reach_logs_or_exceptions(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger="investiq")
    caplog.set_level(logging.INFO)

    def failing(url, body, headers, timeout):
        raise OSError(f"cannot reach {headers[HEADER]} {OUT_KEY}")

    monkeypatch.setattr(callback, "_urllib_post", failing)
    monkeypatch.setattr(callback.time, "sleep", lambda s: None)
    with pytest.raises(callback.CallbackError) as err:
        handlers.daily_done({"snapshot_id": "s"})
    handlers.api(request({"action": "start_run"}, key="wrong"))
    text = caplog.text + str(err.value) + repr(err.value.__cause__)
    assert not any(secret in text for secret in (IN_KEY, OUT_KEY, "alpaca-id-SECRET", "alpaca-secret-SECRET", "v1="))


# ---------------------------------------------------------------- refresh


class FakeAlpaca:
    pass


def stub_refresh(monkeypatch, failed, new_session):
    monkeypatch.setattr(handlers, "make_client", lambda settings: FakeAlpaca())
    monkeypatch.setattr(handlers, "refresh_all", lambda symbols, settings, client=None: ([], list(failed)))
    monkeypatch.setattr(handlers, "new_session_available", lambda *a, **k: new_session)
    built = []

    def fake_build(data_dir, store, *a, **k):
        built.append(1)
        store.write_bytes("latest.json", b'{"snapshot_id": "2021-10-18"}')
        return type("M", (), {"snapshot_id": "2021-10-18"})()

    monkeypatch.setattr(handlers, "build_snapshot", fake_build)
    return built


def test_refresh_without_a_new_session_writes_no_snapshot(monkeypatch):
    built = stub_refresh(monkeypatch, failed=["ZZZ"], new_session=False)
    out = handlers.refresh({})
    assert out == {"new_session": False, "bots": [], "failed": ["ZZZ"]} and built == []
    assert S3Store(BUCKET).list("data/") == []


def test_refresh_with_a_new_session_builds_and_lists_active_bots(monkeypatch):
    built = stub_refresh(monkeypatch, failed=[], new_session=True)
    store = S3Store(BUCKET)
    store.write_bytes("bots/a.json", json.dumps({"bot_id": "a"}).encode())
    store.write_bytes("bots/b.json", json.dumps({"bot_id": "b", "retired": True}).encode())
    out = handlers.refresh({})
    assert out == {"new_session": True, "snapshot_id": "2021-10-18", "bots": ["index", "a"], "failed": []}
    assert built == [1] and store.exists("data/latest.json")


def test_refresh_fails_when_dia_or_too_many_members_fail(monkeypatch):
    stub_refresh(monkeypatch, failed=["DIA"], new_session=True)
    with pytest.raises(RuntimeError, match="DIA"):
        handlers.refresh({})
    stub_refresh(
        monkeypatch, failed=["AAPL", "MSFT", "JPM", "KO"], new_session=True
    )  # 4 current members (TODAY in 2021)
    with pytest.raises(RuntimeError):
        handlers.refresh({})
    stub_refresh(monkeypatch, failed=["AAPL", "MSFT", "JPM", "GE"], new_session=True)  # GE left the index: 3 members
    assert handlers.refresh({})["new_session"] is True
