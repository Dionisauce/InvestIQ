import json
import logging

import boto3
import pytest
from moto import mock_aws

from investiq.cloud import config as config_module
from investiq.cloud.callback import CallbackError, post_event
from investiq.cloud.config import Config
from investiq.cloud.hmac_auth import HEADER, verify
from investiq.cloud.s3store import S3Store

SECRETS = {
    "/iq/alpaca-id": "ALPACA-ID-SECRET-1",
    "/iq/alpaca-secret": "ALPACA-SECRET-SECRET-2",
    "/iq/hmac-in": "HMAC-IN-SECRET-3",
    "/iq/hmac-out": "HMAC-OUT-SECRET-4",
}
ENV = {
    "INVESTIQ_BUCKET": "iq-bucket",
    "INVESTIQ_STATE_MACHINE_ARN": "arn:aws:states:eu-west-1:123456789012:stateMachine:run",
    "INVESTIQ_WEB_EVENTS_URL": "https://web.example/api/events",
    "INVESTIQ_SSM_ALPACA_KEY_ID": "/iq/alpaca-id",
    "INVESTIQ_SSM_ALPACA_SECRET": "/iq/alpaca-secret",
    "INVESTIQ_SSM_HMAC_IN": "/iq/hmac-in",
    "INVESTIQ_SSM_HMAC_OUT": "/iq/hmac-out",
}


@pytest.fixture(autouse=True)
def aws(monkeypatch):
    for name, value in {
        "AWS_DEFAULT_REGION": "eu-west-1",
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_SESSION_TOKEN": "testing",
    }.items():
        monkeypatch.setenv(name, value)
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    config_module.clear_cache()
    with mock_aws():
        ssm = boto3.client("ssm")
        for name, value in SECRETS.items():
            ssm.put_parameter(Name=name, Value=value, Type="SecureString")
        boto3.client("s3").create_bucket(
            Bucket="iq-bucket", CreateBucketConfiguration={"LocationConstraint": "eu-west-1"}
        )
        yield
    config_module.clear_cache()


def test_s3store_round_trip_prefix_and_pagination():
    store = S3Store("iq-bucket", "data/")
    assert not store.exists("a/b.json")
    store.write_bytes("a/b.json", b"x")
    assert store.exists("a/b.json") and store.read_bytes("a/b.json") == b"x"
    assert "data/a/b.json" in [o["Key"] for o in boto3.client("s3").list_objects_v2(Bucket="iq-bucket")["Contents"]]
    for i in range(1005):  # more than one list page
        store.write_bytes(f"p/{i:05d}", b"")
    assert store.list("p/") == [f"p/{i:05d}" for i in range(1005)]
    assert store.list("a/") == ["a/b.json"]
    with pytest.raises(FileNotFoundError):
        store.read_bytes("missing")
    with pytest.raises(ValueError):
        store.write_bytes("../x", b"")


def test_exists_raises_on_errors_other_than_not_found():
    with pytest.raises(Exception) as err:
        S3Store("no-such-bucket").exists("k")  # 404 on the bucket is NoSuchBucket, not a missing key
    assert "NoSuchBucket" in str(err.value) or "404" in str(err.value)


def test_config_reads_each_secret_once_and_never_logs_it(caplog):
    caplog.set_level(logging.DEBUG, logger="investiq")
    config = Config.from_env()
    assert config.bucket == "iq-bucket" and config.hmac_in() == b"HMAC-IN-SECRET-3"
    calls = []
    real = boto3.client("ssm").get_parameter
    ssm = type("S", (), {"get_parameter": lambda self, **kw: calls.append(kw) or real(**kw)})()
    assert config.secret("alpaca_secret", ssm) == SECRETS["/iq/alpaca-secret"]
    assert config.secret("alpaca_secret", ssm) == SECRETS["/iq/alpaca-secret"]
    assert calls == [{"Name": "/iq/alpaca-secret", "WithDecryption": True}]
    assert not any(v in caplog.text or v in repr(config) for v in SECRETS.values())


def test_config_names_every_missing_variable_but_no_value(monkeypatch):
    monkeypatch.delenv("INVESTIQ_SSM_HMAC_OUT")
    with pytest.raises(KeyError, match="INVESTIQ_SSM_HMAC_OUT"):
        Config.from_env()


class Poster:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def __call__(self, url, body, headers, timeout):
        self.calls.append((url, body, headers, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_post_event_signs_with_the_out_key_and_retries_5xx_and_timeouts():
    config, poster, sleeps = Config.from_env(), Poster(503, TimeoutError("t"), 200), []
    post_event(config, "run_done", {"run_id": "r"}, "e1", poster, sleeps.append)
    assert len(poster.calls) == 3 and len(sleeps) == 2 and sleeps[1] > sleeps[0]
    url, body, headers, timeout = poster.calls[-1]
    assert url == ENV["INVESTIQ_WEB_EVENTS_URL"] and timeout == 10
    assert json.loads(body) == {"type": "run_done", "event_id": "e1", "payload": {"run_id": "r"}}
    import time

    verify(SECRETS["/iq/hmac-out"].encode(), body, headers[HEADER], int(time.time()))


def test_post_event_raises_after_the_last_try_and_on_a_4xx_without_leaking_secrets(caplog):
    caplog.set_level(logging.DEBUG, logger="investiq")
    config = Config.from_env()
    poster = Poster(500, 502, 503)
    with pytest.raises(CallbackError, match="3 tries") as err:
        post_event(config, "run_done", {}, "e", poster, lambda s: None)
    assert len(poster.calls) == 3
    poster = Poster(401)
    with pytest.raises(CallbackError, match="HTTP 401") as err2:
        post_event(config, "run_done", {}, "e", poster, lambda s: None)
    assert len(poster.calls) == 1
    with pytest.raises(CallbackError) as err3:
        post_event(config, "x", {}, "e", Poster(*[OSError(SECRETS["/iq/hmac-out"])] * 3), lambda s: None)
    for text in (str(err.value), str(err2.value), str(err3.value), caplog.text):
        assert not any(v in text for v in SECRETS.values())
