"""Lambda configuration: plain values from the environment, secrets from SSM Parameter Store.

The environment holds only the NAMES of the SSM parameters. A secret is fetched with `WithDecryption=True` the first
time it is needed and cached for the life of the container. Values are never logged and never put in an exception.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import boto3

_SECRET_NAMES = {
    "alpaca_key_id": "INVESTIQ_SSM_ALPACA_KEY_ID",
    "alpaca_secret": "INVESTIQ_SSM_ALPACA_SECRET",
    "hmac_in": "INVESTIQ_SSM_HMAC_IN",
    "hmac_out": "INVESTIQ_SSM_HMAC_OUT",
}
# botocore logs whole response bodies at DEBUG, and an SSM response holds the decrypted value
logging.getLogger("botocore").setLevel(logging.WARNING)
_cache: dict[str, str] = {}  # SSM parameter name -> value, per container


@dataclass(frozen=True)
class Config:
    bucket: str
    state_machine_arn: str
    web_events_url: str
    ssm_names: dict[str, str] = field(repr=False)  # logical name -> SSM parameter name

    @classmethod
    def from_env(cls, env=None) -> Config:
        env = os.environ if env is None else env
        wanted = ["INVESTIQ_BUCKET", "INVESTIQ_STATE_MACHINE_ARN", "INVESTIQ_WEB_EVENTS_URL", *_SECRET_NAMES.values()]
        missing = [name for name in wanted if not env.get(name)]
        if missing:
            raise KeyError(f"missing environment variables: {', '.join(missing)}")
        return cls(
            bucket=env["INVESTIQ_BUCKET"],
            state_machine_arn=env["INVESTIQ_STATE_MACHINE_ARN"],
            web_events_url=env["INVESTIQ_WEB_EVENTS_URL"],
            ssm_names={logical: env[var] for logical, var in _SECRET_NAMES.items()},
        )

    def secret(self, logical: str, client=None) -> str:
        """The decrypted value of `logical` ("alpaca_key_id", "alpaca_secret", "hmac_in" or "hmac_out")."""
        name = self.ssm_names[logical]
        if name not in _cache:
            ssm = client or boto3.client("ssm")
            _cache[name] = ssm.get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"]
        return _cache[name]

    def hmac_in(self) -> bytes:
        return self.secret("hmac_in").encode()

    def hmac_out(self) -> bytes:
        return self.secret("hmac_out").encode()


def clear_cache() -> None:
    _cache.clear()
