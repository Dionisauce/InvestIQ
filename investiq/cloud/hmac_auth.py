"""HMAC channel between the web app and the Lambdas (R11.2).

Header `X-InvestIQ-Signature: t=<unix seconds>,v1=<hex hmac_sha256(key, f"{t}.{body}")>`; `body` is the raw bytes.
The web app has a twin in TypeScript; `write_vectors` writes the shared test vectors both sides must pass.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from pathlib import Path

HEADER = "X-InvestIQ-Signature"
TOLERANCE = 300  # seconds
_FORMAT = re.compile(r"t=(\d{1,12}),v1=([0-9a-f]{64})")


class SignatureError(Exception):
    """The signature header is missing, malformed, wrong or outside the time window. `code` says which."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _mac(key: bytes, body: bytes, t: int) -> str:
    return hmac.new(key, f"{t}.".encode() + body, hashlib.sha256).hexdigest()


def sign(key: bytes, body: bytes, t: int) -> str:
    return f"t={t},v1={_mac(key, body, t)}"


def verify(key: bytes, body: bytes, header: str | None, now: int, tolerance: int = TOLERANCE) -> None:
    """Return None when `header` is a valid signature of `body` made at most `tolerance` seconds from `now`."""
    if not header:
        raise SignatureError("missing")
    match = _FORMAT.fullmatch(header.strip())
    if match is None:
        raise SignatureError("malformed")
    t, given = int(match[1]), match[2]
    if not hmac.compare_digest(given, _mac(key, body, t)):
        raise SignatureError("bad_signature")
    if now - t > tolerance:
        raise SignatureError("stale")
    if t - now > tolerance:
        raise SignatureError("future")


_KEY = b"investiq-test-key"
_BODY = '{"action":"start_run","run_id":"r1"}'
_NOW = 1_800_000_000


def vectors() -> list[dict]:
    """Six cases: valid, wrong key, tampered body, stale, future, malformed. `expected` is "ok" or the error code."""
    body, key = _BODY.encode(), _KEY
    ok = sign(key, body, _NOW)
    cases = [
        ("valid", key, _BODY, _NOW, ok),
        ("wrong_key", b"another-key", _BODY, _NOW, ok),
        ("tampered_body", key, _BODY.replace("r1", "r2"), _NOW, ok),
        ("stale", key, _BODY, _NOW + TOLERANCE + 1, ok),
        ("future", key, _BODY, _NOW - TOLERANCE - 1, ok),
        ("malformed", key, _BODY, _NOW, "t=abc,v1=zz"),
    ]
    out = []
    for name, k, b, now, header in cases:
        try:
            verify(k, b.encode(), header, now)
            expected = "ok"
        except SignatureError as exc:
            expected = exc.code
        out.append(
            {"name": name, "key": k.decode(), "body": b, "t": _NOW, "header": header, "now": now, "expected": expected}
        )
    return out


def vectors_json() -> str:
    return json.dumps(vectors(), indent=2, sort_keys=True) + "\n"


def write_vectors(path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(vectors_json())
    return path
