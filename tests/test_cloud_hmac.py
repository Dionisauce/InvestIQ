import json
from pathlib import Path

import pytest

from investiq.cloud import hmac_auth
from investiq.cloud.hmac_auth import SignatureError, sign, verify, write_vectors

KEY, BODY, NOW = b"k" * 32, b'{"action":"x"}', 1_800_000_000
VECTORS = Path(__file__).resolve().parents[1] / "web/src/contract/hmac-vectors.json"


def code(key=KEY, body=BODY, header=None, now=NOW) -> str:
    try:
        verify(key, body, sign(KEY, BODY, NOW) if header is None else header, now)
    except SignatureError as exc:
        return exc.code
    return "ok"


def test_a_valid_signature_passes_and_the_window_edges_are_inclusive():
    assert code() == "ok"
    assert code(now=NOW + 300) == "ok"
    assert code(now=NOW - 300) == "ok"


def test_wrong_key_tampered_body_stale_future_and_malformed_are_refused():
    assert code(key=b"other") == "bad_signature"
    assert code(body=BODY + b" ") == "bad_signature"
    assert code(now=NOW + 301) == "stale"
    assert code(now=NOW - 301) == "future"
    for header in ("", "garbage", "t=1,v1=zz", f"t={NOW},v1={'0' * 63}", f"v1={'0' * 64},t={NOW}"):
        assert code(header=header) in ("missing", "malformed"), header
    with pytest.raises(SignatureError):
        verify(KEY, BODY, None, NOW)


def test_the_vectors_file_is_up_to_date(tmp_path):
    assert VECTORS.read_text() == hmac_auth.vectors_json(), "run write_vectors(VECTORS) to regenerate"
    cases = json.loads(VECTORS.read_text())
    assert [c["name"] for c in cases] == ["valid", "wrong_key", "tampered_body", "stale", "future", "malformed"]
    assert [c["expected"] for c in cases] == ["ok", "bad_signature", "bad_signature", "stale", "future", "malformed"]
    for c in cases:  # each recorded outcome follows from the recorded inputs
        try:
            verify(c["key"].encode(), c["body"].encode(), c["header"], c["now"])
            got = "ok"
        except SignatureError as exc:
            got = exc.code
        assert got == c["expected"], c["name"]
    assert write_vectors(tmp_path / "v.json").read_text() == VECTORS.read_text()
