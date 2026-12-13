"""Signed events from the Lambdas to the web app: POST `{"type", "event_id", "payload"}` with the OUT key."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable

from investiq.cloud.config import Config
from investiq.cloud.hmac_auth import HEADER, sign

TIMEOUT = 10  # seconds
TRIES = 3
BACKOFF = 0.5  # seconds before the 2nd try, doubled before the 3rd

# (url, body, headers, timeout) -> HTTP status; raises on a network error or timeout
Poster = Callable[[str, bytes, dict[str, str], float], int]


class CallbackError(Exception):
    """The web app did not accept the event. The message never holds a secret or a header."""


def _urllib_post(url: str, body: bytes, headers: dict[str, str], timeout: float) -> int:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310  (https URL from our config)
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def post_event(
    config: Config,
    type: str,
    payload: dict,
    event_id: str,
    poster: Poster | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Send one event. 5xx and network errors are retried (3 tries, backoff); a 4xx or the last failure raises."""
    body = json.dumps({"type": type, "event_id": event_id, "payload": payload}, sort_keys=True).encode()
    reason = ""
    for attempt in range(TRIES):
        headers = {"Content-Type": "application/json", HEADER: sign(config.hmac_out(), body, int(time.time()))}
        try:
            status = (poster or _urllib_post)(config.web_events_url, body, headers, TIMEOUT)
        except Exception as exc:  # network error or timeout; keep the class name only, the text may echo the URL
            reason = exc.__class__.__name__
        else:
            if status < 400:
                return
            if status < 500:
                raise CallbackError(f"event {type} refused with HTTP {status}")
            reason = f"HTTP {status}"
        if attempt < TRIES - 1:
            sleep(BACKOFF * 2**attempt)
    raise CallbackError(f"event {type} not delivered after {TRIES} tries ({reason})")
