"""AlpacaDataSource against a fake alpaca-py client. No network."""

import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import requests
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.models import BarSet

from investiq.data.sessions import _sessions
from investiq.live.data_alpaca import AlpacaDataSource
from investiq.live.errors import BrokerError, BrokerUnavailable, RateLimited
from investiq.settings import Settings

NY = ZoneInfo("America/New_York")
HALF_HOUR = timedelta(minutes=30)
ENV_VARS = ["TRADING_MODE", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "API_KEY", "SECRET_KEY"]
KEY, SECRET = "PKTESTKEY", "testsecret"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def settings():
    return Settings(_env_file=None, APCA_API_KEY_ID=KEY, APCA_API_SECRET_KEY=SECRET)


def ny(year, month, day, hour, minute=0):
    return datetime(year, month, day, hour, minute, tzinfo=NY)


def api_error(status, message="boom"):
    response = requests.Response()
    response.status_code = status
    body = json.dumps({"code": status * 10000, "message": message})
    return APIError(body, requests.HTTPError(response=response))


def utc(value):
    """alpaca-py request models keep naive UTC datetimes; read them back as UTC."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def session_close_value(base, open_ts):
    """The close of a session's last bar; every other bar closes at -1, so a wrong aggregation shows."""
    return base + int(open_ts.strftime("%Y%m%d")) % 1000 / 10


def raw_bars(base, start, end, *, ignore_end=False):
    """30-minute bars of every regular session in [start, end] (UTC)."""
    opens, closes = _sessions()
    out = []
    for o, c in zip(opens, closes, strict=True):
        if o < start or (c > end and not ignore_end) or o > end:
            continue
        t = o
        while t + HALF_HOUR <= c:
            last = t + HALF_HOUR == c
            value = session_close_value(base, o) if last else -1.0
            out.append({"t": t.isoformat(), "o": 1.0, "h": 2.0, "l": 0.5, "c": value, "v": 100, "n": 5, "vw": 1.0})
            t += HALF_HOUR
    return out


class FakeClient:
    """Stands in for StockHistoricalDataClient. `script` holds exceptions raised before answering, one per call."""

    def __init__(self, bases=None, *, ignore_end=False):
        self.bases = {"AAPL": 100.0, "MSFT": 200.0} if bases is None else bases
        self.ignore_end = ignore_end
        self.script = []
        self.bar_requests = []
        self.trade_requests = []
        self.trades = {}

    def get_stock_bars(self, request):
        self.bar_requests.append(request)
        if self.script:
            raise self.script.pop(0)
        symbol = request.symbol_or_symbols
        if symbol not in self.bases:
            return BarSet({})
        end = utc(request.end) if request.end else pd.Timestamp.max.tz_localize("UTC")
        return BarSet({symbol: raw_bars(self.bases[symbol], utc(request.start), end, ignore_end=self.ignore_end)})

    def get_stock_latest_trade(self, request):
        self.trade_requests.append(request)
        if self.script:
            raise self.script.pop(0)
        return {s: SimpleNamespace(price=p) for s, p in self.trades.items() if s in request.symbol_or_symbols}


class Sleeps(list):
    def __call__(self, seconds):
        self.append(seconds)


def source(client=None, **kwargs):
    client = FakeClient() if client is None else client
    sleeps = Sleeps()
    return AlpacaDataSource(settings(), client=client, sleep=sleeps, **kwargs), client, sleeps


def last_close(base, y, m, d):
    return session_close_value(base, pd.Timestamp(y, m, d, tz="UTC"))


# --- completed sessions only ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("ignore_end", [False, True])
def test_in_progress_session_is_excluded(ignore_end):
    data, _, _ = source(FakeClient(ignore_end=ignore_end))
    frame = data.daily_closes(["AAPL"], ny(2025, 3, 5, 11, 0), 5)
    assert frame.index[-1] == pd.Timestamp("2025-03-04 14:30", tz="UTC")  # EST open of the previous session
    assert pd.Timestamp("2025-03-05", tz="UTC") not in frame.index.normalize()
    assert frame["AAPL"].iloc[-1] == last_close(100.0, 2025, 3, 4)


def test_completed_session_is_included_after_the_close():
    data, _, _ = source()
    frame = data.daily_closes(["AAPL"], ny(2025, 3, 5, 16, 30), 5)
    assert frame.index[-1] == pd.Timestamp("2025-03-05 14:30", tz="UTC")
    assert frame["AAPL"].iloc[-1] == last_close(100.0, 2025, 3, 5)


def test_session_is_in_progress_until_exactly_its_close():
    data, _, _ = source()
    assert data.daily_closes(["AAPL"], ny(2025, 3, 5, 15, 59), 3).index[-1].day == 4
    assert data.daily_closes(["AAPL"], ny(2025, 3, 5, 16, 0), 3).index[-1].day == 5


def test_early_close_day_is_complete_after_13h_and_uses_its_last_bar():
    data, _, _ = source()
    thanksgiving_friday = pd.Timestamp("2025-11-28 14:30", tz="UTC")
    assert data.daily_closes(["AAPL"], ny(2025, 11, 28, 12, 45), 3).index[-1] < thanksgiving_friday
    frame = data.daily_closes(["AAPL"], ny(2025, 11, 28, 13, 0), 3)
    assert frame.index[-1] == thanksgiving_friday
    assert frame["AAPL"].iloc[-1] == last_close(100.0, 2025, 11, 28)  # bar 12:30-13:00, not a 16:00 bar


def test_holiday_is_skipped_by_the_calendar():
    data, _, _ = source()
    frame = data.daily_closes(["AAPL"], ny(2025, 11, 27, 12, 0), 3)  # Thanksgiving: market closed
    assert frame.index[-1] == pd.Timestamp("2025-11-26 14:30", tz="UTC")
    assert pd.Timestamp("2025-11-27 14:30", tz="UTC") not in frame.index
    assert frame["AAPL"].notna().all()


def test_naive_now_is_refused():
    data, _, _ = source()
    with pytest.raises(ValueError, match="timezone-aware"):
        data.daily_closes(["AAPL"], datetime(2025, 3, 5, 12, 0), 3)


# --- lookback and the request --------------------------------------------------------------------------------------


def test_request_start_covers_the_lookback_across_a_holiday():
    data, client, _ = source()
    now = ny(2025, 11, 28, 16, 30)
    frame = data.daily_closes(["AAPL"], now, 10)
    (request,) = client.bar_requests
    # 10 completed sessions back from 2025-11-28: 28, 26, 25, 24, 21, 20, 19, 18, 17, 14.
    assert utc(request.start) <= pd.Timestamp("2025-11-14 14:30", tz="UTC")
    assert utc(request.end) == pd.Timestamp("2025-11-28 18:00", tz="UTC")  # early close, not "now"
    assert frame["AAPL"].iloc[-10:].notna().all()
    assert len(frame) >= 10


def test_bars_are_the_historical_ones_adjusted_all_sip_30min():
    data, client, _ = source()
    data.daily_closes(["AAPL"], ny(2025, 3, 5, 16, 30), 3)
    (request,) = client.bar_requests
    assert request.adjustment.value == "all" and request.feed.value == "sip"
    assert request.timeframe.amount == 30 and request.timeframe.unit.value == "Min"


def test_columns_follow_the_requested_order_and_missing_symbol_is_all_nan():
    data, _, _ = source()
    frame = data.daily_closes(["MSFT", "ZZZZ", "AAPL"], ny(2025, 3, 5, 16, 30), 4)
    assert list(frame.columns) == ["MSFT", "ZZZZ", "AAPL"]
    assert frame["ZZZZ"].isna().all() and len(frame) >= 4
    assert frame["MSFT"].iloc[-1] == last_close(200.0, 2025, 3, 5)
    assert frame["AAPL"].iloc[-1] == last_close(100.0, 2025, 3, 5)
    assert str(frame.index.tz) == "UTC"


def test_no_data_at_all_gives_nan_columns_not_an_empty_frame():
    data, _, _ = source(FakeClient({}))
    frame = data.daily_closes(["AAPL", "MSFT"], ny(2025, 3, 5, 16, 30), 3)
    assert list(frame.columns) == ["AAPL", "MSFT"] and len(frame) >= 3 and frame.isna().all().all()


def test_lookback_must_be_positive():
    data, _, _ = source()
    with pytest.raises(ValueError):
        data.daily_closes(["AAPL"], ny(2025, 3, 5, 16, 30), 0)


# --- latest prices -------------------------------------------------------------------------------------------------


def test_latest_prices_is_one_request_on_the_iex_feed_and_omits_missing_symbols():
    client = FakeClient()
    client.trades = {"AAPL": 190.5, "MSFT": 410.25}
    data, _, _ = source(client)
    assert data.latest_prices(["AAPL", "ZZZZ", "MSFT"]) == {"AAPL": 190.5, "MSFT": 410.25}
    (request,) = client.trade_requests
    assert request.symbol_or_symbols == ["AAPL", "ZZZZ", "MSFT"]
    assert request.feed == DataFeed.IEX


def test_latest_feed_is_configurable():
    client = FakeClient()
    data, _, _ = source(client, latest_feed="sip")
    data.latest_prices(["AAPL"])
    assert client.trade_requests[0].feed == DataFeed.SIP


def test_latest_prices_without_symbols_makes_no_request():
    data, client, _ = source()
    assert data.latest_prices([]) == {}
    assert client.trade_requests == []


# --- timeouts and retries ------------------------------------------------------------------------------------------


def http_response(status, body):
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode()
    return response


def test_every_http_request_carries_a_timeout(monkeypatch):
    seen = []

    def fake_request(self, method, url, **kwargs):
        seen.append((url, kwargs))
        if url.endswith("/stocks/trades/latest"):
            trade = {"t": "2025-03-05T15:00:00Z", "x": "V", "p": 190.5, "s": 10, "c": ["@"], "i": 1, "z": "C"}
            return http_response(200, {"trades": {"AAPL": trade}})
        return http_response(
            200,
            {
                "bars": {
                    "AAPL": raw_bars(100.0, utc(kwargs["params"]["start"]), pd.Timestamp.max.tz_localize("UTC"))[:3]
                },
                "next_page_token": None,
            },
        )

    monkeypatch.setattr(requests.Session, "request", fake_request)
    data = AlpacaDataSource(settings(), timeout=7.5)
    data.daily_closes(["AAPL"], ny(2025, 3, 5, 16, 30), 2)
    assert data.latest_prices(["AAPL"]) == {"AAPL": 190.5}
    urls = [u for u, _ in seen]
    assert any(u.endswith("/stocks/bars") for u in urls) and any(u.endswith("/stocks/trades/latest") for u in urls)
    assert [kw["timeout"] for _, kw in seen] == [7.5] * len(seen)


def test_alpaca_py_own_retry_is_disabled(monkeypatch):
    calls = []

    def fake_request(self, method, url, **kwargs):
        calls.append(1)
        return http_response(429, {"code": 42910000, "message": "slow down"})

    monkeypatch.setattr(requests.Session, "request", fake_request)
    data = AlpacaDataSource(settings(), max_attempts=1, sleep=Sleeps())
    with pytest.raises(RateLimited):
        data.latest_prices(["AAPL"])
    assert len(calls) == 1  # alpaca-py alone would have made 1 + 3 requests and slept 3 s between them


def test_429_twice_then_success_sleeps_twice_within_bounds():
    data, client, sleeps = source(base_delay=0.5, max_delay=8.0)
    client.script = [api_error(429, "slow"), api_error(429, "slow")]
    frame = data.daily_closes(["AAPL"], ny(2025, 3, 5, 16, 30), 3)
    assert frame["AAPL"].notna().all()
    assert len(client.bar_requests) == 3 and len(sleeps) == 2
    assert 0 <= sleeps[0] <= 0.5 and 0 <= sleeps[1] <= 1.0


def test_delay_is_capped_by_max_delay():
    data, client, sleeps = source(max_attempts=6, base_delay=1.0, max_delay=2.0)
    client.script = [api_error(503)] * 5
    data.latest_prices(["AAPL"])
    assert len(sleeps) == 5 and all(0 <= s <= 2.0 for s in sleeps)


@pytest.mark.parametrize("error", [requests.Timeout("slow"), requests.ConnectionError("reset"), api_error(502)])
def test_timeouts_connection_errors_and_5xx_are_retried(error):
    data, client, sleeps = source()
    client.script = [error]
    data.latest_prices(["AAPL"])
    assert len(client.trade_requests) == 2 and len(sleeps) == 1


def test_400_is_not_retried_and_keeps_the_message():
    data, client, sleeps = source()
    client.script = [api_error(400, "bad symbol")]
    with pytest.raises(BrokerError, match="400.*bad symbol"):
        data.daily_closes(["AAPL"], ny(2025, 3, 5, 16, 30), 3)
    assert len(client.bar_requests) == 1 and sleeps == []


def test_403_is_not_retried():
    data, client, sleeps = source()
    client.script = [api_error(403, "subscription does not permit querying recent SIP data")]
    with pytest.raises(BrokerError, match="403"):
        data.daily_closes(["AAPL"], ny(2025, 3, 5, 16, 30), 3)
    assert len(client.bar_requests) == 1 and sleeps == []


def test_5xx_until_attempts_run_out_is_unavailable_and_429_is_rate_limited():
    data, client, _ = source(max_attempts=3)
    client.script = [api_error(500)] * 3
    with pytest.raises(BrokerUnavailable):
        data.latest_prices(["AAPL"])
    assert len(client.trade_requests) == 3
    client.script = [api_error(429)] * 3
    with pytest.raises(RateLimited):
        data.latest_prices(["AAPL"])


def test_unexpected_exceptions_are_not_swallowed():
    data, client, sleeps = source()
    client.script = [KeyError("bug")]
    with pytest.raises(KeyError):
        data.latest_prices(["AAPL"])
    assert sleeps == []


# --- cache ---------------------------------------------------------------------------------------------------------


def test_second_call_in_the_same_completed_session_makes_no_request_and_cannot_corrupt_the_cache():
    data, client, _ = source()
    first = data.daily_closes(["AAPL", "MSFT"], ny(2025, 3, 5, 11, 0), 3)
    made = len(client.bar_requests)
    assert made == 2
    first.iloc[:, :] = -1.0  # a caller mutating its copy
    second = data.daily_closes(["AAPL", "MSFT"], ny(2025, 3, 5, 15, 59), 3)
    assert len(client.bar_requests) == made
    assert second["AAPL"].iloc[-1] == last_close(100.0, 2025, 3, 4)


def test_refetches_after_the_next_close_and_for_other_symbols_or_lookback():
    data, client, _ = source()
    data.daily_closes(["AAPL"], ny(2025, 3, 5, 11, 0), 3)
    data.daily_closes(["AAPL"], ny(2025, 3, 5, 16, 1), 3)
    data.daily_closes(["AAPL", "MSFT"], ny(2025, 3, 5, 16, 1), 3)
    data.daily_closes(["AAPL", "MSFT"], ny(2025, 3, 5, 16, 1), 4)
    assert len(client.bar_requests) == 1 + 1 + 2 + 2


def test_a_session_whose_last_row_is_incomplete_is_not_cached():
    data, client, _ = source(FakeClient({"AAPL": 100.0}))
    data.daily_closes(["AAPL", "ZZZZ"], ny(2025, 3, 5, 16, 30), 3)
    data.daily_closes(["AAPL", "ZZZZ"], ny(2025, 3, 5, 16, 31), 3)
    assert len(client.bar_requests) == 4
