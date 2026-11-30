"""AlpacaBroker against a fake alpaca-py TradingClient. No network: the HTTP layer is patched or never reached."""

import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
import requests
from alpaca.common.enums import BaseURL
from alpaca.common.exceptions import APIError
from alpaca.trading.models import Clock, Order, Position, TradeAccount

from investiq.live import broker_alpaca
from investiq.live.broker_alpaca import AlpacaBroker
from investiq.live.errors import BrokerUnavailable, LiveTradingRefused, OrderRejected, RateLimited
from investiq.live.types import OrderIntent
from investiq.settings import Settings

KEY = "test-key-id-not-real"
SECRET = "test-secret-value-not-real"
ENV_VARS = ["TRADING_MODE", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "API_KEY", "SECRET_KEY"] + [
    f"RISK_{n}"
    for n in ("MAX_POSITION_PCT", "MAX_GROSS_EXPOSURE_PCT", "MAX_ORDER_NOTIONAL", "MAX_ORDERS_PER_DAY")
    + ("MAX_DAILY_LOSS_PCT", "ALLOWED_SYMBOLS")
]
RISK = {
    "RISK_MAX_POSITION_PCT": 10,
    "RISK_MAX_GROSS_EXPOSURE_PCT": 50,
    "RISK_MAX_ORDER_NOTIONAL": 100,
    "RISK_MAX_ORDERS_PER_DAY": 5,
    "RISK_MAX_DAILY_LOSS_PCT": 2,
    "RISK_ALLOWED_SYMBOLS": "AAPL",
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def settings(mode="paper", **extra):
    return Settings(_env_file=None, TRADING_MODE=mode, APCA_API_KEY_ID=KEY, APCA_API_SECRET_KEY=SECRET, **extra)


def api_error(status, message="boom"):
    response = requests.Response()
    response.status_code = status
    body = json.dumps({"code": status * 10000, "message": message})
    return APIError(body, requests.HTTPError(response=response))


def make_order(client_order_id, *, symbol="AAPL", side="buy", status="accepted", **extra):
    now = datetime(2025, 1, 6, 15, 0, tzinfo=UTC)
    data = {
        "id": uuid4(),
        "client_order_id": client_order_id,
        "created_at": now,
        "updated_at": now,
        "submitted_at": now,
        "symbol": symbol,
        "side": side,
        "status": status,
        "order_class": "simple",
        "time_in_force": "day",
        "type": "market",
        "extended_hours": False,
        "notional": "100",
    }
    return Order(**{**data, **extra})


class FakeClient:
    """Stands in for TradingClient. `script` is consumed by submit_order: None = create the order, an exception =
    raise it before creating, ("after", exc) = create the order, then raise (a timeout after the broker accepted)."""

    def __init__(self, base_url=BaseURL.TRADING_PAPER):
        self._base_url = base_url
        self.orders: dict[str, Order] = {}
        self.script: list = []
        self.submit_calls = 0
        self.lookup_calls = 0
        self.lookup_error = None
        self.account = None
        self.positions = []
        self.clock = None
        self.cancel_calls = 0
        self.close_calls = 0
        self.close_result = []
        self.open_filter = None

    def submit_order(self, request):
        self.submit_calls += 1
        step = self.script.pop(0) if self.script else None
        if isinstance(step, Exception):
            raise step
        if request.client_order_id in self.orders:
            raise api_error(422, "client_order_id must be unique")
        self.orders[request.client_order_id] = make_order(
            request.client_order_id,
            symbol=request.symbol,
            side=request.side.value,
            notional=None if request.notional is None else str(request.notional),
            qty=None if request.qty is None else str(request.qty),
        )
        if isinstance(step, tuple):
            raise step[1]
        return self.orders[request.client_order_id]

    def get_order_by_client_id(self, client_id):
        self.lookup_calls += 1
        if self.lookup_error is not None:
            raise self.lookup_error
        if client_id not in self.orders:
            raise api_error(404, "order not found")
        return self.orders[client_id]

    def get_orders(self, filter=None):
        self.open_filter = filter
        return list(self.orders.values())

    def get_account(self):
        return self.account

    def get_all_positions(self):
        return self.positions

    def get_clock(self):
        return self.clock

    def cancel_orders(self):
        self.cancel_calls += 1
        return []

    def close_all_positions(self):
        assert self.cancel_calls == 1, "open orders must be cancelled before positions are closed"
        self.close_calls += 1
        return self.close_result


class Sleeps(list):
    def __call__(self, seconds):
        self.append(seconds)


def broker(client=None, **kwargs):
    client = client or FakeClient()
    sleeps = Sleeps()
    kwargs.setdefault("sleep", sleeps)
    return AlpacaBroker(settings(), client=client, **kwargs), client, sleeps


INTENT = OrderIntent("AAPL", "buy", "cid-1", notional=100.0)


# --- construction and the live gate ------------------------------------------------------------------------------


def test_paper_mode_builds_a_client_on_the_paper_endpoint():
    adapter = AlpacaBroker(settings())
    assert str(adapter._client._base_url.value) == "https://paper-api.alpaca.markets"


def test_paper_mode_refuses_a_client_on_the_live_endpoint():
    with pytest.raises(Exception, match="expected"):
        AlpacaBroker(settings(), client=FakeClient(BaseURL.TRADING_LIVE))


def test_paper_mode_without_keys_and_without_client_raises():
    with pytest.raises(Exception, match="APCA_API_KEY_ID"):
        AlpacaBroker(Settings(_env_file=None, TRADING_MODE="paper"))


@pytest.fixture
def built_clients(monkeypatch):
    built = []

    def build(*args, **kwargs):
        built.append((args, kwargs))
        return FakeClient(BaseURL.TRADING_PAPER if kwargs["paper"] else BaseURL.TRADING_LIVE)

    monkeypatch.setattr(broker_alpaca, "TradingClient", build)
    return built


def test_live_without_confirm_is_refused_and_builds_no_client(built_clients):
    with pytest.raises(LiveTradingRefused, match="--i-understand-live"):
        AlpacaBroker(settings("live", **RISK), confirm_live=False)
    assert built_clients == []


def test_live_without_risk_limits_is_refused_and_builds_no_client(built_clients):
    with pytest.raises(LiveTradingRefused, match="RISK_MAX_ORDER_NOTIONAL"):
        AlpacaBroker(settings("live"), confirm_live=True)
    assert built_clients == []


def test_live_is_refused_even_with_an_injected_client():
    with pytest.raises(LiveTradingRefused):
        AlpacaBroker(settings("live"), confirm_live=True, client=FakeClient(BaseURL.TRADING_LIVE))


def test_live_with_everything_builds_a_live_client(built_clients):
    AlpacaBroker(settings("live", **RISK), confirm_live=True)
    assert built_clients == [((KEY, SECRET), {"paper": False})]


# --- timeouts and alpaca-py's own retry --------------------------------------------------------------------------


def test_every_http_request_carries_a_timeout(monkeypatch):
    seen = []

    def fake_request(self, method, url, **kwargs):
        seen.append((method, url, kwargs))
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(
            {"timestamp": "2025-01-06T15:00:00Z", "is_open": True, "next_open": "2025-01-07T14:30:00Z"}
            | {"next_close": "2025-01-06T21:00:00Z"}
        ).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", fake_request)
    adapter = AlpacaBroker(settings(), timeout=7.5)
    adapter.get_clock()
    assert len(seen) == 1
    assert seen[0][1] == "https://paper-api.alpaca.markets/v2/clock"
    assert seen[0][2]["timeout"] == 7.5


def test_alpaca_py_own_retry_is_disabled(monkeypatch):
    calls = []

    def fake_request(self, method, url, **kwargs):
        calls.append(1)
        response = requests.Response()
        response.status_code = 429
        response._content = b'{"code": 42910000, "message": "slow down"}'
        return response

    monkeypatch.setattr(requests.Session, "request", fake_request)
    sleeps = Sleeps()
    adapter = AlpacaBroker(settings(), max_attempts=1, sleep=sleeps)
    with pytest.raises(RateLimited):
        adapter.get_clock()
    assert len(calls) == 1  # alpaca-py alone would have made 1 + 3 requests and slept 3 s between them


# --- retries -------------------------------------------------------------------------------------------------------


def test_429_twice_then_success_sleeps_twice_within_bounds():
    adapter, client, sleeps = broker(base_delay=0.5, max_delay=8.0)
    client.script = [api_error(429, "slow"), api_error(429, "slow")]
    order = adapter.submit(INTENT)
    assert order.client_order_id == "cid-1"
    assert len(client.orders) == 1
    assert len(sleeps) == 2
    assert 0 <= sleeps[0] <= 0.5
    assert 0 <= sleeps[1] <= 1.0


def test_delay_is_capped_by_max_delay():
    adapter, client, sleeps = broker(max_attempts=6, base_delay=1.0, max_delay=2.0)
    client.script = [api_error(503)] * 5
    adapter.submit(INTENT)
    assert len(sleeps) == 5
    assert all(0 <= s <= 2.0 for s in sleeps)


def test_400_is_not_retried_and_keeps_the_message():
    adapter, client, sleeps = broker()
    client.script = [api_error(400, "insufficient buying power")]
    with pytest.raises(OrderRejected, match="insufficient buying power"):
        adapter.submit(INTENT)
    assert client.submit_calls == 1
    assert sleeps == []


@pytest.mark.parametrize("status", [401, 403, 404, 422])
def test_other_4xx_are_not_retried(status):
    adapter, client, sleeps = broker()
    client.script = [api_error(status, "nope")]
    with pytest.raises(OrderRejected):
        adapter.submit(INTENT)
    assert client.submit_calls == 1 and sleeps == []


def test_5xx_until_attempts_run_out_is_broker_unavailable():
    adapter, client, sleeps = broker(max_attempts=3)
    client.script = [api_error(503), api_error(500), api_error(502)]
    with pytest.raises(BrokerUnavailable, match="HTTP 502"):
        adapter.submit(INTENT)
    assert client.submit_calls == 3
    assert len(sleeps) == 2


def test_429_until_attempts_run_out_is_rate_limited():
    adapter, client, _ = broker(max_attempts=2)
    client.script = [api_error(429), api_error(429)]
    with pytest.raises(RateLimited):
        adapter.submit(INTENT)


def test_reads_are_retried_too():
    adapter, client, sleeps = broker()
    client.clock = None
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise requests.ConnectionError("reset")
        return []

    client.cancel_orders = flaky
    adapter.cancel_all_orders()
    assert len(calls) == 3 and len(sleeps) == 2


def test_unexpected_exceptions_are_not_swallowed():
    adapter, client, _ = broker()
    client.script = [KeyError("bug")]
    with pytest.raises(KeyError):
        adapter.submit(INTENT)


# --- idempotent submit ---------------------------------------------------------------------------------------------


def test_timeout_after_creation_is_retried_by_lookup_and_creates_one_order():
    adapter, client, sleeps = broker()
    client.script = [("after", requests.ReadTimeout("read timed out"))]
    order = adapter.submit(INTENT)
    assert order.client_order_id == "cid-1"
    assert len(client.orders) == 1
    assert client.submit_calls == 1  # the retry found the order and did not submit again
    assert client.lookup_calls == 1
    assert len(sleeps) == 1


def test_timeout_before_creation_is_resubmitted_once_the_lookup_finds_nothing():
    adapter, client, _ = broker()
    client.script = [requests.ConnectTimeout("connect timed out")]
    adapter.submit(INTENT)
    assert client.submit_calls == 2
    assert client.lookup_calls == 1
    assert len(client.orders) == 1


def test_client_order_id_already_exists_returns_the_existing_order():
    adapter, client, sleeps = broker()
    existing = make_order("cid-1", status="filled", filled_qty="2", filled_avg_price="50")
    client.orders["cid-1"] = existing
    order = adapter.submit(INTENT)
    assert order.broker_order_id == str(existing.id)
    assert order.status == "filled" and order.filled_qty == 2.0 and order.filled_avg_price == 50.0
    assert len(client.orders) == 1
    assert sleeps == []


def test_duplicate_answer_without_a_findable_order_is_a_rejection():
    adapter, client, _ = broker()
    client.script = [api_error(422, "client_order_id must be unique")]
    with pytest.raises(OrderRejected):
        adapter.submit(INTENT)
    assert client.submit_calls == 1


def test_a_failing_lookup_does_not_trigger_a_blind_resubmit():
    adapter, client, _ = broker(max_attempts=3)
    client.script = [("after", requests.ReadTimeout("t"))]
    client.lookup_error = requests.ConnectionError("down")
    with pytest.raises(BrokerUnavailable):
        adapter.submit(INTENT)
    assert client.submit_calls == 1
    assert len(client.orders) == 1


def test_get_order_returns_none_for_an_unknown_client_id():
    adapter, _, _ = broker()
    assert adapter.get_order("nope") is None


# --- mapping -------------------------------------------------------------------------------------------------------


def test_submit_builds_a_day_market_order_from_the_intent():
    sent = []
    adapter, client, _ = broker()
    original = client.submit_order
    client.submit_order = lambda request: (sent.append(request), original(request))[1]
    adapter.submit(OrderIntent("MSFT", "sell", "cid-9", qty=1.5))
    request = sent[0]
    assert (request.symbol, request.side.value, request.qty, request.notional) == ("MSFT", "sell", 1.5, None)
    assert request.type.value == "market" and request.time_in_force.value == "day"
    assert request.client_order_id == "cid-9"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("new", "new"),
        ("pending_new", "new"),
        ("accepted", "accepted"),
        ("partially_filled", "partially_filled"),
        ("filled", "filled"),
        ("canceled", "canceled"),
        ("rejected", "rejected"),
        ("expired", "expired"),
        ("held", "other"),
        ("pending_cancel", "other"),
    ],
)
def test_order_status_mapping(raw, expected):
    adapter, client, _ = broker()
    client.orders["c"] = make_order("c", status=raw)
    assert adapter.get_order("c").status == expected


def test_order_fields_are_mapped_to_floats_and_utc():
    adapter, client, _ = broker()
    client.orders["c"] = make_order(
        "c", side="sell", notional=None, qty="1.25", filled_qty="1.25", filled_avg_price="10"
    )
    order = adapter.get_order("c")
    assert (order.symbol, order.side, order.notional, order.qty) == ("AAPL", "sell", None, 1.25)
    assert order.filled_qty == 1.25 and order.filled_avg_price == 10.0
    assert order.submitted_at.utcoffset().total_seconds() == 0


def test_list_open_orders_asks_for_open_orders():
    adapter, client, _ = broker()
    client.orders["a"] = make_order("a")
    result = adapter.list_open_orders()
    assert [o.client_order_id for o in result] == ["a"]
    assert client.open_filter.status.value == "open"


def test_account_and_positions_are_mapped():
    adapter, client, _ = broker()
    client.account = TradeAccount(
        id=uuid4(),
        account_number="X",
        status="ACTIVE",
        equity="1050.5",
        last_equity="1000",
        cash="500.25",
        buying_power="900",
    )
    base = {"asset_id": uuid4(), "exchange": "NASDAQ", "asset_class": "us_equity", "cost_basis": "0"}
    client.positions = [
        Position(**base, symbol="AAPL", qty="2", side="long", avg_entry_price="100", market_value="210"),
        Position(**base, symbol="TSLA", qty="3", side="short", avg_entry_price="50", current_price="48"),
    ]
    snapshot = adapter.get_account()
    assert (snapshot.equity, snapshot.cash, snapshot.buying_power, snapshot.last_equity) == (
        1050.5,
        500.25,
        900.0,
        1000.0,
    )
    assert snapshot.timestamp.utcoffset().total_seconds() == 0
    assert snapshot.positions["AAPL"].qty == 2.0 and snapshot.positions["AAPL"].market_value == 210.0
    assert snapshot.positions["TSLA"].qty == -3.0
    assert snapshot.positions["TSLA"].market_value == -144.0
    assert snapshot.positions["TSLA"].avg_entry_price == 50.0


def test_clock_is_mapped_to_utc():
    adapter, client, _ = broker()
    client.clock = Clock(
        timestamp="2025-01-06T10:00:00-05:00",
        is_open=True,
        next_open="2025-01-07T09:30:00-05:00",
        next_close="2025-01-06T16:00:00-05:00",
    )
    clock = adapter.get_clock()
    assert clock.is_open is True
    assert clock.timestamp == datetime(2025, 1, 6, 15, 0, tzinfo=UTC)
    assert clock.next_close == datetime(2025, 1, 6, 21, 0, tzinfo=UTC)
    assert clock.next_close.utcoffset().total_seconds() == 0


def test_close_all_positions_cancels_open_orders_first():
    adapter, client, _ = broker()
    adapter.close_all_positions()
    assert client.cancel_calls == 1 and client.close_calls == 1
