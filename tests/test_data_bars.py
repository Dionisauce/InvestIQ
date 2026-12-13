import pandas as pd
import pytest
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.models import BarSet
from pydantic import SecretStr

from investiq.data import bars, store
from investiq.settings import Settings


def raw_bar(t, o=10.0, h=11.0, low=9.0, c=10.5, v=100, n=7, vw=10.2):
    return {"t": t, "o": o, "h": h, "l": low, "c": c, "v": v, "n": n, "vw": vw}


class FakeClient:
    """Stands in for StockHistoricalDataClient; never touches the network."""

    def __init__(self, raw=None):
        self.raw = raw or {}
        self.requests = []

    def get_stock_bars(self, request):
        self.requests.append(request)
        return BarSet(self.raw)


def test_request_is_adjusted_all_and_sip():
    client = FakeClient({"AAPL": [raw_bar("2024-01-02T14:30:00Z")]})
    bars.fetch_bars(client, "AAPL", "2017-01-01")
    (request,) = client.requests
    assert request.adjustment == Adjustment.ALL
    assert request.feed == DataFeed.SIP
    assert request.symbol_or_symbols == "AAPL"
    assert request.timeframe.amount == 30 and request.timeframe.unit.value == "Min"
    fields = request.to_request_fields()
    assert fields["adjustment"] == "all" and fields["feed"] == "sip"
    assert fields["start"] == "2017-01-01T00:00:00+00:00"


def test_columns_utc_sorted_and_deduplicated():
    client = FakeClient(
        {
            "AAPL": [
                raw_bar("2024-01-02T15:00:00Z", c=2.0),
                raw_bar("2024-01-02T14:30:00Z", c=1.0),
                raw_bar("2024-01-02T14:30:00Z", c=1.5),
            ]
        }
    )
    df = bars.fetch_bars(client, "AAPL", "2024-01-01")
    assert list(df.columns) == bars.COLUMNS
    assert str(df["t"].dt.tz) == "UTC"
    assert df["t"].is_monotonic_increasing
    assert df["close"].tolist() == [1.5, 2.0]


@pytest.mark.parametrize("raw", [{}, {"AAPL": []}])
def test_empty_response_returns_empty_frame_with_columns(raw):
    df = bars.fetch_bars(FakeClient(raw), "AAPL", "2024-01-01")
    assert df.empty
    assert list(df.columns) == bars.COLUMNS


def test_unsupported_timeframe_rejected():
    with pytest.raises(ValueError, match="timeframe"):
        bars.fetch_bars(FakeClient(), "AAPL", "2024-01-01", timeframe="banana")


def test_make_client_names_missing_keys(monkeypatch):
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    monkeypatch.delenv("SECRET_KEY", raising=False)
    settings = Settings(_env_file=None, APCA_API_KEY_ID="sekrit-key-value")
    with pytest.raises(bars.MissingApiKeys, match="APCA_API_SECRET_KEY") as exc:
        bars.make_client(settings)
    assert "sekrit" not in str(exc.value)


def test_make_client_with_keys():
    settings = Settings(_env_file=None)
    settings.api_key_id, settings.api_secret_key = SecretStr("k"), SecretStr("s")
    assert bars.make_client(settings) is not None


T0, T1, T2 = "2024-01-02T14:30:00Z", "2024-01-02T15:00:00Z", "2024-01-02T15:30:00Z"


def three_bars(**changes):
    first = raw_bar(T0)
    first.update(changes)
    return {"AAPL": [first, raw_bar(T1), raw_bar(T2)]}


def test_refresh_writes_one_parquet_per_symbol(tmp_path):
    result = store.refresh("AAPL", FakeClient(three_bars()), tmp_path)
    assert (tmp_path / "bars" / "30Min" / "AAPL.parquet").exists()
    assert result.rows == 3 and result.changed_past is False
    assert result.first == pd.Timestamp(T0) and result.last == pd.Timestamp(T2)
    assert store.load("AAPL", tmp_path)["close"].tolist() == [10.5] * 3


def test_changed_past_false_when_upstream_unchanged(tmp_path):
    store.refresh("AAPL", FakeClient(three_bars()), tmp_path)
    assert store.refresh("AAPL", FakeClient(three_bars()), tmp_path).changed_past is False


def test_changed_past_false_when_only_new_bars_are_added(tmp_path):
    store.refresh("AAPL", FakeClient(three_bars()), tmp_path)
    more = three_bars()
    more["AAPL"].append(raw_bar("2024-01-02T16:00:00Z"))
    result = store.refresh("AAPL", FakeClient(more), tmp_path)
    assert result.rows == 4 and result.changed_past is False


def test_changed_past_true_when_an_old_bar_is_rewritten(tmp_path):
    store.refresh("AAPL", FakeClient(three_bars()), tmp_path)
    result = store.refresh("AAPL", FakeClient(three_bars(c=5.25)), tmp_path)
    assert result.changed_past is True
    assert store.load("AAPL", tmp_path)["close"].iloc[0] == 5.25


def test_change_below_tolerance_is_not_a_change(tmp_path):
    store.refresh("AAPL", FakeClient(three_bars()), tmp_path)
    assert store.refresh("AAPL", FakeClient(three_bars(c=10.5 * (1 + 1e-12))), tmp_path).changed_past is False


def test_failure_mid_write_keeps_old_file(tmp_path, monkeypatch):
    store.refresh("AAPL", FakeClient(three_bars()), tmp_path)
    path = tmp_path / "bars" / "30Min" / "AAPL.parquet"
    before = path.read_bytes()

    def broken_to_parquet(self, target, **kwargs):
        with open(target, "wb") as handle:
            handle.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken_to_parquet)
    with pytest.raises(OSError):
        store.refresh("AAPL", FakeClient(three_bars(c=5.25)), tmp_path)

    assert path.read_bytes() == before
    assert [p.name for p in path.parent.iterdir()] == ["AAPL.parquet"]


def test_empty_download_keeps_old_file(tmp_path):
    store.refresh("AAPL", FakeClient(three_bars()), tmp_path)
    with pytest.raises(ValueError, match="no bars"):
        store.refresh("AAPL", FakeClient({}), tmp_path)
    assert len(store.load("AAPL", tmp_path)) == 3


@pytest.mark.parametrize("symbol", ["../x", "a/b", "", "aapl"])
def test_symbol_is_validated_before_touching_disk(symbol, tmp_path):
    with pytest.raises(ValueError, match="invalid symbol"):
        store.bars_path(symbol, tmp_path)
