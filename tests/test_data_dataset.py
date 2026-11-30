import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from investiq.cli import app
from investiq.data import dataset, store
from investiq.data.dataset import build_panel, gap_report, load_panel, save_panel

ET = "America/New_York"
JULY = pd.bdate_range("2024-07-08", periods=25)  # no NYSE holiday in this stretch


def bars(days, seed: int, start_price: float = 100.0) -> pd.DataFrame:
    """Regular-session 30-minute bars (09:30 .. 15:30 ET) for the given session dates, random-walk prices."""
    t = pd.DatetimeIndex(
        [pd.Timestamp(f"{d:%Y-%m-%d} {h:02d}:{m:02d}", tz=ET) for d in days for h in range(9, 16) for m in (0, 30)]
    )
    t = t[(t.hour > 9) | (t.minute >= 30)].tz_convert("UTC")
    n = len(t)
    rng = np.random.default_rng(seed)
    close = start_price + np.cumsum(rng.normal(0, 1, n))
    open_ = np.r_[start_price, close[:-1]]
    return pd.DataFrame(
        {
            "t": t,
            "open": open_,
            "high": np.maximum(open_, close) + 0.5,
            "low": np.minimum(open_, close) - 0.5,
            "close": close,
            "volume": rng.integers(100, 1000, n).astype(float),
            "trade_count": 10.0,
            "vwap": close,
        }
    )


def write(data_dir, symbol: str, frame: pd.DataFrame) -> None:
    path = store.bars_path(symbol, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def drop_hours(frame: pd.DataFrame, day: str, hours: list[str]) -> pd.DataFrame:
    """Remove the 30-minute bars of the given hourly bars (starts like '10:30' ET) on one session."""
    local = frame["t"].dt.tz_convert(ET)
    keep = pd.Series(True, index=frame.index)
    for hour in hours:
        start = pd.Timestamp(f"{day} {hour}", tz=ET)
        keep &= ~((local >= start) & (local < start + pd.Timedelta(hours=1)))
    return frame[keep].reset_index(drop=True)


def assert_panels_equal(a, b) -> None:
    assert sorted(a.fields) == sorted(b.fields)  # load_panel orders fields: base first, then by name
    for name in a.fields:
        pd.testing.assert_frame_equal(a.fields[name], b.fields[name], check_freq=False)


def test_columns_are_symbol_names_and_independent_of_file_order(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    data = {s: bars(JULY, seed) for s, seed in {"AAA": 1, "BBB": 2, "CCC": 3}.items()}
    for symbol in ("AAA", "BBB", "CCC"):
        write(first, symbol, data[symbol])
    for symbol in ("CCC", "AAA", "BBB"):
        write(second, symbol, data[symbol])

    one = build_panel(["AAA", "BBB", "CCC"], first, "1H")
    two = build_panel(["CCC", "BBB", "AAA"], second, "1H")

    assert_panels_equal(one, two)
    assert one.symbols == ["AAA", "BBB", "CCC"]
    assert all(list(frame.columns) == ["AAA", "BBB", "CCC"] for frame in one.fields.values())
    assert {"open", "high", "low", "close", "volume", "RSI_hours", "ADX_days"} <= set(one.fields)
    assert str(one.index.tz) == "UTC"


def test_reused_ticker_has_no_values_before_valid_from(tmp_path):
    old = bars(pd.bdate_range("2017-06-05", periods=5), seed=7)
    new = bars(pd.bdate_range("2019-03-27", periods=8), seed=8, start_price=50.0)
    write(tmp_path, "DOW", pd.concat([old, new], ignore_index=True))
    write(tmp_path, "AAA", pd.concat([old, new], ignore_index=True))

    panel = build_panel(["AAA", "DOW"], tmp_path, "1H")

    cut = pd.Timestamp("2019-04-02", tz=ET)
    assert (panel.index < cut).sum() > 0
    for name, frame in panel.fields.items():
        assert frame.loc[panel.index < cut, "DOW"].isna().all(), name
    assert panel.fields["close"].loc[panel.index >= cut, "DOW"].notna().all()
    assert panel.fields["close"].loc[panel.index < cut, "AAA"].notna().all()


def test_ticker_with_only_old_bars_fails_loudly(tmp_path):
    write(tmp_path, "DOW", bars(pd.bdate_range("2017-06-05", periods=5), seed=7))
    with pytest.raises(ValueError, match="DOW: no bars on or after"):
        build_panel(["DOW"], tmp_path, "1H")


def test_no_backfill_before_a_late_symbol_starts(tmp_path):
    write(tmp_path, "AAA", bars(JULY, seed=1))
    write(tmp_path, "LATE", bars(JULY[10:], seed=2))

    panel = build_panel(["AAA", "LATE"], tmp_path, "1H")

    first = panel.fields["close"]["LATE"].first_valid_index()
    assert first == pd.Timestamp(f"{JULY[10]:%Y-%m-%d} 09:30", tz=ET)
    for name, frame in panel.fields.items():
        assert frame.loc[panel.index < first, "LATE"].isna().all(), name
    assert panel.fields["close"]["AAA"].notna().all()


def test_ffill_is_limited_to_one_bar_and_gaps_are_reported(tmp_path):
    day = f"{JULY[5]:%Y-%m-%d}"
    write(tmp_path, "AAA", bars(JULY, seed=1))
    write(tmp_path, "HOLE3", drop_hours(bars(JULY, seed=2), day, ["10:30", "11:30", "12:30"]))
    write(tmp_path, "HOLE1", drop_hours(bars(JULY, seed=3), day, ["13:30"]))

    panel = build_panel(["AAA", "HOLE1", "HOLE3"], tmp_path, "1H")
    close = panel.fields["close"]
    at = lambda hhmm: pd.Timestamp(f"{day} {hhmm}", tz=ET)  # noqa: E731

    assert close["HOLE3"][[at("10:30"), at("11:30"), at("12:30")]].isna().tolist() == [False, True, True]
    assert close.loc[at("10:30"), "HOLE3"] == close.loc[at("09:30"), "HOLE3"]
    assert close["HOLE3"].isna().sum() == 2
    assert close["HOLE1"].notna().all()
    for name in ("open", "high", "low"):
        assert panel.fields[name].loc[at("13:30"), "HOLE1"] == close.loc[at("12:30"), "HOLE1"]
    assert np.isnan(panel.fields["volume"].loc[at("13:30"), "HOLE1"])

    report = gap_report(panel)
    assert report.to_dict("records") == [
        {"symbol": "HOLE3", "start": at("10:30"), "end": at("12:30"), "bars_missing": 3}
    ]


def test_gap_report_is_empty_without_gaps(tmp_path):
    write(tmp_path, "AAA", bars(JULY, seed=1))
    write(tmp_path, "BBB", bars(JULY[3:], seed=2))
    report = gap_report(build_panel(["AAA", "BBB"], tmp_path, "1H"))
    assert report.empty and list(report.columns) == ["symbol", "start", "end", "bars_missing"]


def test_indicators_are_computed_per_symbol(tmp_path):
    write(tmp_path, "AAA", bars(JULY, seed=1))
    write(tmp_path, "BBB", bars(JULY, seed=2))
    before = build_panel(["AAA", "BBB"], tmp_path, "1H")

    write(tmp_path, "BBB", bars(JULY, seed=99, start_price=300.0))
    after = build_panel(["AAA", "BBB"], tmp_path, "1H")

    indicators = [f for f in before.fields if f not in dataset.BASE_FIELDS]
    assert len(indicators) == 14
    for name in before.fields:
        pd.testing.assert_series_equal(before.fields[name]["AAA"], after.fields[name]["AAA"], check_freq=False)
    assert not before.fields["RSI_hours"]["BBB"].equals(after.fields["RSI_hours"]["BBB"])
    assert before.fields["RSI_hours"]["AAA"].notna().any()


@pytest.mark.parametrize("timeframe", ["1H", "1D"])
def test_cutting_the_stores_never_changes_earlier_rows(tmp_path, timeframe):
    full_dir = tmp_path / "full"
    data = {
        "AAA": bars(JULY, seed=1),
        "BBB": drop_hours(bars(JULY, seed=2), f"{JULY[6]:%Y-%m-%d}", ["09:30", "10:30"]),
        "CCC": bars(JULY[8:], seed=3),
    }
    for symbol, frame in data.items():
        write(full_dir, symbol, frame)
    full = build_panel(list(data), full_dir, timeframe)

    rng = np.random.default_rng(0)
    for k, i in enumerate(rng.choice(np.arange(1, len(full.index)), size=10, replace=False)):
        cut = full.index[i]
        cut_dir = tmp_path / f"cut{k}"
        cut_data = {s: f[f["t"] < cut].reset_index(drop=True) for s, f in data.items()}
        present = [s for s, f in cut_data.items() if not f.empty]  # a symbol with no bar yet has no store
        for symbol in present:
            write(cut_dir, symbol, cut_data[symbol])
        truncated = build_panel(present, cut_dir, timeframe)
        assert len(truncated.index) == i
        for name, frame in full.fields.items():
            pd.testing.assert_frame_equal(
                truncated.fields[name], frame.iloc[:i][present], check_freq=False, obj=f"{name}@{cut}"
            )


def test_daily_panel_has_one_bar_per_session(tmp_path):
    write(tmp_path, "AAA", bars(JULY, seed=1))
    panel = build_panel(["AAA"], tmp_path, "1D")
    assert len(panel.index) == len(JULY)
    assert panel.index[0] == pd.Timestamp(f"{JULY[0]:%Y-%m-%d} 09:30", tz=ET)


def test_without_indicators_only_base_fields(tmp_path):
    write(tmp_path, "AAA", bars(JULY, seed=1))
    assert list(build_panel(["AAA"], tmp_path, "1H", with_indicators=False).fields) == dataset.BASE_FIELDS


def test_save_and_load_round_trip(tmp_path):
    write(tmp_path, "AAA", bars(JULY, seed=1))
    write(tmp_path, "BBB", bars(JULY[4:], seed=2))
    panel = build_panel(["AAA", "BBB"], tmp_path, "1H")

    folder = save_panel(panel, tmp_path)

    assert folder == tmp_path / "processed" / "1H"
    assert (folder / "close.parquet").exists() and (folder / "RSI_hours.parquet").exists()
    loaded = load_panel(tmp_path, "1H")
    assert loaded.timeframe == "1H"
    assert_panels_equal(panel, loaded)

    small = build_panel(["AAA"], tmp_path, "1H", with_indicators=False)
    save_panel(small, tmp_path)
    assert sorted(p.stem for p in folder.glob("*.parquet")) == sorted(dataset.BASE_FIELDS)


def test_bad_inputs(tmp_path):
    write(tmp_path, "AAA", bars(JULY, seed=1))
    with pytest.raises(ValueError, match="timeframe"):
        build_panel(["AAA"], tmp_path, "5Min")
    with pytest.raises(ValueError, match="no symbols"):
        build_panel([], tmp_path, "1H")
    with pytest.raises(FileNotFoundError):
        build_panel(["AAA", "MISSING"], tmp_path, "1H")
    with pytest.raises(FileNotFoundError, match="features build"):
        load_panel(tmp_path, "1D")


runner = CliRunner()


@pytest.fixture
def cli_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("INVESTIQ_DATA_DIR", str(tmp_path))
    day = f"{JULY[5]:%Y-%m-%d}"
    write(tmp_path, "AAA", bars(JULY, seed=1))
    write(tmp_path, "BBB", drop_hours(bars(JULY, seed=2), day, ["10:30", "11:30"]))
    return tmp_path


def test_features_build_writes_the_panel_and_prints_the_gap_summary(cli_data_dir):
    result = runner.invoke(app, ["features", "build", "--symbols", "aaa, bbb", "--timeframe", "1H"])
    assert result.exit_code == 0, result.output
    assert "2 symbols" in result.output and "gaps longer than 1 bar: 1 in 1 symbols" in result.output
    assert "BBB: 1 gaps, 2 bars missing" in result.output
    assert (cli_data_dir / "processed" / "1H" / "close.parquet").exists()


def test_features_build_without_data_exits_1(cli_data_dir):
    result = runner.invoke(app, ["features", "build", "--symbols", "NOPE"])
    assert result.exit_code == 1


def test_features_build_rejects_unknown_timeframe(cli_data_dir):
    assert runner.invoke(app, ["features", "build", "--timeframe", "5Min"]).exit_code == 2


def test_legacy_builder_is_still_registered(monkeypatch):
    from investiq.data import build

    called = []
    monkeypatch.setattr(build, "build_all", lambda: called.append(True))
    assert runner.invoke(app, ["features", "build-legacy"]).exit_code == 0
    assert called == [True]
