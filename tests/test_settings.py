import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from investiq.broker.authentification import load_token
from investiq.cli import app
from investiq.settings import Settings, TradingNotAllowed, check_trading_allowed

ENV_VARS = [
    "TRADING_MODE",
    "APCA_API_KEY_ID",
    "APCA_API_SECRET_KEY",
    "API_KEY",
    "SECRET_KEY",
    "INVESTIQ_DATA_DIR",
    "RISK_MAX_POSITION_PCT",
    "RISK_MAX_GROSS_EXPOSURE_PCT",
    "RISK_MAX_ORDER_NOTIONAL",
    "RISK_MAX_ORDERS_PER_DAY",
    "RISK_MAX_DAILY_LOSS_PCT",
    "RISK_ALLOWED_SYMBOLS",
]

KEY_VALUE = "test-key-id-not-real"
SECRET_VALUE = "test-secret-value-not-real"

RISK_ENV = {
    "RISK_MAX_POSITION_PCT": "10",
    "RISK_MAX_GROSS_EXPOSURE_PCT": "50",
    "RISK_MAX_ORDER_NOTIONAL": "100",
    "RISK_MAX_ORDERS_PER_DAY": "5",
    "RISK_MAX_DAILY_LOSS_PCT": "2",
    "RISK_ALLOWED_SYMBOLS": "aapl, msft",
}

runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # no .env in the working directory


def set_env(monkeypatch, **extra):
    for name, value in extra.items():
        monkeypatch.setenv(name, value)


def keys(monkeypatch):
    set_env(monkeypatch, APCA_API_KEY_ID=KEY_VALUE, APCA_API_SECRET_KEY=SECRET_VALUE)


def live_with_everything(monkeypatch, skip=None):
    keys(monkeypatch)
    set_env(monkeypatch, TRADING_MODE="live", **{k: v for k, v in RISK_ENV.items() if k != skip})


def test_defaults_to_paper():
    s = Settings(_env_file=None)
    assert s.trading_mode == "paper"
    assert s.trading_base_url == "https://paper-api.alpaca.markets"


def test_live_base_url(monkeypatch):
    set_env(monkeypatch, TRADING_MODE="live")
    assert Settings(_env_file=None).trading_base_url == "https://api.alpaca.markets"


def test_invalid_mode_rejected(monkeypatch):
    set_env(monkeypatch, TRADING_MODE="demo")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    "name, value",
    [
        ("RISK_MAX_POSITION_PCT", "0"),
        ("RISK_MAX_POSITION_PCT", "100.5"),
        ("RISK_MAX_GROSS_EXPOSURE_PCT", "-1"),
        ("RISK_MAX_GROSS_EXPOSURE_PCT", "101"),
        ("RISK_MAX_ORDER_NOTIONAL", "0"),
        ("RISK_MAX_ORDER_NOTIONAL", "-5"),
        ("RISK_MAX_ORDERS_PER_DAY", "0"),
        ("RISK_MAX_ORDERS_PER_DAY", "-2"),
        ("RISK_MAX_DAILY_LOSS_PCT", "0"),
        ("RISK_MAX_DAILY_LOSS_PCT", "150"),
    ],
)
def test_out_of_range_risk_value_rejected(monkeypatch, name, value):
    set_env(monkeypatch, **{name: value})
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_risk_values_and_symbols_parsed(monkeypatch):
    set_env(monkeypatch, **RISK_ENV)
    s = Settings(_env_file=None)
    assert s.max_position_pct == 10
    assert s.max_orders_per_day == 5
    assert s.allowed_symbols == ["AAPL", "MSFT"]


def test_legacy_key_names_accepted(monkeypatch):
    set_env(monkeypatch, API_KEY=KEY_VALUE, SECRET_KEY=SECRET_VALUE)
    s = Settings(_env_file=None)
    assert s.api_key_id.get_secret_value() == KEY_VALUE
    assert s.api_secret_key.get_secret_value() == SECRET_VALUE
    assert load_token() == (KEY_VALUE, SECRET_VALUE)


def test_load_token_new_names_and_unset(monkeypatch):
    assert load_token() == (None, None)
    keys(monkeypatch)
    assert load_token() == (KEY_VALUE, SECRET_VALUE)


def test_secrets_never_in_repr_or_str(monkeypatch):
    keys(monkeypatch)
    s = Settings(_env_file=None)
    for text in (repr(s), str(s)):
        assert KEY_VALUE not in text
        assert SECRET_VALUE not in text


def test_refuses_missing_keys():
    with pytest.raises(TradingNotAllowed) as exc:
        check_trading_allowed(Settings(_env_file=None), confirm_live=False)
    assert "APCA_API_KEY_ID" in str(exc.value)
    assert "APCA_API_SECRET_KEY" in str(exc.value)


def test_refuses_live_without_confirm(monkeypatch):
    live_with_everything(monkeypatch)
    with pytest.raises(TradingNotAllowed, match="--i-understand-live"):
        check_trading_allowed(Settings(_env_file=None), confirm_live=False)


@pytest.mark.parametrize("missing", [*RISK_ENV])
def test_refuses_live_when_a_risk_field_is_missing(monkeypatch, missing):
    live_with_everything(monkeypatch, skip=missing)
    with pytest.raises(TradingNotAllowed) as exc:
        check_trading_allowed(Settings(_env_file=None), confirm_live=True)
    assert missing in str(exc.value)
    assert KEY_VALUE not in str(exc.value) and SECRET_VALUE not in str(exc.value)


def test_refusal_names_every_missing_item(monkeypatch):
    set_env(monkeypatch, TRADING_MODE="live")
    with pytest.raises(TradingNotAllowed) as exc:
        check_trading_allowed(Settings(_env_file=None), confirm_live=False)
    for item in ["APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "--i-understand-live", *RISK_ENV]:
        assert item in str(exc.value)


def test_allows_paper_with_keys(monkeypatch):
    keys(monkeypatch)
    check_trading_allowed(Settings(_env_file=None), confirm_live=False)


def test_allows_live_with_confirm_and_everything_set(monkeypatch):
    live_with_everything(monkeypatch)
    check_trading_allowed(Settings(_env_file=None), confirm_live=True)


def test_cli_trade_without_keys_exits_3():
    result = runner.invoke(app, ["trade"])
    assert result.exit_code == 3
    assert "APCA_API_KEY_ID" in result.output


def test_cli_trade_live_without_flag_exits_3(monkeypatch):
    live_with_everything(monkeypatch)
    result = runner.invoke(app, ["trade"])
    assert result.exit_code == 3
    assert "--i-understand-live" in result.output
    assert KEY_VALUE not in result.output and SECRET_VALUE not in result.output


def test_cli_trade_live_with_flag_passes_gate(monkeypatch):
    live_with_everything(monkeypatch)
    result = runner.invoke(app, ["trade", "--i-understand-live"])
    assert result.exit_code == 3  # past the gate, refused for the missing --symbols
    assert "--symbols is required" in result.output
    assert "--i-understand-live" not in result.output


def test_cli_trade_invalid_setting_exits_3(monkeypatch):
    set_env(monkeypatch, TRADING_MODE="demo")
    result = runner.invoke(app, ["trade"])
    assert result.exit_code == 3


def test_cli_trade_paper_with_keys_but_no_risk_limits_exits_3(monkeypatch):
    keys(monkeypatch)
    result = runner.invoke(app, ["trade", "--symbols", "AAPL"])
    assert result.exit_code == 3
    assert "unset risk limits" in result.output
