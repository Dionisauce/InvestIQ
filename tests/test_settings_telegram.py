import pytest

from investiq.settings import Settings, check_trading_allowed


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TRADING_MODE", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # no .env in the working directory


def test_telegram_settings_default_to_none():
    s = Settings()
    assert s.telegram_bot_token is None and s.telegram_chat_id is None


def test_telegram_settings_read_from_env_and_token_is_secret(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:fake-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "-100123")
    s = Settings()
    assert s.telegram_bot_token.get_secret_value() == "123:fake-token"
    assert s.telegram_chat_id == "-100123"
    assert "fake-token" not in repr(s)


def test_telegram_settings_are_not_needed_to_trade(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "k")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "s")
    check_trading_allowed(Settings(), confirm_live=False)  # does not raise without Telegram
