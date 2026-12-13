"""Runtime configuration read from the environment and `.env`, plus the paper/live trading gate.

Importing this module reads nothing; the environment is only read when `Settings()` is built.
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PAPER_BASE_URL = "https://paper-api.alpaca.markets"
LIVE_BASE_URL = "https://api.alpaca.markets"


class TradingNotAllowed(Exception):
    """Raised when the configuration does not allow starting the trading loop."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    trading_mode: Literal["paper", "live"] = Field("paper", validation_alias="TRADING_MODE")

    api_key_id: SecretStr | None = Field(None, validation_alias=AliasChoices("APCA_API_KEY_ID", "API_KEY"))
    api_secret_key: SecretStr | None = Field(None, validation_alias=AliasChoices("APCA_API_SECRET_KEY", "SECRET_KEY"))

    data_dir: Path = Field(Path("data"), validation_alias="INVESTIQ_DATA_DIR")

    max_position_pct: float | None = Field(None, gt=0, le=100, validation_alias="RISK_MAX_POSITION_PCT")
    max_gross_exposure_pct: float | None = Field(None, gt=0, le=100, validation_alias="RISK_MAX_GROSS_EXPOSURE_PCT")
    max_order_notional: float | None = Field(None, gt=0, validation_alias="RISK_MAX_ORDER_NOTIONAL")
    max_orders_per_day: int | None = Field(None, gt=0, validation_alias="RISK_MAX_ORDERS_PER_DAY")
    max_daily_loss_pct: float | None = Field(None, gt=0, le=100, validation_alias="RISK_MAX_DAILY_LOSS_PCT")
    allowed_symbols: Annotated[list[str], NoDecode] = Field(
        default_factory=list, validation_alias="RISK_ALLOWED_SYMBOLS"
    )

    telegram_bot_token: SecretStr | None = Field(None, validation_alias="TELEGRAM_BOT_TOKEN")
    telegram_chat_id: str | None = Field(None, validation_alias="TELEGRAM_CHAT_ID")

    @field_validator("allowed_symbols", mode="before")
    @classmethod
    def _split_symbols(cls, value):
        if isinstance(value, str):
            value = value.split(",")
        return [s.strip().upper() for s in value if s.strip()]

    @property
    def trading_base_url(self) -> str:
        return LIVE_BASE_URL if self.trading_mode == "live" else PAPER_BASE_URL


# Env var name of each risk limit, in the order they are reported.
_RISK_FIELDS = {
    "max_position_pct": "RISK_MAX_POSITION_PCT",
    "max_gross_exposure_pct": "RISK_MAX_GROSS_EXPOSURE_PCT",
    "max_order_notional": "RISK_MAX_ORDER_NOTIONAL",
    "max_orders_per_day": "RISK_MAX_ORDERS_PER_DAY",
    "max_daily_loss_pct": "RISK_MAX_DAILY_LOSS_PCT",
}


def check_trading_allowed(settings: Settings, confirm_live: bool) -> None:
    """Raise TradingNotAllowed naming every unmet requirement. Never includes key values."""
    problems = []
    if settings.api_key_id is None:
        problems.append("missing APCA_API_KEY_ID")
    if settings.api_secret_key is None:
        problems.append("missing APCA_API_SECRET_KEY")
    if settings.trading_mode == "live":
        if not confirm_live:
            problems.append("live trading needs --i-understand-live")
        for field, env_name in _RISK_FIELDS.items():
            if getattr(settings, field) is None:
                problems.append(f"missing {env_name}")
        if not settings.allowed_symbols:
            problems.append("missing RISK_ALLOWED_SYMBOLS")
    if problems:
        raise TradingNotAllowed("; ".join(problems))
