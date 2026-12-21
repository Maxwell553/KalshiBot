"""Configuration and environment settings for the Kalshi weather bot.

Verified against Kalshi official documentation (docs.kalshi.com):
- Demo Trade API (recommended): https://external-api.demo.kalshi.co/trade-api/v2
  (legacy compatible host: https://demo-api.kalshi.co/trade-api/v2)
- Production Public Market Data (read-only): https://external-api.kalshi.com/trade-api/v2
  (legacy compatible host: https://api.elections.kalshi.com/trade-api/v2)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Official Kalshi demo REST API hosts (verified at docs.kalshi.com/getting_started/api_environments)
ALLOWED_DEMO_HOSTS: frozenset[str] = frozenset(
    {
        "external-api.demo.kalshi.co",
        "demo-api.kalshi.co",
    }
)

# Official Kalshi LIVE production REST API hosts (unlocked ONLY via two-key confirmation)
ALLOWED_PROD_HOSTS: frozenset[str] = frozenset(
    {
        "external-api.kalshi.com",
        "api.elections.kalshi.com",
    }
)

LIVE_PRODUCTION_CONFIRM_PHRASE = "I_UNDERSTAND_REAL_MONEY_RISK"

DEFAULT_DEMO_TRADING_BASE_URL = "https://external-api.demo.kalshi.co/trade-api/v2"
DEFAULT_PUBLIC_MARKET_DATA_BASE_URL = "https://external-api.kalshi.com/trade-api/v2"

# Default Open-Meteo ensemble models that support static/meta.json run timestamps
DEFAULT_OPEN_METEO_MODELS: tuple[str, ...] = (
    "ncep_gefs025",
    "ecmwf_ifs025_ensemble",
    "ecmwf_aifs025_ensemble",
    "cmc_gem_geps",
)


class SafetyLimits(BaseSettings):
    """Hard safety caps and kill-switch configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    kill_switch: bool = Field(default=False, alias="KALSHI_KILL_SWITCH")
    kill_switch_file: Path = Field(
        default=Path("./KILL_SWITCH"),
        alias="KALSHI_KILL_SWITCH_FILE",
    )
    max_contracts_per_order: int = Field(
        default=10,
        ge=1,
        alias="KALSHI_MAX_CONTRACTS_PER_ORDER",
    )
    max_open_exposure_dollars: float = Field(
        default=50.0,
        gt=0.0,
        alias="KALSHI_MAX_OPEN_EXPOSURE_DOLLARS",
    )
    max_orders_per_hour: int = Field(
        default=20,
        ge=1,
        alias="KALSHI_MAX_ORDERS_PER_HOUR",
    )
    max_daily_loss_dollars: float = Field(
        default=25.0,
        gt=0.0,
        alias="KALSHI_MAX_DAILY_LOSS_DOLLARS",
    )
    trading_env: str = Field(
        default="demo",
        alias="KALSHI_TRADING_ENV",
    )
    live_production_confirmation: str = Field(
        default="",
        alias="KALSHI_ALLOW_LIVE_PRODUCTION_TRADING",
    )
    max_single_market_exposure_dollars: float = Field(
        default=0.0,
        ge=0.0,
        alias="KALSHI_MAX_SINGLE_MARKET_EXPOSURE_DOLLARS",
    )
    min_cash_reserve_dollars: float = Field(
        default=0.50,
        ge=0.0,
        alias="KALSHI_MIN_CASH_RESERVE_DOLLARS",
    )
    max_obs_age_minutes: int = Field(
        default=120,
        ge=15,
        alias="KALSHI_MAX_OBS_AGE_MINUTES",
    )
    max_forecast_age_hours: int = Field(
        default=24,
        ge=6,
        alias="KALSHI_MAX_FORECAST_AGE_HOURS",
    )


class StrategyConfig(BaseSettings):
    """Stage 2/3 trading strategy rules and regional correlation controls."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    maker_safety_margin: float = Field(
        default=0.04,
        ge=0.005,
        le=0.5,
        alias="KALSHI_MAKER_SAFETY_MARGIN",
    )
    taker_safety_margin: float = Field(
        default=0.06,
        ge=0.01,
        le=0.5,
        alias="KALSHI_TAKER_SAFETY_MARGIN",
    )
    allow_taker: bool = Field(default=True, alias="KALSHI_ALLOW_TAKER")
    kelly_fraction: float = Field(
        default=0.15,
        gt=0.0,
        le=1.0,
        alias="KALSHI_KELLY_FRACTION",
    )
    aggressive_longshot_maker: bool = Field(
        default=True,
        alias="KALSHI_AGGRESSIVE_LONGSHOT_MAKER",
    )
    max_dollars_per_trade: float = Field(
        default=5.0,
        gt=0.0,
        alias="KALSHI_MAX_DOLLARS_PER_TRADE",
    )
    max_region_exposure_dollars: float = Field(
        default=15.0,
        gt=0.0,
        alias="KALSHI_MAX_REGION_EXPOSURE_DOLLARS",
    )
    min_minutes_to_close: int = Field(
        default=90,
        ge=5,
        alias="KALSHI_MIN_MINUTES_TO_CLOSE",
    )
    stale_order_minutes: int = Field(
        default=45,
        ge=1,
        alias="KALSHI_STALE_ORDER_MINUTES",
    )
    trade_rain_markets: bool = Field(
        default=False,
        alias="KALSHI_TRADE_RAIN_MARKETS",
    )
    use_prod_reference_oracle: bool = Field(
        default=False,
        alias="KALSHI_USE_PROD_REFERENCE_ORACLE",
    )
    # $50k+ Scaling controls (opt-in / backward-compatible defaults so existing flows stay untouched)
    enable_scaled_channels: bool = Field(
        default=False,
        alias="KALSHI_ENABLE_SCALED_CHANNELS",
    )
    enable_favorite_buy_maker: bool = Field(
        default=False,
        alias="KALSHI_ENABLE_FAVORITE_BUY_MAKER",
    )
    enable_dsm_bond_channel: bool = Field(
        default=False,
        alias="KALSHI_ENABLE_DSM_BOND_CHANNEL",
    )
    ladder_levels: int = Field(
        default=1,
        ge=1,
        le=3,
        alias="KALSHI_LADDER_LEVELS",
    )
    max_clip_contracts_per_level: int = Field(
        default=150,
        ge=1,
        alias="KALSHI_MAX_CLIP_CONTRACTS_PER_LEVEL",
    )
    enable_ws_toxic_guard: bool = Field(
        default=False,
        alias="KALSHI_ENABLE_WS_TOXIC_GUARD",
    )
    enable_live_informed_alpha: bool = Field(
        default=False,
        alias="KALSHI_ENABLE_LIVE_INFORMED_ALPHA",
    )
    enable_scaled_capacity: bool = Field(
        default=False,
        alias="KALSHI_ENABLE_SCALED_CAPACITY",
    )
    enable_overnight_alpha: bool = Field(
        default=False,
        alias="KALSHI_ENABLE_OVERNIGHT_ALPHA",
    )

    overnight_entry_filter: Literal["original", "spread", "spread_depth"] = Field(
        default="original",
        alias="KALSHI_OVERNIGHT_ENTRY_FILTER",
    )

    @model_validator(mode="after")
    def validate_overnight_alpha(self) -> "StrategyConfig":
        if self.overnight_entry_filter != "original" and not self.enable_overnight_alpha:
            raise ValueError("Overnight entry filters require overnight alpha.")
        if self.enable_overnight_alpha and (
            not self.enable_live_informed_alpha or self.enable_scaled_capacity
            or self.use_prod_reference_oracle or not self.enable_favorite_buy_maker
            or not self.trade_rain_markets or self.min_minutes_to_close != 90
            or self.ladder_levels != 1
        ):
            raise ValueError(
                "Overnight alpha requires unscaled live-informed alpha, favorites and rain, "
                "one rung, a 90-minute close window and no reference oracle."
            )
        return self


class BotSettings(BaseSettings):
    """Top-level application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Execution venue & concurrency controls deliberately outside frozen strategy profiles.
    coordinated_reads: bool = Field(default=False, alias="KALSHI_COORDINATED_READS")
    gateway_observations: bool = Field(default=False, alias="KALSHI_GATEWAY_OBSERVATIONS")
    madis_observations: bool = Field(default=False, alias="KALSHI_MADIS_OBSERVATIONS")
    background_observations: bool = Field(default=False, alias="KALSHI_BACKGROUND_OBSERVATIONS")
    mirror_public_makers: bool = Field(default=False, alias="KALSHI_MIRROR_PUBLIC_MAKERS")
    enable_diversified_maker: bool = Field(
        default=False, alias="KALSHI_ENABLE_DIVERSIFIED_MAKER"
    )
    diversified_max_event_exposure_pct: float = Field(
        default=0.15, gt=0.0, le=1.0, alias="KALSHI_MAX_EVENT_EXPOSURE_PCT"
    )
    diversified_max_city_day_exposure_pct: float = Field(
        default=0.20, gt=0.0, le=1.0, alias="KALSHI_MAX_CITY_DAY_EXPOSURE_PCT"
    )
    allow_live_real_world_taker: bool = Field(
        default=False, alias="KALSHI_ALLOW_LIVE_REAL_WORLD_TAKER"
    )
    d0_max_obs_age_minutes: int = Field(
        default=20, ge=0, alias="KALSHI_D0_MAX_OBS_AGE_MINUTES"
    )
    mid_lookback_minutes: int = Field(
        default=30, ge=0, alias="KALSHI_MID_LOOKBACK_MINUTES"
    )
    autoexit_cooldown_minutes: int = Field(
        default=30, ge=0, alias="KALSHI_AUTOEXIT_COOLDOWN_MINUTES"
    )
    # API base URLs
    trading_base_url: str = Field(
        default=DEFAULT_DEMO_TRADING_BASE_URL,
        alias="KALSHI_TRADING_BASE_URL",
    )
    market_data_base_url: str = Field(
        default=DEFAULT_PUBLIC_MARKET_DATA_BASE_URL,
        alias="KALSHI_MARKET_DATA_BASE_URL",
    )

    # Demo credentials (never printed or logged; unused during Stage 1 read-only collection)
    api_key_id: Optional[SecretStr] = Field(default=None, alias="KALSHI_API_KEY_ID")
    private_key_path: Optional[Path] = Field(
        default=None,
        alias="KALSHI_PRIVATE_KEY_PATH",
    )

    # Stage 1 collector settings
    db_path: Path = Field(
        default=Path("./data/kalshi_weather.sqlite"),
        alias="KALSHI_DB_PATH",
    )
    poll_interval_minutes: int = Field(
        default=5,
        ge=1,
        alias="KALSHI_POLL_INTERVAL_MINUTES",
    )
    nws_user_agent: str = Field(
        default="kalshi-weather-research/0.1 (weather-research@example.com)",
        alias="NWS_USER_AGENT",
    )
    open_meteo_models_raw: str = Field(
        default=",".join(DEFAULT_OPEN_METEO_MODELS),
        alias="OPEN_METEO_MODELS",
    )
    fetch_orderbooks: bool = Field(default=True, alias="KALSHI_FETCH_ORDERBOOKS")
    orderbook_depth: int = Field(default=5, ge=0, le=100, alias="KALSHI_ORDERBOOK_DEPTH")

    # Embedded safety limits & strategy settings
    safety: SafetyLimits = Field(default_factory=SafetyLimits)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)

    @model_validator(mode="after")
    def validate_overnight_maker(self) -> "BotSettings":
        if self.strategy.enable_overnight_alpha and (
            self.mirror_public_makers or not self.enable_diversified_maker
        ):
            raise ValueError("Overnight alpha requires diversified makers without mirroring.")
        return self

    @field_validator("private_key_path", mode="before")
    @classmethod
    def _empty_path_to_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("trading_base_url", "market_data_base_url")
    @classmethod
    def _strip_trailing_slash(cls, v: str) -> str:
        return v.strip().rstrip("/")

    @property
    def open_meteo_models(self) -> list[str]:
        return [m.strip() for m in self.open_meteo_models_raw.split(",") if m.strip()]

    def redacted_summary(self) -> dict[str, object]:
        """Return a safe, loggable dict with secrets completely redacted."""
        return {
            "trading_base_url": self.trading_base_url,
            "market_data_base_url": self.market_data_base_url,
            "api_key_configured": self.api_key_id is not None
            and bool(self.api_key_id.get_secret_value().strip()),
            "private_key_path_configured": self.private_key_path is not None,
            "db_path": str(self.db_path),
            "coordinated_reads": self.coordinated_reads,
            "background_observations": self.background_observations,
            "gateway_observations": self.gateway_observations,
            "madis_observations": self.madis_observations,
            "poll_interval_minutes": self.poll_interval_minutes,
            "open_meteo_models": self.open_meteo_models,
            "fetch_orderbooks": self.fetch_orderbooks,
            "orderbook_depth": self.orderbook_depth,
            "safety": {
                "trading_env": self.safety.trading_env,
                "live_production_armed": (
                    self.safety.trading_env.strip().lower() == "production"
                    and self.safety.live_production_confirmation.strip()
                    == LIVE_PRODUCTION_CONFIRM_PHRASE
                ),
                "kill_switch": self.safety.kill_switch,
                "kill_switch_file": str(self.safety.kill_switch_file),
                "max_contracts_per_order": self.safety.max_contracts_per_order,
                "max_open_exposure_dollars": self.safety.max_open_exposure_dollars,
                "max_single_market_exposure_dollars": self.safety.max_single_market_exposure_dollars,
                "min_cash_reserve_dollars": self.safety.min_cash_reserve_dollars,
                "max_orders_per_hour": self.safety.max_orders_per_hour,
                "max_daily_loss_dollars": self.safety.max_daily_loss_dollars,
                "max_obs_age_minutes": self.safety.max_obs_age_minutes,
                "max_forecast_age_hours": self.safety.max_forecast_age_hours,
            },
        }


def load_settings(env_file: Path | str | None = None) -> BotSettings:
    """Load `BotSettings` from the default `.env` or an explicit `env_file` (e.g. `.env.live`).

    Passing `env_file` propagates `_env_file` into the nested `SafetyLimits` and
    `StrategyConfig` models as well so production settings never inherit demo `.env` values.
    """
    if env_file is None:
        return BotSettings()
    path = Path(env_file)
    if not path.is_file():
        raise FileNotFoundError(f"Config env file not found: {path}")
    safety = SafetyLimits(_env_file=path)
    strategy = StrategyConfig(_env_file=path)
    return BotSettings(_env_file=path, safety=safety, strategy=strategy)
