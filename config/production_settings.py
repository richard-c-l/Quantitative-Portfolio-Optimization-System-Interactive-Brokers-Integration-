"""
Production Settings — Phase 7 Safety & Resilience

Replaces legacy Settings class with Pydantic BaseSettings for:
  - Type validation
  - .env file support
  - Immutable configuration
  - Clear error messages on misconfiguration

Environment Variables (.env)
-----------------------------
IBKR_HOST=127.0.0.1
IBKR_PORT=7497
IBKR_CLIENT_ID=1
API_MAX_RETRIES=3
API_RETRY_BACKOFF_MS=1000
SAFETY_MAX_DRAWDOWN_PCT=20.0
SAFETY_MAX_CONNECTION_FAILURES=3

All other settings (tickers, sectors, weights) are hardcoded as class
attributes for version control and auditability.
"""

from typing import List, Dict, Optional
import logging

# Try to import pydantic, fall back to legacy Settings if not available
try:
    from pydantic import Field, field_validator
    from pydantic_settings import BaseSettings, SettingsConfigDict
    PYDANTIC_AVAILABLE = True
except ImportError:
    logging.warning(
        "pydantic-settings not installed. "
        "Install with: pip install pydantic-settings\n"
        "Falling back to legacy config.settings.Settings"
    )
    PYDANTIC_AVAILABLE = False
    BaseSettings = object  # Placeholder


if PYDANTIC_AVAILABLE:
    class ProductionSettings(BaseSettings):
        """
        Production-grade settings with Pydantic validation.

    Sensitive parameters (IBKR connection, API limits, safety thresholds)
    are loaded from environment variables or .env file.

    Static parameters (tickers, sector map) are class attributes.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ======================================================================
    # IBKR Connection (from .env)
    # ======================================================================

    ibkr_host: str = Field(
        default="127.0.0.1",
        description="Interactive Brokers TWS/Gateway host",
    )

    ibkr_port: int = Field(
        default=7497,
        ge=1024,
        le=65535,
        description="Interactive Brokers TWS/Gateway port (7497=paper, 7496=live)",
    )

    ibkr_client_id: int = Field(
        default=1,
        ge=0,
        description="IBKR API client ID",
    )

    # ======================================================================
    # API Resilience (from .env)
    # ======================================================================

    api_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Max retries for IBKR API calls",
    )

    api_retry_backoff_ms: int = Field(
        default=1000,
        ge=100,
        le=10000,
        description="Base backoff delay in milliseconds for exponential retry",
    )

    api_retry_max_jitter_ms: int = Field(
        default=500,
        ge=0,
        le=5000,
        description="Max jitter to add to backoff delay (prevents thundering herd)",
    )

    api_timeout_seconds: float = Field(
        default=30.0,
        ge=5.0,
        le=120.0,
        description="Default timeout for IBKR API calls",
    )

    # ======================================================================
    # Safety Thresholds (from .env)
    # ======================================================================

    safety_max_drawdown_pct: float = Field(
        default=20.0,
        ge=5.0,
        le=50.0,
        description="Max portfolio drawdown before emergency liquidation (percent)",
    )

    safety_max_connection_failures: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Max consecutive IBKR connection failures before halt",
    )

    safety_emergency_liquidate: bool = Field(
        default=False,
        description="If True, trigger emergency liquidation on safety breach",
    )

    # ======================================================================
    # CVXPY Optimizer Scaling (from .env or defaults)
    # ======================================================================

    optimizer_use_sparse: bool = Field(
        default=True,
        description="Use sparse matrix representation for 500+ tickers",
    )

    optimizer_warm_start: bool = Field(
        default=True,
        description="Enable warm starting from previous solution",
    )

    optimizer_solver: str = Field(
        default="SCS",
        description="CVXPY solver (SCS, ECOS, OSQP)",
    )

    optimizer_max_iters: int = Field(
        default=10000,
        ge=1000,
        le=100000,
        description="Max solver iterations for convergence",
    )

    optimizer_eps_abs: float = Field(
        default=1e-6,
        ge=1e-10,
        le=1e-3,
        description="Absolute tolerance for solver convergence",
    )

    optimizer_eps_rel: float = Field(
        default=1e-6,
        ge=1e-10,
        le=1e-3,
        description="Relative tolerance for solver convergence",
    )

    # ======================================================================
    # Static Configuration (hardcoded for version control)
    # ======================================================================

    # Portfolio
    initial_cash: float = 25000.0
    max_weight: float = 0.25
    rebalance_days: List[str] = ["Monday"]

    # Data paths
    data_dir: str = "data/historical"
    log_dir: str = "data/logs"
    cache_ttl_days: int = 7

    # Regime
    market_proxy: str = "SPY"
    gold_ticker: str = "GLD"

    # News sentiment
    show_news_context: bool = False

    # Alpha
    alpha_ema_span: int = 5

    # Universe (68 stocks across 16 sectors)
    tickers: List[str] = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "BRK.B",
        "V", "JNJ", "WMT", "JPM", "MA", "PG", "XOM", "UNH", "HD", "CVX",
        "LLY", "ABBV", "MRK", "KO", "AVGO", "PEP", "COST", "TMO", "CSCO",
        "ACN", "MCD", "ABT", "DHR", "ADBE", "NKE", "CRM", "TXN", "PM",
        "NEE", "BMY", "LIN", "HON", "ORCL", "QCOM", "UNP", "RTX", "LOW",
        "AMGN", "UPS", "BA", "CAT", "IBM", "GE", "AMD", "INTC", "SBUX",
        "DE", "AMAT", "GILD", "ELV", "MDT", "MMM", "PLD", "SPGI", "ADP",
        "BLK", "NOW", "CI", "TJX", "ISRG",
    ]

    sector_map: Dict[str, str] = {
        "AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Technology",
        "AMZN": "Consumer Cyclical", "NVDA": "Technology", "TSLA": "Consumer Cyclical",
        "META": "Technology", "BRK.B": "Financial", "V": "Financial",
        "JNJ": "Healthcare", "WMT": "Consumer Defensive", "JPM": "Financial",
        "MA": "Financial", "PG": "Consumer Defensive", "XOM": "Energy",
        "UNH": "Healthcare", "HD": "Consumer Cyclical", "CVX": "Energy",
        "LLY": "Healthcare", "ABBV": "Healthcare", "MRK": "Healthcare",
        "KO": "Consumer Defensive", "AVGO": "Technology", "PEP": "Consumer Defensive",
        "COST": "Consumer Defensive", "TMO": "Healthcare", "CSCO": "Technology",
        "ACN": "Technology", "MCD": "Consumer Cyclical", "ABT": "Healthcare",
        "DHR": "Healthcare", "ADBE": "Technology", "NKE": "Consumer Cyclical",
        "CRM": "Technology", "TXN": "Technology", "PM": "Consumer Defensive",
        "NEE": "Utilities", "BMY": "Healthcare", "LIN": "Basic Materials",
        "HON": "Industrials", "ORCL": "Technology", "QCOM": "Technology",
        "UNP": "Industrials", "RTX": "Industrials", "LOW": "Consumer Cyclical",
        "AMGN": "Healthcare", "UPS": "Industrials", "BA": "Industrials",
        "CAT": "Industrials", "IBM": "Technology", "GE": "Industrials",
        "AMD": "Technology", "INTC": "Technology", "SBUX": "Consumer Cyclical",
        "DE": "Industrials", "AMAT": "Technology", "GILD": "Healthcare",
        "ELV": "Healthcare", "MDT": "Healthcare", "MMM": "Industrials",
        "PLD": "Real Estate", "SPGI": "Financial", "ADP": "Technology",
        "BLK": "Financial", "NOW": "Technology", "CI": "Healthcare",
        "TJX": "Consumer Cyclical", "ISRG": "Healthcare",
    }

    @field_validator("ibkr_port")
    @classmethod
    def validate_ibkr_port(cls, v: int) -> int:
        """Warn if using live port 7496."""
        if v == 7496:
            import logging
            logging.warning(
                "IBKR_PORT=7496 detected (LIVE TRADING). "
                "Ensure this is intentional!"
            )
        return v

    @field_validator("optimizer_solver")
    @classmethod
    def validate_solver(cls, v: str) -> str:
        """Ensure solver is supported."""
        allowed = {"SCS", "ECOS", "OSQP", "CLARABEL"}
        if v.upper() not in allowed:
            raise ValueError(
                f"optimizer_solver must be one of {allowed}, got {v}"
            )
        return v.upper()

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, v: List[str]) -> List[str]:
        """Ensure tickers list is non-empty and unique."""
        if not v:
            raise ValueError("tickers list cannot be empty")
        if len(v) != len(set(v)):
            raise ValueError("tickers list contains duplicates")
        return v

    @field_validator("sector_map")
    @classmethod
    def validate_sector_map(cls, v: Dict[str, str]) -> Dict[str, str]:
        """Ensure sector map has entries for all tickers."""
        # Note: tickers field is not yet available during validation
        # This is just a placeholder for future cross-field validation
        return v

    def model_post_init(self, __context) -> None:
        """Post-initialization validation."""
        # Check that all tickers have sector assignments
        missing_sectors = set(self.tickers) - set(self.sector_map.keys())
        if missing_sectors:
            raise ValueError(
                f"Tickers missing sector assignments: {missing_sectors}"
            )


    # ==================================================================
    # Global Singleton Instance
    # ==================================================================

    # Load settings once at import time
    _settings_instance: Optional[ProductionSettings] = None

    def get_settings() -> ProductionSettings:
        """
        Get the global ProductionSettings singleton.

        Loads from .env file on first call, then caches the instance.
        """
        global _settings_instance
        if _settings_instance is None:
            _settings_instance = ProductionSettings()
        return _settings_instance

    # Backward compatibility: expose as Settings
    Settings = get_settings()

else:
    # Pydantic not available - fall back to legacy Settings class
    from config.settings import Settings as LegacySettings
    ProductionSettings = LegacySettings  # Type alias for compatibility
    Settings = LegacySettings

    def get_settings():
        """Return legacy Settings for backward compatibility."""
        return LegacySettings
