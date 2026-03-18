"""
StrategyOrchestrator — Phase 6 Pipeline Integration.

Replaces the procedural main.py pipeline with a structured orchestrator
that wires Phase 3-5 modules (AdvancedReturnsModel, StableRiskEngine,
RegimeAwareOptimizer, AuditEngine, DecisionEngine) into the live pipeline.

Produces a ModelManifest per rebalance for audit trail.
"""

import json
import os
import logging
from dataclasses import dataclass, asdict
from datetime import datetime

import numpy as np
import pandas as pd

from config.settings import Settings
from modules.utils.data_fetch import IBDataFetcher
from modules.utils.exceptions import DataUnavailableError, LogicError, DataIntegrityError
from modules.utils.performance_monitor import monitor
from modules.alpha.alpha_engine import AlphaEngine
from modules.alpha.alpha_memory import AlphaMemory
from modules.alpha.returns_model import AdvancedReturnsModel
from modules.alpha.factor_blender import FactorBlender
from modules.alpha.signal_orthogonalizer import SignalOrthogonalizer
from modules.regime.regime_engine import RegimeEngine
from modules.risk.risk_engine import RiskEngine
from modules.risk.factor_risk import StableRiskEngine, StructuralRiskModel
from modules.risk.optimizer import RegimeAwareOptimizer
from modules.risk.drawdown import drawdown_scale
from modules.macro.macro_overlay import MacroOverlay
from modules.audit.audit_engine import AuditEngine
from modules.decision.decision_engine import DecisionEngine, SignalState
from modules.execution.trade_manager import TradeManager
from modules.sentiment.sentiment_analyzer import get_news_sentiment
from modules.safety.global_safety_switch import GlobalSafetySwitch

logger = logging.getLogger(__name__)


# ======================================================================
# ModelManifest — Phase 9 Enhanced with Component Versioning
# ======================================================================

@dataclass
class ModelManifest:
    """
    Per-rebalance audit record with component versioning and diagnostics.

    Phase 9: Tracks model versions, solve times, memory usage, and optimizer diagnostics.
    """

    # Metadata
    timestamp: str = ""
    strategy_version: str = "3.0.0"  # Phase 9

    # Component Versions (Semantic Versioning: MAJOR.MINOR.PATCH)
    returns_model: str = ""
    returns_model_version: str = "2.5.0"  # AdvancedReturnsModel with EIV cap
    risk_model: str = ""
    risk_model_version: str = "1.3.0"  # StableRiskEngine with Ridge orthogonalization
    optimizer: str = ""
    optimizer_version: str = "1.4.0"  # ProductionOptimizer with quadratic TC
    alpha_engine: str = "FactorBlender"
    alpha_engine_version: str = "2.0.0"  # IC-weighted dynamic blending
    signal_orthogonalizer_version: str = "2.0.0"  # Ridge regression with basis freeze
    safety_switch_version: str = "2.0.0"  # Volatility-adjusted drawdown

    # Audit & Regime
    audit_status: str = "NOT_RUN"
    regime_scale: float = 1.0
    drawdown_scale: float = 1.0

    # Portfolio Stats
    n_assets: int = 0
    n_buys: int = 0
    n_sells: int = 0
    n_holds: int = 0

    # Performance Diagnostics (Phase 9)
    solve_time_ms: float = 0.0  # Optimizer solve time in milliseconds
    memory_mb: float = 0.0  # Peak memory usage in MB
    optimizer_status: str = ""  # optimal, optimal_inaccurate, infeasible, etc.
    optimizer_objective: float = 0.0  # Final objective value
    optimizer_iterations: int = 0  # Number of iterations
    n_factors: int = 0  # Number of risk factors used
    ic_forecast: float = 0.0  # AR(1) IC forecast value
    eiv_amplification: float = 1.0  # EIV correction amplification factor (capped at 2.0)

    # Risk Metrics
    portfolio_volatility: float = 0.0  # Annualized portfolio volatility
    portfolio_beta: float = 0.0  # Market beta
    portfolio_turnover: float = 0.0  # One-way turnover
    expected_return: float = 0.0  # Annualized expected return

    # Safety Metrics
    current_drawdown: float = 0.0  # Current drawdown %
    volatility_adjusted_dd_threshold: float = 20.0  # V-AD threshold
    circuit_breaker_state: str = "OPERATIONAL"  # OPERATIONAL, DEGRADED, CRITICAL, HALTED

    def to_json_line(self) -> str:
        """Serialize to a single JSON line."""
        return json.dumps(asdict(self))

    def log_to_file(self, path: str) -> None:
        """Append one JSON line to the manifest log file."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a") as f:
            f.write(self.to_json_line() + "\n")


# ======================================================================
# StrategyOrchestrator
# ======================================================================

import asyncio
import traceback
from modules.utils.debug_trace import debug_trace

class StrategyOrchestrator:
    """
    Phase 9 Production-Ready Execution Engine with Debug Tracing.

    The "Only Path" Rule: All logic flows through StrategyOrchestrator.
    main.py is reduced to a 5-line entry point that calls launch().

    Architecture:
        data -> run_rebalance() -> [Audit -> Signal -> Risk -> Optimize -> Trade]

    Every rebalance emits a ModelManifest (JSON) with pinned component versions.
    """

    STRATEGY_VERSION = "3.0.0"  # Phase 9

    def __init__(self, ib):
        self.ib = ib
        self.fetcher = IBDataFetcher(ib)
        self._manifest = ModelManifest()
        self._prev_weights = None  # Store weights for turnover computation

        # Initialize safety switch with production settings
        from config.settings import settings
        self.safety_switch = GlobalSafetySwitch(ib, settings)

        # Clear performance metrics at start
        monitor.clear_metrics()

    @classmethod
    @debug_trace
    async def launch(cls):
        """
        Phase 9 launch method — replaces all main.py logic.

        Handles:
            - Data schema repair (OHLCV check)
            - Logging setup
            - IBKR connection
            - Orchestrator initialization
            - Rebalance execution
            - Error handling
            - Cleanup
        """
        import warnings
        import nest_asyncio
        from ib_insync import IB
        from modules.utils.exceptions import APIError, DataUnavailableError, LogicError

        # Enable nested event loops (required for ib_insync within asyncio.run())
        nest_asyncio.apply()

        # Suppress warnings
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", message="urllib3")

        # Setup logging
        os.makedirs(Settings.LOG_DIR, exist_ok=True)
        logging.basicConfig(
            filename=os.path.join(Settings.LOG_DIR, 'optim.log'),
            level=logging.DEBUG,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

        print(f"\n{'='*70}")
        print(f"  Quantitative Portfolio Optimizer v{cls.STRATEGY_VERSION}")
        print(f"  Phase 9: Institutional Integration & Mathematical Hardening")
        print(f"{'='*70}")
        print(f"  Data Fetcher: IBDataFetcher with Self-Healing OHLCV Schema")
        print(f"{'='*70}\n")

        # ======================================================================
        # Connect to IBKR and Run Strategy
        # ======================================================================
        # Note: OHLCV schema repair now handled automatically by IBDataFetcher.get_daily_data()
        ib = IB()
        try:
            # Connect to IBKR
            print(f"Attempting to connect to IBKR ({Settings.IB_HOST}:{Settings.IB_PORT})...")
            await asyncio.wait_for(
                ib.connectAsync(Settings.IB_HOST, Settings.IB_PORT, clientId=Settings.IB_CLIENT_ID),
                timeout=Settings.IB_CONNECTION_TIMEOUT
            )
            print(f"✓ Connected to IBKR ({Settings.IB_HOST}:{Settings.IB_PORT})")
            logging.info(f"IBKR connection established: {Settings.IB_HOST}:{Settings.IB_PORT}")

            # Initialize orchestrator
            orchestrator = cls(ib)

            # Run rebalance
            print("\nInitiating rebalance cycle...\n")
            manifest = await orchestrator.run_rebalance()
        except asyncio.TimeoutError:
            print(f"✗ Connection to IBKR timed out after {Settings.IB_CONNECTION_TIMEOUT} seconds")
            logging.error(f"IBKR connection timed out: {Settings.IB_HOST}:{Settings.IB_PORT}")
            print("\nPlease check the following:")
            print("1. Ensure TWS or IB Gateway is running")
            print("2. Verify that API connections are enabled in TWS/Gateway settings")
            print("3. Check that the port number is correct (7496 for TWS, 7497 for Gateway)")
            print("4. Confirm that your firewall is not blocking the connection")
            return
        except ConnectionRefusedError:
            print(f"✗ Connection to IBKR refused: {Settings.IB_HOST}:{Settings.IB_PORT}")
            logging.error(f"IBKR connection refused: {Settings.IB_HOST}:{Settings.IB_PORT}")
            print("\nPlease check the following:")
            print("1. Ensure TWS or IB Gateway is running")
            print("2. Verify that API connections are enabled in TWS/Gateway settings")
            print("3. Check that the port number is correct (7496 for TWS, 7497 for Gateway)")
            print("4. Confirm that your firewall is not blocking the connection")
            return

            # Display results
            print(f"\n{'='*70}")
            print("  REBALANCE COMPLETE")
            print(f"{'='*70}")
            print(f"Strategy Version:     {manifest.strategy_version}")
            print(f"Returns Model:        {manifest.returns_model} (v{manifest.returns_model_version})")
            print(f"Risk Model:           {manifest.risk_model} (v{manifest.risk_model_version})")
            print(f"Optimizer:            {manifest.optimizer} (v{manifest.optimizer_version})")
            print(f"Alpha Engine:         {manifest.alpha_engine} (v{manifest.alpha_engine_version})")
            print(f"\nAudit Status:         {manifest.audit_status}")
            print(f"Regime Scale:         {manifest.regime_scale:.3f}")
            print(f"Drawdown Scale:       {manifest.drawdown_scale:.3f}")
            print(f"\nAssets:               {manifest.n_assets}")
            print(f"Decisions:            {manifest.n_buys} BUY | {manifest.n_sells} SELL | {manifest.n_holds} HOLD")
            print(f"\nPerformance:")
            print(f"  Solve Time:         {manifest.solve_time_ms:.1f} ms")
            print(f"  Memory Usage:       {manifest.memory_mb:.1f} MB")
            print(f"  Optimizer Status:   {manifest.optimizer_status}")
            print(f"  Iterations:         {manifest.optimizer_iterations}")
            print(f"\nRisk Metrics:")
            print(f"  Portfolio Vol:      {manifest.portfolio_volatility:.2%}")
            print(f"  Portfolio Beta:     {manifest.portfolio_beta:.3f}")
            print(f"  Turnover:           {manifest.portfolio_turnover:.2%}")
            print(f"  Expected Return:    {manifest.expected_return:.2%}")
            print(f"\nSafety:")
            print(f"  Current Drawdown:   {manifest.current_drawdown:.2%}")
            print(f"  V-AD Threshold:     {manifest.volatility_adjusted_dd_threshold:.2%}")
            print(f"  Circuit Breaker:    {manifest.circuit_breaker_state}")
            print(f"{'='*70}\n")

            # Log manifest
            manifest.log_to_file(os.path.join(Settings.LOG_DIR, 'manifest.jsonl'))
            logging.info(f"Rebalance completed: {manifest.to_json_line()}")

        except APIError as e:
            logging.critical(f"API error during execution: {e}")
            print(f"\n✗ API Error: {e}")
            logging.error(traceback.format_exc())
        except DataUnavailableError as e:
            logging.warning(f"Data unavailable: {e}")
            print(f"\n✗ Data Unavailable: {e}")
            logging.error(traceback.format_exc())
        except LogicError as e:
            logging.critical(f"Logic error: {e}")
            print(f"\n✗ Logic Error: {e}")
            logging.error(traceback.format_exc())
        except KeyboardInterrupt:
            print("\n\n✗ Interrupted by user.")
            logging.info("Execution interrupted by user")
        except Exception as e:
            logging.error(f"Unexpected error: {e}", exc_info=True)
            print(f"\n✗ Unexpected Error: {e}")
            logging.error(traceback.format_exc())
        finally:
            ib.disconnect()
            print("✓ Disconnected from IBKR.\n")
            logging.info("IBKR connection closed")

    # ==================================================================
    # Step 1: Fetch portfolio state
    # ==================================================================

    @debug_trace
    def _fetch_portfolio_state(self) -> dict:
        """Fetch current positions and account summary from IBKR."""
        try:
            positions = self.ib.positions()
            account_summary = self.ib.accountSummary()

            # Reset connection failure counter on success
            self.safety_switch.reset_connection_failures()

            current_cash = float(next(
                (s.value for s in account_summary if s.tag == 'AvailableFunds'),
                Settings.INITIAL_CASH,
            ))
            portfolio_value = float(next(
                (s.value for s in account_summary if s.tag == 'NetLiquidation'),
                Settings.INITIAL_CASH,
            ))
            current_positions = {p.contract.symbol: p.position for p in positions}
            average_cost = {
                p.contract.symbol: p.avgCost
                for p in positions if p.position != 0
            }
            unrealized_pnl = {
                p.contract.symbol: p.unrealizedPNL for p in positions
            }

            # Update drawdown tracking
            self.safety_switch.update_drawdown(portfolio_value)

        except Exception as e:
            # Record connection failure and potentially trigger circuit breaker
            self.safety_switch.record_connection_failure()
            raise APIError(f"Failed to fetch portfolio state: {e}") from e

        print(f"Portfolio value: ${portfolio_value:.2f}")
        print(f"Cash: ${current_cash:.2f}")

        return {
            "current_cash": current_cash,
            "portfolio_value": portfolio_value,
            "current_positions": current_positions,
            "average_cost": average_cost,
            "unrealized_pnl": unrealized_pnl,
        }

    # ==================================================================
    # Step 2: Fetch regime data (SPY, Gold)
    # ==================================================================

    @debug_trace
    async def _fetch_regime_data(self) -> dict:
        """Fetch SPY and Gold price series for regime detection."""
        spy_df = await self.fetcher.get_daily_data(Settings.MARKET_PROXY)
        spy_prices = spy_df['close']

        gold_prices = None
        try:
            gold_df = await self.fetcher.get_daily_data(Settings.GOLD_TICKER)
            if not gold_df.empty and 'close' in gold_df.columns:
                gold_prices = gold_df['close']
        except DataUnavailableError as e:
            logging.warning(f"Gold data unavailable: {e}")
        except Exception as e:
            logging.error(f"Unexpected error fetching gold: {e}")

        return {"spy_prices": spy_prices, "gold_prices": gold_prices}

    # ==================================================================
    # Step 3: Compute regime scale (pure)
    # ==================================================================

    @staticmethod
    @debug_trace
    @monitor.track("compute_regime_scale")
    def _compute_regime_scale(
        spy_prices: pd.Series,
        gold_prices: pd.Series = None,
    ) -> tuple:
        """
        Compute regime exposure and macro multiplier.

        Returns (regime_scale, macro_multiplier).
        """
        regime_engine = RegimeEngine()
        regime_scale = regime_engine.exposure(spy_prices, gold_prices)
        macro_mult = MacroOverlay.get_exposure_multiplier(
            regime_scale, spy_prices, gold_prices,
        )
        return regime_scale, macro_mult

    # ==================================================================
    # Step 4: Fetch sentiment (contextual only)
    # ==================================================================

    @staticmethod
    @debug_trace
    def _fetch_sentiment(ib) -> None:
        """Fetch and display news sentiment (contextual, not used in optimization)."""
        if Settings.SHOW_NEWS_CONTEXT:
            sentiment = get_news_sentiment(ib)
            if sentiment is None:
                print("News sentiment: UNAVAILABLE (data fetch error)")
            else:
                print(f"Recent US tariffs/politics news sentiment (context only): {sentiment:.2f}")

    # ==================================================================
    # Step 5: Fetch stock data
    # ==================================================================

    @debug_trace
    async def _fetch_stock_data(self) -> pd.DataFrame:
        """Fetch and clean bulk stock price data."""
        price_dict = await self.fetcher.get_daily_data_bulk(Settings.TICKERS)
        prices = pd.DataFrame(price_dict)

        # Per-column deduplication
        for col in list(prices.columns):
            series = prices[col].dropna()
            if not series.empty:
                series = series[~series.index.duplicated(keep='last')].sort_index()
            prices[col] = series.reindex(prices.index)

        # DataFrame-level deduplication
        prices = prices.loc[~prices.index.duplicated(keep='last')].sort_index()
        prices = prices.dropna(how="any")

        if prices.empty:
            raise DataUnavailableError("No stock data after cleaning")

        return prices

    # ==================================================================
    # Step 6: Compute returns (pure)
    # ==================================================================

    @staticmethod
    @debug_trace
    def _compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
        """Compute daily returns from prices."""
        return prices.pct_change(fill_method=None).dropna()

    # ==================================================================
    # Step 7: Fetch fundamentals
    # ==================================================================

    @debug_trace
    async def _fetch_fundamentals(self, tickers) -> tuple:
        """
        Fetch PE ratios and derive value signal.

        Returns (value_signal, pe_series) — PE series is stored
        for reuse in StableRiskEngine.
        """
        pes = await self.fetcher.get_fundamentals_bulk(tickers, self.ib)
        pe_series = pd.Series(pes)
        value_signal = 1 - pe_series.rank(pct=True, na_option='bottom')
        return value_signal, pe_series

    # ==================================================================
    # Step 8: Compute drawdown scale (pure)
    # ==================================================================

    @staticmethod
    @debug_trace
    def _compute_drawdown_scale(
        prices: pd.DataFrame,
        macro_mult: float,
    ) -> tuple:
        """
        Compute drawdown-adjusted exposure scale.

        Returns (dd_scale, final_scale).
        """
        portfolio_proxy = prices.mean(axis=1)
        dd_scale = drawdown_scale(portfolio_proxy)
        final_scale = macro_mult * dd_scale
        return dd_scale, final_scale

    # ==================================================================
    # Step 9: Generate alpha (pure) — Phase 6 Multi-Factor
    # ==================================================================

    @staticmethod
    @debug_trace
    def _generate_alpha(
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        value_signal: pd.Series,
        pe_ratios: pd.Series = None,
    ) -> pd.Series:
        """
        Generate blended multi-factor alpha with EMA smoothing.

        Phase 6: Uses FactorBlender (Momentum + Value + Quality + Low Vol)
        instead of legacy AlphaEngine (Momentum + Value only).
        """
        alpha_raw = FactorBlender.blended_alpha(
            prices, returns, value_signal, pe_ratios,
        )
        alpha_raw.index = alpha_raw.index.astype(str)

        alpha_hist = AlphaMemory.load()
        alpha_hist.index = alpha_hist.index.astype(str)

        alpha_smooth = AlphaEngine.smooth_alpha(alpha_raw, alpha_hist)
        AlphaMemory.save(alpha_raw)

        return alpha_smooth

    # ==================================================================
    # Step 9b: Orthogonalize alpha (pure) — Phase 6 Factor Defense
    # ==================================================================

    @staticmethod
    @debug_trace
    def _orthogonalize_alpha(
        alpha: pd.Series,
        returns: pd.DataFrame,
        market_returns: pd.Series,
        prices: pd.DataFrame = None,
    ) -> tuple:
        """
        Orthogonalize alpha against risk factor space.

        Projects alpha onto [Market Beta, Size, Long-term Momentum, Vol]
        and extracts residual to remove systematic risk premia.

        Returns (orthogonal_alpha, diagnostics).
        """
        return SignalOrthogonalizer.orthogonalize_pipeline(
            alpha, returns, market_returns, prices,
        )

    # ==================================================================
    # Step 10: Compute expected returns (pure)
    # ==================================================================

    @staticmethod
    def _compute_expected_returns(
        alpha: pd.Series,
        alpha_history: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> pd.Series:
        """Compute expected returns via AdvancedReturnsModel."""
        try:
            mu = AdvancedReturnsModel.expected_returns(
                alpha, alpha_history, returns,
            )

            # Data integrity check for expected returns
            if np.allclose(mu, 0):
                raise DataIntegrityError("Expected returns collapsed to zero")

            if np.any(np.isnan(mu)):
                raise DataIntegrityError("NaN values in expected returns")

            if mu.std() < 1e-6:
                raise DataIntegrityError(f"Near-zero dispersion in expected returns: {mu.std():.2e}")

            return mu

        except Exception as e:
            # Record data integrity failure and potentially trigger circuit breaker
            if isinstance(e, DataIntegrityError):
                self.safety_switch.record_data_integrity_failure(str(e))
            raise

    # ==================================================================
    # Step 11: Estimate risk model (pure) — Phase 6 Orthogonal
    # ==================================================================

    @staticmethod
    @monitor.track("estimate_risk_model")
    def _estimate_risk_model(
        returns: pd.DataFrame,
        spy_returns: pd.Series,
        prices: pd.DataFrame = None,
        pe_ratios: pd.Series = None,
    ) -> dict:
        """
        Estimate orthogonal risk model via StableRiskEngine.

        Phase 6: Uses estimate_orthogonal which ONLY includes:
          - Market Beta
          - Sector Dummies

        Excludes Momentum and Value to prevent circularity with alpha.
        """
        return StableRiskEngine.estimate_orthogonal(
            returns=returns,
            market_returns=spy_returns,
        )

    # ==================================================================
    # Step 12: Audit gate (pure)
    # ==================================================================

    @staticmethod
    def _audit_gate(
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        value_signal: pd.Series,
        pe_ratios: pd.Series = None,
    ) -> bool:
        """
        Run leakage assertion on the alpha function.

        Phase 6: Tests FactorBlender (multi-factor alpha) for lookahead.

        Returns True if alpha passes the no-lookahead check.
        """
        def alpha_fn(p):
            # Recompute returns from prices slice
            r = p.pct_change(fill_method=None).dropna()
            # Recompute value signal from PE ratios (constant)
            return FactorBlender.blended_alpha(p, r, value_signal, pe_ratios)

        try:
            AuditEngine.assert_alpha_no_lookahead(
                prices, alpha_fn, n_checks=3,
            )
            return True
        except (AssertionError, Exception):
            return False

    # ==================================================================
    # Step 13a: Phase 3 optimizer (pure)
    # ==================================================================

    @monitor.track("optimize_phase3")
    def _optimize_phase3(
        self,
        mu: pd.Series,
        returns: pd.DataFrame,
        market_returns: pd.Series,
        regime_scale: float,
        Sigma: np.ndarray = None,
    ) -> pd.Series:
        """Optimize via RegimeAwareOptimizer with turnover tracking."""
        # Get previous weights for turnover computation
        w_prev = self._prev_weights
        if w_prev is not None:
            # Align to current universe
            w_prev = w_prev.reindex(mu.index, fill_value=0.0)

        weights = RegimeAwareOptimizer.optimize(
            mu=mu,
            returns=returns,
            market_returns=market_returns,
            regime_scale=regime_scale,
            Sigma=Sigma,
            w_prev=w_prev,
        )

        # Compute and validate turnover
        if w_prev is not None:
            # Align weights to common index
            common_idx = weights.index.intersection(w_prev.index)
            turnover = float(np.abs(weights[common_idx] - w_prev[common_idx]).sum())

            # Log detailed turnover breakdown
            delta_w = weights[common_idx] - w_prev[common_idx]
            buy_turnover = float(delta_w[delta_w > 0].sum())
            sell_turnover = float(abs(delta_w[delta_w < 0].sum()))

            logger.info(
                f"Portfolio turnover: {turnover:.2%} "
                f"(buy: {buy_turnover:.2%}, sell: {sell_turnover:.2%})"
            )

            # Validate turnover reasonableness
            if turnover > 2.0:  # 200% turnover threshold
                logger.warning(
                    f"Excessive turnover detected: {turnover:.1%} "
                    "(complete portfolio flip)"
                )

            # Inconsistency check: if weights changed, turnover must be non-zero
            weights_changed = not np.allclose(weights[common_idx], w_prev[common_idx], atol=1e-6)
            if weights_changed and turnover < 1e-6:
                logger.error(
                    "Turnover inconsistency: weights changed but turnover near zero"
                )
                from modules.utils.exceptions import LogicError
                raise LogicError("Turnover computation produced invalid result")
        else:
            logger.info("First rebalance: no previous weights, turnover N/A")
            turnover = 0.0

        # Store turnover for manifest
        self._last_turnover = turnover

        # Store weights for next rebalance
        self._prev_weights = weights.copy()

        return weights

    # ==================================================================
    # Step 13b: Legacy fallback optimizer (pure)
    # ==================================================================

    @staticmethod
    def _optimize_legacy(
        alpha: pd.Series,
        returns: pd.DataFrame,
        scale: float,
        max_weight: float = None,
        portfolio_value: float = None,
        current_cash: float = None,
    ) -> pd.Series:
        """Fallback to legacy RiskEngine optimizer."""
        if max_weight is None:
            max_weight = Settings.MAX_WEIGHT
        return RiskEngine.optimize(
            alpha=alpha,
            returns=returns,
            scale=scale,
            max_weight=max_weight,
            prev_weights=None,
            portfolio_value=portfolio_value,
            current_cash=current_cash,
        )

    # ==================================================================
    # Step 14: Decision engine (pure)
    # ==================================================================

    @staticmethod
    def _run_decision_engine(
        prices: pd.DataFrame,
        alpha: pd.Series,
        weights: pd.Series,
        current_positions: dict,
        average_cost: dict,
        portfolio_value: float,
        regime_scale: float,
    ) -> list:
        """Run DecisionEngine to produce per-asset decisions."""
        return DecisionEngine.decide(
            prices=prices,
            alpha=alpha,
            target_weights=weights,
            current_positions=current_positions,
            avg_cost=average_cost,
            portfolio_value=portfolio_value,
            regime_scale=regime_scale,
        )

    # ==================================================================
    # Step 15: Output trade guidance
    # ==================================================================

    @staticmethod
    def _output_trade_guidance(
        weights: pd.Series,
        prices: pd.DataFrame,
        ib,
        portfolio_value: float,
        current_positions: dict,
        average_cost: dict,
        unrealized_pnl: dict,
        regime_scale: float,
    ) -> None:
        """Compute market states and print trade guidance."""
        assets_with_weights = weights.index.tolist()
        market_states = TradeManager.market_state_layer(
            prices, assets_with_weights,
        )

        print("\nTrade Guidance:")
        TradeManager.print_trade_map(
            target_weights=weights,
            tickers=assets_with_weights,
            ib=ib,
            portfolio_value=portfolio_value,
            current_positions=current_positions,
            average_cost=average_cost,
            unrealized_pnl=unrealized_pnl,
            market_states=market_states,
            regime_scale=regime_scale,
        )

    # ==================================================================
    # Main pipeline
    # ==================================================================

    async def run_rebalance(self) -> ModelManifest:
        """
        Execute the full rebalance pipeline.

        Returns a ModelManifest recording which models and paths were used.
        """
        manifest = self._manifest
        manifest.timestamp = datetime.now().isoformat()

        # --- Step 1: Portfolio state ---
        print("\nPulling current portfolio...")
        state = self._fetch_portfolio_state()

        # --- Step 2: Regime data ---
        print("\nAnalyzing market regime...")
        regime_data = await self._fetch_regime_data()
        spy_prices = regime_data["spy_prices"]
        gold_prices = regime_data["gold_prices"]

        # --- Step 3: Regime scale ---
        regime_scale, macro_mult = self._compute_regime_scale(
            spy_prices, gold_prices,
        )
        manifest.regime_scale = regime_scale

        print(f"Regime scale: {regime_scale:.2f}")
        print(f"Macro multiplier: {macro_mult:.2f}")

        # --- Step 4: Sentiment (contextual) ---
        self._fetch_sentiment(self.ib)

        # --- Step 5: Stock data ---
        print("\nFetching stock data...")
        prices = await self._fetch_stock_data()

        # --- Step 6: Returns ---
        returns = self._compute_returns(prices)

        # --- Step 7: Fundamentals ---
        print("\nFetching fundamentals...")
        value_signal, pe_series = await self._fetch_fundamentals(
            prices.columns,
        )

        # --- Step 8: Drawdown scale ---
        dd_scale, final_scale = self._compute_drawdown_scale(
            prices, macro_mult,
        )
        print(f"Drawdown scale: {dd_scale:.2f}")
        print(f"Final exposure scale: {final_scale:.2f}")

        # --- Step 9: Alpha (Phase 6 Multi-Factor) ---
        print("\nGenerating alpha signals (4-factor blend)...")
        alpha_smooth = self._generate_alpha(
            prices, returns, value_signal, pe_series,
        )

        # Alignment
        common_assets = alpha_smooth.index.intersection(returns.columns)
        alpha_smooth = alpha_smooth.loc[common_assets]
        returns_aligned = returns[common_assets]

        manifest.n_assets = len(common_assets)
        print(f"Aligned assets count: {len(common_assets)}")

        # --- Step 9b: Orthogonalize (Phase 6 Factor Defense) ---
        print("\nOrthogonalizing alpha against risk factors...")
        spy_returns = spy_prices.pct_change(fill_method=None).dropna()
        alpha_ortho, ortho_diag = self._orthogonalize_alpha(
            alpha_smooth, returns_aligned, spy_returns, prices,
        )
        print(f"Orthogonalization: R²={ortho_diag['r_squared']:.3f}  "
              f"residual_std={ortho_diag['residual_std']:.4f}")

        # Use orthogonalized alpha for downstream steps
        alpha_smooth = alpha_ortho

        # AUDIT GATE: Validate alpha signal integrity
        from modules.audit.audit_engine import AuditEngine
        try:
            # Test on current date only (lightweight check)
            AuditEngine.assert_alpha_no_lookahead(
                prices=prices,
                alpha_fn=lambda p: self._generate_alpha(p, returns, value_signal, pe_series),
                sample_dates=None,
                n_checks=1,
            )
            logger.info("✓ Audit gate passed: alpha signal has no lookahead")
        except AssertionError as e:
            logger.critical(f"✗ AUDIT GATE FAILURE: {e}")
            # HARD STOP: Do not proceed with optimization
            from modules.utils.exceptions import DataIntegrityError
            raise DataIntegrityError(f"Alpha signal failed audit: {e}") from e

        # --- Step 10: Expected returns ---
        print("\nComputing expected returns...")
        alpha_hist = AlphaMemory.load()
        alpha_hist.index = alpha_hist.index.astype(str)
        mu = self._compute_expected_returns(
            alpha_smooth, alpha_hist, returns_aligned,
        )
        manifest.returns_model = "AdvancedReturnsModel"

        # --- Step 11: Risk model ---
        print("\nEstimating risk model...")
        try:
            # Validate returns data integrity first
            StructuralRiskModel.validate_risk_pipeline(
                returns=returns_aligned,
                cov=None,  # Will be computed by risk model
                beta=None,  # Will be computed by risk model
                benchmark=spy_returns,
            )

            risk_result = self._estimate_risk_model(
                returns_aligned, spy_returns, prices, pe_series,
            )
            manifest.risk_model = "StableRiskEngine"

        except DataIntegrityError as e:
            # Record data integrity failure and potentially trigger circuit breaker
            self.safety_switch.record_data_integrity_failure(
                f"Risk model validation failed: {e}"
            )
            raise

        # Validate risk model output
        StructuralRiskModel.validate_risk_pipeline(
            returns=returns_aligned,
            cov=risk_result["covariance"],
            beta=pd.Series(risk_result["exposures"]["MktBeta"], index=risk_result["tickers"]),
            benchmark=spy_returns
        )

        # --- Step 12: Audit gate ---
        print("\nRunning audit gate...")
        audit_passed = self._audit_gate(
            prices, returns, value_signal, pe_series,
        )

        # --- Step 13: Optimize ---
        print("\nOptimizing portfolio...")
        if audit_passed:
            manifest.audit_status = "PASSED"
            manifest.optimizer = "RegimeAwareOptimizer"

            # Covariance alignment: intersect mu tickers with risk model tickers
            risk_tickers = risk_result["tickers"]
            opt_tickers = mu.index.intersection(
                pd.Index(risk_tickers),
            ).intersection(common_assets)

            mu_opt = mu.loc[opt_tickers]
            returns_opt = returns_aligned[opt_tickers]

            # Re-slice Sigma to match optimizer ticker order
            risk_idx = [risk_tickers.index(t) for t in opt_tickers]
            Sigma = risk_result["covariance"][np.ix_(risk_idx, risk_idx)]

            # Verify portfolio risk before optimization
            weights_prior = weights if hasattr(self, '_prev_weights') else pd.Series(0, index=mu_opt.index)
            StructuralRiskModel.verify_portfolio_risk(
                weights=weights_prior,
                cov=Sigma,
                beta=pd.Series(risk_result["exposures"]["MktBeta"], index=risk_result["tickers"]),
                epsilon=1e-6
            )

            weights = self._optimize_phase3(
                mu=mu_opt,
                returns=returns_opt,
                market_returns=spy_returns,
                regime_scale=regime_scale,
                Sigma=Sigma,
            )

            # Verify final weights produce valid portfolio risk
            StructuralRiskModel.verify_portfolio_risk(
                weights=weights,
                cov=Sigma,
                beta=pd.Series(risk_result["exposures"]["MktBeta"], index=risk_result["tickers"]),
                epsilon=1e-6
            )
        else:
            manifest.audit_status = "FAILED_LEAKAGE"
            manifest.optimizer = "RiskEngine"
            logger.warning(
                "Audit gate FAILED — falling back to legacy optimizer"
            )

            weights = self._optimize_legacy(
                alpha=alpha_smooth,
                returns=returns_aligned,
                scale=final_scale,
                portfolio_value=state["portfolio_value"],
                current_cash=state["current_cash"],
            )

        # Align and normalize weights
        weights = weights[weights.index.intersection(common_assets)]
        if weights.empty:
            raise LogicError("No valid weights after alignment")
        weights = weights / weights.sum()

        # --- Step 14: Decision engine ---
        decisions = self._run_decision_engine(
            prices=prices,
            alpha=alpha_smooth,
            weights=weights,
            current_positions=state["current_positions"],
            average_cost=state["average_cost"],
            portfolio_value=state["portfolio_value"],
            regime_scale=regime_scale,
        )
        manifest.n_buys = sum(
            1 for d in decisions if d.signal == SignalState.BUY
        )
        manifest.n_sells = sum(
            1 for d in decisions if d.signal == SignalState.SELL
        )
        manifest.n_holds = sum(
            1 for d in decisions if d.signal == SignalState.HOLD
        )

        # --- Step 15: Trade guidance ---
        self._output_trade_guidance(
            weights=weights,
            prices=prices,
            ib=self.ib,
            portfolio_value=state["portfolio_value"],
            current_positions=state["current_positions"],
            average_cost=state["average_cost"],
            unrealized_pnl=state["unrealized_pnl"],
            regime_scale=regime_scale,
        )

        # --- Update manifest with turnover ---
        if hasattr(self, '_last_turnover'):
            manifest.portfolio_turnover = self._last_turnover
        else:
            manifest.portfolio_turnover = 0.0

        # --- Update manifest with safety state and log ---
        # Update safety metrics in manifest
        manifest.current_drawdown = self.safety_switch.current_drawdown_pct
        manifest.volatility_adjusted_dd_threshold = self.safety_switch.compute_vad_threshold()
        manifest.circuit_breaker_state = self.safety_switch.state.value

        # Check if safety state allows trading
        if not self.safety_switch.is_operational():
            error_msg = f"Safety check failed: {self.safety_switch.state.value}"
            logger.critical(error_msg)
            self.safety_switch.trigger_emergency_halt(error_msg)

        # Update manifest with performance metrics
        perf_metrics = monitor.get_all_metrics()
        total_time_ms = sum(m['duration_ms'] for m in perf_metrics.values())
        peak_memory = max(m['peak_memory_mb'] for m in perf_metrics.values())

        manifest.solve_time_ms = perf_metrics.get('optimize_phase3', {}).get('duration_ms', 0)
        manifest.memory_mb = peak_memory
        manifest.optimizer_iterations = getattr(self, '_optimizer_iterations', 0)

        # Check performance thresholds
        if manifest.solve_time_ms > 5000:  # 5 seconds
            logger.warning(f"Slow optimization: {manifest.solve_time_ms:.1f}ms")

        if manifest.memory_mb > 1000:  # 1GB
            logger.warning(f"High memory usage: {manifest.memory_mb:.1f}MB")

        if manifest.optimizer_iterations > 1000:
            logger.warning(f"High iteration count: {manifest.optimizer_iterations}")

        # Log manifest
        manifest_path = os.path.join(Settings.LOG_DIR, "manifest.jsonl")
        manifest.log_to_file(manifest_path)

        logger.info(
            f"Rebalance performance metrics:\n"
            f"- Total time: {total_time_ms:.1f}ms\n"
            f"- Peak memory: {peak_memory:.1f}MB\n"
            f"- Component timings:\n" +
            "\n".join(
                f"  {op}: {metrics['duration_ms']:.1f}ms"
                for op, metrics in perf_metrics.items()
            )
        )

        logger.info("Manifest logged: %s", manifest.to_json_line())

        return manifest
