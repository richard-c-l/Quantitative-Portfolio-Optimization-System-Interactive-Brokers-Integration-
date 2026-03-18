"""
Global Safety Switch — Phase 7 Circuit Breaker

Monitors portfolio health and connection stability. Triggers emergency
liquidation and halts trading if safety thresholds are breached:

  1. Portfolio drawdown exceeds safety_max_drawdown_pct
  2. IBKR connection failures exceed safety_max_connection_failures
  3. Manual kill switch activation

Circuit Breaker States
-----------------------
OPERATIONAL   — Normal operation, all systems go
DEGRADED      — Approaching thresholds, issue warning
CRITICAL      — Threshold breached, trigger emergency protocol
HALTED        — Trading halted, positions liquidated (if configured)

Emergency Protocol
------------------
1. Log critical alert
2. Liquidate all positions (if safety_emergency_liquidate=True)
3. Disconnect from IBKR
4. Write emergency state to disk
5. Exit process with status code 2

Usage
-----
switch = GlobalSafetySwitch(ib, settings)

# Check before each rebalance
if not switch.is_operational():
    switch.trigger_emergency_halt("Safety check failed")

# Update drawdown after portfolio valuation
switch.update_drawdown(current_value, peak_value)

# Record connection failure
switch.record_connection_failure()

# Reset connection failure counter on success
switch.reset_connection_failures()
"""

import os
import json
import logging
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, asdict
from typing import Optional

from ib_insync import IB

logger = logging.getLogger(__name__)


# ======================================================================
# Safety States
# ======================================================================

class SafetyState(str, Enum):
    """Circuit breaker states."""
    OPERATIONAL = "OPERATIONAL"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"
    HALTED = "HALTED"


# ======================================================================
# Safety Event
# ======================================================================

@dataclass
class SafetyEvent:
    """Record of a safety threshold breach."""
    timestamp: str
    event_type: str  # "DRAWDOWN_BREACH", "CONNECTION_FAILURE", "MANUAL_HALT"
    state_before: str
    state_after: str
    drawdown_pct: Optional[float] = None
    connection_failures: Optional[int] = None
    message: str = ""

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(asdict(self))


# ======================================================================
# Global Safety Switch
# ======================================================================

class GlobalSafetySwitch:
    """
    Circuit breaker for portfolio safety and connection resilience.

    Monitors:
      - Portfolio drawdown (current vs peak equity)
      - IBKR connection failures (consecutive count)
      - Manual kill switch

    Triggers emergency halt if thresholds exceeded.
    """

    def __init__(self, ib: IB, settings):
        """
        Initialize safety switch.

        Parameters
        ----------
        ib : IB
            Interactive Brokers connection.
        settings : ProductionSettings
            Configuration with safety thresholds.
        """
        self.ib = ib
        self.settings = settings

        # State
        self.state = SafetyState.OPERATIONAL
        self.connection_failure_count = 0
        self.current_drawdown_pct = 0.0
        self.peak_portfolio_value = 0.0
        self.current_portfolio_value = 0.0

        # Phase 9: Volatility-Adjusted Drawdown tracking
        self.portfolio_returns_history = []  # For realized vol calculation
        self.target_volatility = 0.15  # 15% annualized (default)
        self.vol_scaling_factor = 0.5  # V-AD adjustment sensitivity

        # Event log
        self.events = []

        # Emergency state file
        self.emergency_state_path = os.path.join(
            settings.log_dir, "emergency_state.json"
        )

        logger.info("GlobalSafetySwitch initialized: state=%s", self.state)

    # ==================================================================
    # State Queries
    # ==================================================================

    def is_operational(self) -> bool:
        """Return True if system is in OPERATIONAL or DEGRADED state."""
        return self.state in (SafetyState.OPERATIONAL, SafetyState.DEGRADED)

    def is_critical(self) -> bool:
        """Return True if system is in CRITICAL state."""
        return self.state == SafetyState.CRITICAL

    def is_halted(self) -> bool:
        """Return True if system is HALTED."""
        return self.state == SafetyState.HALTED

    # ==================================================================
    # Phase 9: Volatility-Adjusted Drawdown (V-AD)
    # ==================================================================

    def record_portfolio_return(self, portfolio_return: float):
        """
        Record daily portfolio return for realized volatility calculation.

        Parameters
        ----------
        portfolio_return : float
            Daily portfolio return (as decimal, not %).
        """
        import numpy as np

        self.portfolio_returns_history.append(portfolio_return)

        # Keep only trailing 21 days (1 month)
        if len(self.portfolio_returns_history) > 21:
            self.portfolio_returns_history.pop(0)

        # Update target volatility (long-term average)
        if len(self.portfolio_returns_history) >= 10:
            all_returns = np.array(self.portfolio_returns_history)
            self.target_volatility = np.std(all_returns) * np.sqrt(252)

    def compute_vad_threshold(self) -> float:
        """
        Compute Volatility-Adjusted Drawdown threshold.

        Formula:
            V-AD = BaseDD * (1 + VolScaling * (σ_realized / σ_target - 1))

        Where:
            BaseDD = static drawdown threshold (e.g., 20%)
            σ_realized = trailing 21-day realized volatility (annualized)
            σ_target = long-term average volatility
            VolScaling = adjustment sensitivity (default 0.5)

        The threshold tightens in low-vol regimes (σ_realized < σ_target)
        and loosens in high-vol regimes (σ_realized > σ_target).

        Returns
        -------
        float
            V-AD threshold (%).
        """
        import numpy as np

        base_dd = self.settings.safety_max_drawdown_pct

        # Need at least 10 days of returns for realized vol
        if len(self.portfolio_returns_history) < 10:
            logger.debug("Insufficient return history for V-AD, using static threshold")
            return base_dd

        # Compute trailing 21-day realized volatility
        returns = np.array(self.portfolio_returns_history)
        sigma_realized = np.std(returns) * np.sqrt(252)  # Annualized

        # Volatility ratio
        vol_ratio = sigma_realized / max(self.target_volatility, 0.01)

        # V-AD adjustment
        vad_threshold = base_dd * (1 + self.vol_scaling_factor * (vol_ratio - 1.0))

        # Clamp to reasonable range [50% of base, 200% of base]
        vad_threshold = np.clip(vad_threshold, base_dd * 0.5, base_dd * 2.0)

        logger.debug(
            "V-AD: σ_realized=%.2f%%  σ_target=%.2f%%  ratio=%.2f  threshold=%.2f%%",
            sigma_realized * 100, self.target_volatility * 100, vol_ratio, vad_threshold,
        )

        return vad_threshold

    # ==================================================================
    # Drawdown Monitoring
    # ==================================================================

    def update_drawdown(
        self,
        current_value: float,
        peak_value: Optional[float] = None,
    ) -> None:
        """
        Update portfolio drawdown measurement.

        Parameters
        ----------
        current_value : float
            Current portfolio value.
        peak_value : float, optional
            Historical peak value. If None, uses stored peak.
        """
        self.current_portfolio_value = current_value

        if peak_value is not None:
            self.peak_portfolio_value = max(self.peak_portfolio_value, peak_value)
        else:
            self.peak_portfolio_value = max(
                self.peak_portfolio_value, current_value
            )

        if self.peak_portfolio_value > 0:
            self.current_drawdown_pct = (
                100.0 * (self.peak_portfolio_value - current_value) /
                self.peak_portfolio_value
            )
        else:
            self.current_drawdown_pct = 0.0

        logger.info(
            "Drawdown updated: %.2f%% (current=$%.2f, peak=$%.2f)",
            self.current_drawdown_pct, current_value, self.peak_portfolio_value,
        )

        # Phase 9: Use Volatility-Adjusted Drawdown threshold
        max_dd = self.compute_vad_threshold()

        logger.info(
            "V-AD threshold: %.2f%% (static base: %.2f%%)",
            max_dd, self.settings.safety_max_drawdown_pct,
        )

        if self.current_drawdown_pct >= max_dd:
            self._trigger_drawdown_breach()
        elif self.current_drawdown_pct >= 0.8 * max_dd:
            # DEGRADED state: approaching threshold
            if self.state == SafetyState.OPERATIONAL:
                self._transition_state(
                    SafetyState.DEGRADED,
                    f"Drawdown at {self.current_drawdown_pct:.1f}% "
                    f"(80% of V-AD threshold {max_dd:.1f}%)",
                )

    def _trigger_drawdown_breach(self) -> None:
        """Handle drawdown threshold breach."""
        event = SafetyEvent(
            timestamp=datetime.now().isoformat(),
            event_type="DRAWDOWN_BREACH",
            state_before=self.state.value,
            state_after=SafetyState.CRITICAL.value,
            drawdown_pct=self.current_drawdown_pct,
            message=f"Drawdown {self.current_drawdown_pct:.2f}% exceeded "
                    f"threshold {self.settings.safety_max_drawdown_pct}%",
        )
        self.events.append(event)
        logger.critical(event.message)

        self._transition_state(SafetyState.CRITICAL, event.message)

        # Trigger emergency halt
        self.trigger_emergency_halt(event.message)

    # ==================================================================
    # Connection Monitoring
    # ==================================================================

    def record_connection_failure(self) -> None:
        """Record a failed connection attempt to IBKR."""
        self.connection_failure_count += 1

        logger.warning(
            "IBKR connection failure recorded: count=%d/%d",
            self.connection_failure_count,
            self.settings.safety_max_connection_failures,
        )

        max_failures = self.settings.safety_max_connection_failures

        if self.connection_failure_count >= max_failures:
            self._trigger_connection_breach()
        elif self.connection_failure_count >= 0.8 * max_failures:
            # DEGRADED state
            if self.state == SafetyState.OPERATIONAL:
                self._transition_state(
                    SafetyState.DEGRADED,
                    f"Connection failures at {self.connection_failure_count} "
                    f"(approaching {max_failures} threshold)",
                )

    def reset_connection_failures(self) -> None:
        """Reset connection failure counter after successful connection."""
        if self.connection_failure_count > 0:
            logger.info(
                "Connection restored, resetting failure count from %d to 0",
                self.connection_failure_count,
            )
            self.connection_failure_count = 0

            # If we were in DEGRADED due to connection issues, return to OPERATIONAL
            if self.state == SafetyState.DEGRADED:
                self._transition_state(
                    SafetyState.OPERATIONAL,
                    "Connection restored, returning to operational state",
                )

    def _trigger_connection_breach(self) -> None:
        """Handle connection failure threshold breach."""
        event = SafetyEvent(
            timestamp=datetime.now().isoformat(),
            event_type="CONNECTION_FAILURE",
            state_before=self.state.value,
            state_after=SafetyState.CRITICAL.value,
            connection_failures=self.connection_failure_count,
            message=f"Connection failures ({self.connection_failure_count}) "
                    f"exceeded threshold ({self.settings.safety_max_connection_failures})",
        )
        self.events.append(event)
        logger.critical(event.message)

        self._transition_state(SafetyState.CRITICAL, event.message)

        # Trigger emergency halt
        self.trigger_emergency_halt(event.message)

    def record_data_integrity_failure(self, error_message: str) -> None:
        """
        Record data integrity failure (zero variance, μ collapse, etc.)

        Transitions to CRITICAL state and triggers emergency procedures.
        """
        event = SafetyEvent(
            timestamp=datetime.now().isoformat(),
            event_type="DATA_INTEGRITY_FAILURE",
            state_before=self.state.value,
            state_after=SafetyState.CRITICAL.value,
            message=error_message,
        )
        self.events.append(event)
        logger.critical(
            f"DATA INTEGRITY FAILURE: {error_message} | "
            f"Safety state: {SafetyState.CRITICAL.value}"
        )

        self._transition_state(SafetyState.CRITICAL, error_message)

        # Emergency halt
        if self.settings.safety_emergency_liquidate:
            logger.critical("Triggering emergency halt due to data integrity failure")
            self.trigger_emergency_halt(error_message)

    # ==================================================================
    # Emergency Halt
    # ==================================================================

    def trigger_emergency_halt(self, reason: str) -> None:
        """
        Trigger emergency liquidation and halt trading.

        1. Log critical alert
        2. Liquidate positions (if configured)
        3. Disconnect from IBKR
        4. Write emergency state to disk
        5. Exit process

        Parameters
        ----------
        reason : str
            Human-readable reason for halt.
        """
        event = SafetyEvent(
            timestamp=datetime.now().isoformat(),
            event_type="MANUAL_HALT",
            state_before=self.state.value,
            state_after=SafetyState.HALTED.value,
            drawdown_pct=self.current_drawdown_pct,
            connection_failures=self.connection_failure_count,
            message=f"EMERGENCY HALT: {reason}",
        )
        self.events.append(event)

        logger.critical("=" * 70)
        logger.critical("EMERGENCY HALT TRIGGERED")
        logger.critical("Reason: %s", reason)
        logger.critical("=" * 70)

        self._transition_state(SafetyState.HALTED, event.message)

        # Write emergency state to disk
        self._write_emergency_state(reason)

        # Liquidate positions if configured
        if self.settings.safety_emergency_liquidate:
            self._emergency_liquidate()
        else:
            logger.warning("Emergency liquidation DISABLED in config — positions NOT closed")

        # Disconnect
        if self.ib.isConnected():
            logger.info("Disconnecting from IBKR...")
            self.ib.disconnect()

        # Exit
        logger.critical("Exiting process with status code 2 (emergency halt)")
        import sys
        sys.exit(2)

    def _emergency_liquidate(self) -> None:
        """Liquidate all positions immediately."""
        logger.critical("LIQUIDATING ALL POSITIONS")

        try:
            positions = self.ib.positions()

            if not positions:
                logger.info("No positions to liquidate")
                return

            logger.info("Found %d positions to liquidate", len(positions))

            for pos in positions:
                ticker = pos.contract.symbol
                qty = pos.position

                if qty == 0:
                    continue

                logger.critical(
                    "Liquidating %s: %d shares @ market",
                    ticker, abs(qty)
                )

                # Market order to close
                from ib_insync import MarketOrder, Stock

                contract = Stock(ticker, "SMART", "USD")
                order = MarketOrder(
                    "SELL" if qty > 0 else "BUY",
                    abs(qty)
                )

                trade = self.ib.placeOrder(contract, order)
                logger.info("Liquidation order placed: %s", trade)

            logger.critical("All liquidation orders submitted")

        except Exception as e:
            logger.critical("LIQUIDATION FAILED: %s", e, exc_info=True)

    def _write_emergency_state(self, reason: str) -> None:
        """Write emergency state to disk for post-mortem analysis."""
        state = {
            "timestamp": datetime.now().isoformat(),
            "reason": reason,
            "state": self.state.value,
            "drawdown_pct": self.current_drawdown_pct,
            "peak_portfolio_value": self.peak_portfolio_value,
            "current_portfolio_value": self.current_portfolio_value,
            "connection_failure_count": self.connection_failure_count,
            "events": [asdict(e) for e in self.events],
        }

        os.makedirs(os.path.dirname(self.emergency_state_path), exist_ok=True)

        with open(self.emergency_state_path, "w") as f:
            json.dump(state, f, indent=2)

        logger.critical(
            "Emergency state written to %s", self.emergency_state_path
        )

    # ==================================================================
    # State Transitions
    # ==================================================================

    def _transition_state(
        self,
        new_state: SafetyState,
        message: str,
    ) -> None:
        """Transition to a new safety state."""
        old_state = self.state
        self.state = new_state

        logger.warning(
            "Safety state transition: %s → %s (%s)",
            old_state.value, new_state.value, message,
        )

        event = SafetyEvent(
            timestamp=datetime.now().isoformat(),
            event_type="STATE_TRANSITION",
            state_before=old_state.value,
            state_after=new_state.value,
            message=message,
        )
        self.events.append(event)
