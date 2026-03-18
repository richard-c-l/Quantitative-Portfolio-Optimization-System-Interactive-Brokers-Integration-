from dataclasses import dataclass
from enum import Enum
import pandas as pd
import numpy as np
from typing import Union, Tuple, Optional
from config.settings import Settings

class SignalState(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    NONE = "NONE"

class BlockReason(Enum):
    NO_EDGE = "NO_EDGE"
    REGIME_RISK = "REGIME_RISK"
    COST_DOMINATED = "COST_DOMINATED"
    RISK_LIMIT = "RISK_LIMIT"
    TOLERANCE = "TOLERANCE"
    DATA_MISSING = "DATA_MISSING"

@dataclass
class AssetDecision:
    ticker: str
    signal: SignalState
    block_reason: Union[BlockReason, None]
    target_weight: float
    current_weight: float
    entry_zone: Optional[Tuple[float, float]]
    target_price: Optional[float]
    stop_price: Optional[float]
    expected_rr: Optional[float]
    explanation: str

class DecisionEngine:
    @staticmethod
    def decide(
        prices: pd.DataFrame,
        alpha: pd.Series,
        target_weights: pd.Series,
        current_positions: dict,
        avg_cost: dict,
        portfolio_value: float,
        regime_scale: float
    ) -> list[AssetDecision]:
        decisions = []

        for t in target_weights.index:
            if t not in prices.columns or t not in alpha.index:
                decisions.append(
                    AssetDecision(
                        ticker=t,
                        signal=SignalState.NONE,
                        block_reason=BlockReason.DATA_MISSING,
                        target_weight=0.0,
                        current_weight=0.0,
                        entry_zone=None,
                        target_price=None,
                        stop_price=None,
                        expected_rr=None,
                        explanation="Missing price or alpha data"
                    )
                )
                continue

            price = prices[t].iloc[-1]
            cur_pos = current_positions.get(t, 0)
            cur_weight = (cur_pos * price) / portfolio_value if portfolio_value > 0 else 0.0
            tgt_weight = target_weights[t]
            delta = tgt_weight - cur_weight

            # Tolerance block
            if abs(delta) < Settings.TOLERANCE_BAND:
                decisions.append(
                    AssetDecision(
                        ticker=t,
                        signal=SignalState.HOLD,
                        block_reason=BlockReason.TOLERANCE,
                        target_weight=tgt_weight,
                        current_weight=cur_weight,
                        entry_zone=None,
                        target_price=None,
                        stop_price=None,
                        expected_rr=None,
                        explanation="Within rebalance tolerance"
                    )
                )
                continue

            # Regime block
            if regime_scale < 0.5 and delta > 0:
                decisions.append(
                    AssetDecision(
                        ticker=t,
                        signal=SignalState.HOLD,
                        block_reason=BlockReason.REGIME_RISK,
                        target_weight=tgt_weight,
                        current_weight=cur_weight,
                        entry_zone=None,
                        target_price=None,
                        stop_price=None,
                        expected_rr=None,
                        explanation=f"Regime suppresses new risk (scale={regime_scale:.2f})"
                    )
                )
                continue

            # No edge / low conviction — use percentile threshold on alpha distribution
            alpha_pctile = alpha.rank(pct=True)
            if alpha_pctile[t] < 0.3:
                decisions.append(
                    AssetDecision(
                        ticker=t,
                        signal=SignalState.HOLD,
                        block_reason=BlockReason.NO_EDGE,
                        target_weight=tgt_weight,
                        current_weight=cur_weight,
                        entry_zone=None,
                        target_price=None,
                        stop_price=None,
                        expected_rr=None,
                        explanation="Alpha below 30th percentile conviction threshold"
                    )
                )
                continue

            # Cost dominance — compare dollar value of weight change vs estimated transaction cost
            atr = prices[t].pct_change().rolling(20).std().iloc[-1] * price
            estimated_cost = atr * 0.1  # spread + impact proxy in dollars
            dollar_delta = abs(delta) * portfolio_value
            if dollar_delta < estimated_cost:
                decisions.append(
                    AssetDecision(
                        ticker=t,
                        signal=SignalState.HOLD,
                        block_reason=BlockReason.COST_DOMINATED,
                        target_weight=tgt_weight,
                        current_weight=cur_weight,
                        entry_zone=None,
                        target_price=None,
                        stop_price=None,
                        expected_rr=None,
                        explanation="Expected edge < transaction costs"
                    )
                )
                continue

            # Actionable BUY / SELL
            direction = SignalState.BUY if delta > 0 else SignalState.SELL

            # Valuation bands (ATR-based)
            entry_low = price * 0.99
            entry_high = price * 1.01
            target = price + (2.5 * atr if direction == SignalState.BUY else -2.5 * atr)
            stop = price - (1.5 * atr if direction == SignalState.BUY else -1.5 * atr)
            rr = abs(target - price) / abs(price - stop) if stop != price else None

            decisions.append(
                AssetDecision(
                    ticker=t,
                    signal=direction,
                    block_reason=None,
                    target_weight=tgt_weight,
                    current_weight=cur_weight,
                    entry_zone=(entry_low, entry_high),
                    target_price=target,
                    stop_price=stop,
                    expected_rr=rr,
                    explanation="Meets alpha, risk, and regime criteria"
                )
            )

        return decisions