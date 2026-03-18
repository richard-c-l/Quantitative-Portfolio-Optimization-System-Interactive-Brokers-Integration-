from modules.decision.decision_engine import SignalState, BlockReason
from config.settings import Settings

class OutputEngine:
    @staticmethod
    def render(state, decisions):
        print(f"\n=== DAILY DECISION SUMMARY ===")
        print(f"Strategy Version: {state.strategy_version}")
        print(f"Signal Time: {state.signal_timestamp}")
        print(f"Portfolio Value: ${state.portfolio_value:,.2f}")
        print(f"Cash: ${state.current_cash:,.2f}")
        print(f"Deployable Capital: ${state.portfolio_value * state.regime_scale:,.2f} ({state.regime_scale*100:.0f}%)")
        print(f"Regime: {'Risk-On' if state.regime_scale > 0.7 else 'Risk-Off'} (Confidence {state.regime_scale:.2f})")

        actionable = [d for d in decisions if d.signal in (SignalState.BUY, SignalState.SELL)]
        blocked = [d for d in decisions if d.signal == SignalState.HOLD]

        if not actionable:
            print("\nNO ACTIONABLE TRADES TODAY")
            print("Reason: No assets exceed conviction threshold after costs/regime.")
            print(f"Blocked Capital: ${state.portfolio_value - state.current_cash:,.2f}")
        else:
            print("\nTop Opportunities:")
            # FIXED: None-safe key for sorting (fallback to 0 if expected_rr is None)
            sorted_actionable = sorted(
                actionable,
                key=lambda x: x.expected_rr if x.expected_rr is not None else 0,
                reverse=True
            )[:3]

            for d in sorted_actionable:
                print(f"\n{d.ticker} — {d.signal.value}")
                print(f" Entry Zone: {d.entry_zone}")
                print(f" Target: {d.target_price:.2f}" if d.target_price is not None else " Target: N/A")
                print(f" Stop: {d.stop_price:.2f}" if d.stop_price is not None else " Stop: N/A")
                print(f" Expected R/R: {d.expected_rr:.2f}" if d.expected_rr is not None else " Expected R/R: N/A")
                print(f" Reason: {d.explanation}")

        print("\nBlocked / Hold States:")
        for d in blocked[:10]:
            reason = d.block_reason.value if d.block_reason else 'UNKNOWN'
            print(f"{d.ticker}: HOLD — {reason} ({d.explanation})")