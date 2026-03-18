import pandas as pd
import numpy as np
from datetime import datetime, date
from config.settings import settings
import os
import logging

TRADE_MEMORY_PATH = os.path.join(settings.DATA_DIR, "trade_memory.parquet")

class TradeManager:
    @staticmethod
    def load_trade_memory():
        """
        Load trade memory with guaranteed datetime 'last_date' column
        """
        if os.path.exists(TRADE_MEMORY_PATH):
            df = pd.read_parquet(TRADE_MEMORY_PATH)
            if 'last_date' in df.columns:
                df['last_date'] = pd.to_datetime(df['last_date'], errors='coerce')
            else:
                df['last_date'] = pd.NaT
            logging.info(f"Loaded trade memory: {len(df)} rows")
            return df
        logging.info("No trade memory file found")
        return pd.DataFrame(columns=['ticker', 'last_action', 'last_date'])

    @staticmethod
    def save_trade_memory(df):
        """
        Save with proper datetime in 'last_date'
        """
        if 'last_date' in df.columns:
            df['last_date'] = pd.to_datetime(df['last_date'], errors='coerce')
        df.to_parquet(TRADE_MEMORY_PATH)
        logging.info(f"Trade memory saved: {df.shape[0]} entries")

    @staticmethod
    def market_state_layer(prices: pd.DataFrame, tickers) -> dict:
        states = {}
        for t in tickers:
            if t not in prices.columns:
                states[t] = {}
                continue
            p = prices[t].dropna()
            if p.empty:
                states[t] = {}
                continue

            ath = p.max()
            current = p.iloc[-1]
            pct_from_ath = (current - ath) / ath * 100 if ath != 0 else 0
            drawdown = (current - ath) / ath * 100 if ath != 0 else 0
            vol = p.pct_change().rolling(252).std()
            vol_zscore = (vol.iloc[-1] - vol.mean()) / vol.std() if len(vol) > 1 and vol.std() > 0 else 0
            trend = "BULL" if current > p.rolling(200).mean().iloc[-1] else "BEAR"
            state = "OVEREXTENDED" if pct_from_ath > -5 and vol_zscore > 1.5 else "DEEP_DRAWDOWN" if drawdown < -50 else "NEUTRAL"

            states[t] = {
                "pct_from_ath": pct_from_ath,
                "drawdown_pct": drawdown,
                "vol_zscore": vol_zscore,
                "trend": trend,
                "state": state,
                "price": current
            }
        logging.info(f"Market states computed for {len(states)} tickers")
        return states

    @staticmethod
    def print_trade_map(
        target_weights: pd.Series,
        tickers,
        ib,
        portfolio_value,
        current_positions,
        average_cost,
        unrealized_pnl,
        market_states,
        regime_scale
    ):
        """
        Generate trade guidance with robust date handling
        """
        print("\n=== TRADE GUIDANCE ===")
        print(f"Portfolio Value: ${portfolio_value:.2f}")
        print(f"Regime Confidence: {regime_scale:.2f}")

        memory = TradeManager.load_trade_memory()
        today = datetime.now().date()  # pure date object

        any_trade = False
        for t in tickers:
            current_pos = current_positions.get(t, 0)
            # Use market price from market_states for current value, not average cost
            market_price = market_states.get(t, {}).get('price', 0)
            current_weight = (current_pos * market_price) / portfolio_value if portfolio_value > 0 else 0.0
            target_weight = target_weights.get(t, 0)
            delta_weight = target_weight - current_weight
            cash_delta = delta_weight * portfolio_value

            if abs(delta_weight) < settings.TOLERANCE_BAND:
                print(f"{t}: HOLD (within tolerance band)")
                continue

            # Time memory check - FULLY SAFE VERSION
            last = memory[memory['ticker'] == t]
            skip = False
            if not last.empty:
                last_date_raw = last.iloc[0]['last_date']
                last_date = None

                # Convert safely
                if pd.notna(last_date_raw):
                    try:
                        last_date = pd.Timestamp(last_date_raw).date()
                    except (ValueError, TypeError) as conv_err:
                        logging.warning(f"Failed to convert date for {t}: {last_date_raw} ({conv_err})")

                if last_date is not None:
                    try:
                        days_diff = (today - last_date).days
                        if days_diff < settings.TRADE_MEMORY_DAYS and days_diff >= 0:
                            last_action = last.iloc[0]['last_action']
                            print(f"{t}: HOLD (recent {last_action} on {last_date})")
                            skip = True
                    except TypeError as sub_err:
                        logging.warning(f"Date subtraction failed for {t}: {sub_err}")

            if skip:
                continue

            any_trade = True
            action = "BUY" if delta_weight > 0 else "SELL"
            state = market_states.get(t, {})
            pnl = unrealized_pnl.get(t, 0)

            print(f"\n{t.upper()}")
            print(f"  Current weight: {current_weight*100:.1f}%")
            print(f"  Target weight: {target_weight*100:.1f}%")
            print(f"  Action: {action} ~${abs(cash_delta):.2f}")
            print(f"  Price context: {state.get('pct_from_ath', 0):.1f}% from ATH ({state.get('state', 'NEUTRAL')})")
            print(f"  Volatility: {state.get('vol_zscore', 0):.1f}σ")
            print(f"  Trend: {state.get('trend', 'NEUTRAL')}")
            print(f"  Unrealized P&L: ${pnl:.2f}")
            print(f"  Suggested execution: 2–3 tranches over 3–5 days")

            # Update memory - save as full Timestamp
            new_row = pd.DataFrame([{
                'ticker': t,
                'last_action': action,
                'last_date': pd.Timestamp.now()
            }])
            memory = pd.concat([memory[memory['ticker'] != t], new_row], ignore_index=True)
            TradeManager.save_trade_memory(memory)

        if not any_trade:
            print("\nPortfolio aligned within tolerance. No trades recommended today.")

        logging.info("Trade guidance completed")