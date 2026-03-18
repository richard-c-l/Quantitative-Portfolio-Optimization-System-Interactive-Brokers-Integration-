import pandas as pd
import numpy as np
from modules.utils.data_fetch import IBDataFetcher
from modules.alpha.alpha_engine import AlphaEngine
from modules.regime.regime_engine import RegimeEngine
from modules.macro.macro_overlay import MacroOverlay
from modules.risk.risk_engine import RiskEngine
from modules.risk.drawdown import drawdown_scale
from config.settings import Settings
import logging
from holidays import US

def run_backtest(ib):
    # Fetch historical data
    fetcher = IBDataFetcher(ib)
    prices = fetcher.get_daily_data_bulk(Settings.TICKERS, duration='15 Y')  # long history

    # Use historical S&P membership (simulate with static list for now)
    historical_tickers = Settings.TICKERS  # Replace with point-in-time universe fetch

    # Calendar-aware rebalance (weekly on Fridays)
    dates = prices.index
    rebalance_dates = [d for d in dates if d.weekday() == 4 and d not in US(years=d.year)]

    # Track shares, not weights
    holdings = pd.DataFrame(index=prices.index, columns=historical_tickers, data=0.0)
    cash = pd.Series(index=prices.index, data=Settings.INITIAL_CASH)
    
    # Track average cost for tax calculations
    average_cost = {}

    for i in range(1, len(rebalance_dates)):
        start = rebalance_dates[i-1]
        end = rebalance_dates[i]

        window_prices = prices.loc[start:end]
        window_returns = window_prices.pct_change().dropna()

        # Real alpha
        value_signal = pd.Series(np.random.uniform(0.3, 0.7, len(window_prices.columns)), index=window_prices.columns)  # replace with real
        alpha = AlphaEngine.blended_alpha(window_prices, value_signal)

        # Regime
        spy_prices = window_prices[Settings.MARKET_PROXY]
        gold_prices = window_prices[Settings.GOLD_TICKER] if Settings.GOLD_TICKER in window_prices else None
        scale = RegimeEngine().exposure(spy_prices, gold_prices)
        macro_mult = MacroOverlay.get_exposure_multiplier(scale, spy_prices, gold_prices)
        final_scale = macro_mult * drawdown_scale(window_prices.mean(axis=1))

        # Optimize
        weights = RiskEngine.optimize(alpha, window_returns, final_scale, Settings.MAX_WEIGHT)

        # Apply to holdings (track shares)
        current_prices = window_prices.iloc[-1]
        for t, w in weights.items():
            target_value = w * (cash[end] + holdings.loc[end] @ current_prices)
            target_shares = target_value / current_prices[t]
            delta_shares = target_shares - holdings.loc[end, t]
            
            # Update holdings
            holdings.loc[end, t] = target_shares
            
            # Update average cost for buys
            if delta_shares > 0:
                # Calculate new average cost
                old_shares = holdings.loc[end, t] - delta_shares
                old_cost = average_cost.get(t, current_prices[t])
                new_cost = (old_shares * old_cost + delta_shares * current_prices[t]) / holdings.loc[end, t]
                average_cost[t] = new_cost
            
            # Transaction cost
            cost = abs(delta_shares) * current_prices[t] * (Settings.TRANSACTION_COST_BPS / 10000)
            cash[end] -= cost

            # Tax on gains (short-term if held <1 year)
            if delta_shares < 0:
                hold_time = (end - holdings[holdings[t] > 0].index.min()).days
                if hold_time < 365:
                    gain = -delta_shares * (current_prices[t] - average_cost.get(t, current_prices[t]))
                    tax = gain * Settings.SHORT_TERM_TAX_RATE if gain > 0 else 0
                    cash[end] -= tax

        # Forward-fill holdings and cash
        holdings = holdings.ffill()
        cash = cash.ffill()

    # Metrics
    portfolio = cash + holdings @ prices
    log_returns = np.log(portfolio / portfolio.shift(1)).dropna()
    cagr = np.exp(log_returns.mean() * 252) - 1
    sharpe = cagr / (log_returns.std() * np.sqrt(252))
    max_drawdown = (portfolio / portfolio.cummax() - 1).min()

    logging.info(f"Backtest CAGR: {cagr:.2%}, Sharpe: {sharpe:.2f}, Max Drawdown: {max_drawdown:.2%}")
    return {"cagr": cagr, "sharpe": sharpe, "max_drawdown": max_drawdown}