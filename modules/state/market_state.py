from dataclasses import dataclass, field
import pandas as pd
from datetime import datetime
from typing import Union, Optional, Dict, Any

@dataclass
class MarketState:
    prices: Optional[pd.DataFrame] = None
    returns: Optional[pd.DataFrame] = None
    value_signal: Optional[pd.Series] = None
    alpha_smooth: Optional[pd.Series] = None
    regime_scale: Optional[float] = None
    macro_mult: Optional[float] = None
    final_macro_scale: Optional[float] = None
    dd_scale: Optional[float] = None
    final_scale: Optional[float] = None
    weights: Optional[pd.Series] = None
    market_states: Optional[Dict[str, Any]] = None
    current_positions: Optional[Dict[str, int]] = None
    average_cost: Optional[Dict[str, float]] = None
    unrealized_pnl: Optional[Dict[str, float]] = None
    portfolio_value: Optional[float] = None
    current_cash: Optional[float] = None
    sentiment: Optional[Union[float, str]] = None  # str for "UNAVAILABLE"
    data_timestamp: Optional[datetime] = None
    signal_timestamp: Optional[datetime] = None
    strategy_version: str = "2.1.0"  # default value

    def is_valid(self) -> bool:
        """Quick check if core fields are populated."""
        required = ['prices', 'portfolio_value', 'current_cash']
        return all(getattr(self, field) is not None for field in required)