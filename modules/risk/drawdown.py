import pandas as pd

def drawdown_scale(prices: pd.Series, window: int = 252) -> float:
    """
    Scales portfolio exposure based on rolling maximum drawdown.

    Parameters
    ----------
    prices : pd.Series
        Price series (e.g., portfolio proxy or index)
    window : int
        Rolling lookback window in trading days (default 252 = ~1 year)

    Returns
    -------
    float
        Exposure multiplier between 0.3 and 1.0
    """
    if len(prices) < 2:
        return 1.0

    # Use only the recent window for drawdown assessment
    recent = prices.iloc[-window:] if len(prices) > window else prices
    peak = recent.cummax()
    drawdown = (recent / peak - 1).min()

    if drawdown < -0.30:
        return 0.3
    elif drawdown < -0.20:
        return 0.6
    else:
        return 1.0
