import os

class Settings:
    def __init__(self):
        # ===== IBKR CONNECTION =====
        self.IB_HOST = os.getenv('IB_HOST', '127.0.0.1')
        self.IB_PORT = int(os.getenv('IB_PORT', 7497))
        self.IB_CLIENT_ID = int(os.getenv('IB_CLIENT_ID', 1))

        # Timeout for API connection attempts (in seconds)
        self.IB_CONNECTION_TIMEOUT = int(os.getenv('IB_CONNECTION_TIMEOUT', 30))

        # ===== MODE / SAFETY =====
        self.PAPER_TRADING = True
        self.SHADOW_MODE = True

        # ===== PORTFOLIO =====
        self.INITIAL_CASH = 25000.0
        self.MAX_WEIGHT = 0.25

        # Cash buffer (keep some cash for safety)
        self.CASH_BUFFER_PCT = 0.10  # 10% minimum cash

        # Tolerance band (no trade if delta < this %)
        self.TOLERANCE_BAND = 0.005  # 0.5%

        # Time memory (days to suppress repeat suggestion)
        self.TRADE_MEMORY_DAYS = 3

        # Hysteresis thresholds
        self.MIN_CASH_TRADE = 500
        self.MIN_PORTFOLIO_DELTA = 0.03  # 3%

        # ===== SIGNAL SETTINGS =====
        self.SMOOTHING_WINDOW = 5
        self.REBALANCE_FREQ = "W"

        # ===== UNIVERSE =====
        self.TICKERS = [
            'AAPL','MSFT','NVDA','GOOGL','AMZN','TSLA',
            'QBTS','IONQ','RGTI','QUBT','QMCO','AMD',
            'CRWV','FRMI','WYFI','SOFI', 'BE', 'IREN', 'RKLB',
            'META', 'BRK.B', 'JPM', 'WMT', 'JNJ', 'PFE', 'KO', 'MCD', 'XOM', 'CVX',
            'CAT', 'GE', 'LMT', 'F', 'VZ', 'CSCO', 'INTC', 'QCOM', 'IBM', 'CRM',
            'ADBE', 'PYPL', 'UBER', 'SPOT', 'NFLX', 'DIS', 'V', 'MA', 'BAC', 'HD',
            'TGT', 'MRK', 'PEP', 'SBUX', 'CMG', 'COP', 'SLB', 'DE', 'MMM', 'RTX',
            'BA', 'GM'
        ]

        self.MARKET_PROXY = 'SPY'
        self.GOLD_TICKER = 'GC=F'
        self.VIX_TICKER = 'VIX'
        self.YIELD_10Y = '10Y'
        self.YIELD_2Y = '2Y'

        # Macro settings
        self.MACRO_EXPOSURE_MIN = 0.30
        self.MACRO_EXPOSURE_MAX = 1.20
        self.GOLD_SPY_RATIO_WINDOW = 63
        self.GOLD_SPY_LOW_THRESHOLD = 0.0
        self.GOLD_SPY_HIGH_THRESHOLD = 0.5
        self.VIX_HIGH_THRESHOLD = 25
        self.YIELD_CURVE_INVERSION_THRESHOLD = 0.0
        self.BREADTH_THRESHOLD = 0.5

        # Historical uncertainty periods
        self.HIGH_UNCERTAINTY_PERIODS = [
            ('2018-03-01', '2019-12-31'),
            ('2020-02-01', '2020-04-30'),
            ('2022-02-01', '2022-06-30'),
            ('2025-03-01', '2025-09-30'),
        ]

        self.SHOW_NEWS_CONTEXT = True
        self.NEWS_QUERY = "US tariffs OR US trade war OR US politics"

        self.SIGMOID_STEEPNESS = 5.0
        self.CONFIDENCE_WINDOW = 63

        self.VALUATION_BAND_LOW = 0.3
        self.VALUATION_BAND_HIGH = 0.7

        self.SECTOR_MAP = {
            'AAPL':'Tech', 'MSFT':'Tech', 'NVDA':'Semi', 'GOOGL':'Tech',
            'AMZN':'Consumer', 'TSLA':'Auto', 'AMD':'Semi', 'META':'Tech',
            'QBTS':'Quantum', 'IONQ':'Quantum', 'RGTI':'Quantum',
            'QUBT':'Quantum', 'QMCO':'Quantum',
            'CRWV':'AI', 'WYFI':'AI',
            'FRMI':'Energy', 'BE':'Energy', 'IREN':'Energy',
            'SOFI':'Fintech', 'RKLB':'Aerospace',
            'BRK.B':'Finance', 'JPM':'Finance', 'V':'Payments', 'MA':'Payments', 'BAC':'Finance',
            'WMT':'Consumer', 'HD':'Consumer', 'TGT':'Consumer',
            'JNJ':'Healthcare', 'PFE':'Healthcare', 'MRK':'Healthcare',
            'KO':'Consumer', 'PEP':'Consumer', 'MCD':'Consumer', 'SBUX':'Consumer', 'CMG':'Consumer',
            'XOM':'Energy', 'CVX':'Energy', 'COP':'Energy', 'SLB':'Energy',
            'CAT':'Industrials', 'GE':'Industrials', 'DE':'Industrials', 'MMM':'Industrials',
            'LMT':'Industrials', 'RTX':'Industrials', 'BA':'Industrials',
            'F':'Auto', 'GM':'Auto',
            'VZ':'Communications', 'CSCO':'Tech', 'INTC':'Semi', 'QCOM':'Semi',
            'IBM':'Tech', 'CRM':'Tech', 'ADBE':'Tech', 'PYPL':'Fintech',
            'UBER':'Consumer', 'SPOT':'Entertainment', 'NFLX':'Entertainment', 'DIS':'Entertainment'
        }

        self.SECTOR_LIMITS = {
            'Tech': 0.4, 'Semi': 0.3, 'Consumer': 0.3, 'Auto': 0.2,
            'Quantum': 0.3, 'AI': 0.3, 'Energy': 0.3, 'Fintech': 0.2,
            'Aerospace': 0.2, 'Finance': 0.3, 'Healthcare': 0.3,
            'Industrials': 0.3, 'Communications': 0.3, 'Entertainment': 0.3,
            'Payments': 0.3
        }

        self.BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.DATA_DIR = os.path.join(self.BASE_DIR, 'data', 'historical')
        self.LOG_DIR = os.path.join(self.BASE_DIR, 'data', 'logs')

        self.ensure_paths()

    def ensure_paths(self):
        os.makedirs(self.DATA_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)

# Initialize settings
settings = Settings()