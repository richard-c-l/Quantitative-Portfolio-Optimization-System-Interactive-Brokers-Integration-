from dataclasses import dataclass
from typing import Union, Optional

@dataclass
class ExecutionRecord:
    ticker: str
    last_signal: str
    executed: bool
    execution_time: Union[str, None] = None  # Fixed: Union instead of |

class ExecutionState:
    def __init__(self):
        self.records = {}

    def sync_from_ib(self, ib_positions: dict):
        """
        Sync execution state from current IBKR positions.
        - executed=True if position != 0
        """
        for ticker, pos in ib_positions.items():
            self.records[ticker] = ExecutionRecord(
                ticker=ticker,
                last_signal="NONE",
                executed=(pos != 0),
                execution_time=None
            )

    def mark_signal(self, ticker: str, signal: str):
        """
        Record a model-generated signal (does NOT mark as executed).
        """
        rec = self.records.get(ticker)
        if not rec:
            self.records[ticker] = ExecutionRecord(
                ticker=ticker,
                last_signal=signal,
                executed=False,
                execution_time=None
            )
        else:
            rec.last_signal = signal
            # Do NOT change executed here — only IBKR positions can do that