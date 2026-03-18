"""
Phase 9 Entry Point — Absolute Orchestration with Debugging

The "Only Path" Rule: main.py is the entry point with added debugging.
Core logic still lives in StrategyOrchestrator.
"""
import os
import sys

# Add the project root directory to the Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

import asyncio
import logging
import traceback
from datetime import datetime, timedelta
from pytz import UTC

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s')
logger = logging.getLogger(__name__)

from modules.orchestrator.strategy_orchestrator import StrategyOrchestrator
from modules.utils.debug_trace import debug_trace

@debug_trace
async def main():
    logger.info("======================================================================")
    logger.info("  Quantitative Portfolio Optimizer v3.0.0")
    logger.info("  Phase 9: Institutional Integration & Mathematical Hardening")
    logger.info("======================================================================")

    try:
        await StrategyOrchestrator.launch()
    except Exception as e:
        logger.error("✗ Unexpected Error occurred:")
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    asyncio.run(main())
