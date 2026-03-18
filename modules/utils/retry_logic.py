"""
Retry Logic with Exponential Backoff + Jitter — Phase 7

Provides resilient API call wrappers for IBKR connection handling.

Exponential Backoff Formula
----------------------------
delay = min(
    base_delay * (2 ** attempt),
    max_delay
) + random_jitter(0, max_jitter)

Jitter prevents "thundering herd" problem when multiple processes retry
simultaneously (e.g., after IBKR gateway restart).

Usage
-----
from modules.utils.retry_logic import retry_with_backoff

@retry_with_backoff(max_retries=3, base_delay_ms=1000)
async def fetch_data(ib, ticker):
    return await ib.reqHistoricalDataAsync(...)

result = await fetch_data(ib, "AAPL")
"""

import asyncio
import random
import logging
from typing import Callable, Any, Optional
from functools import wraps

logger = logging.getLogger(__name__)


# ======================================================================
# Retry Decorator
# ======================================================================

def retry_with_backoff(
    max_retries: int = 3,
    base_delay_ms: int = 1000,
    max_delay_ms: int = 30000,
    max_jitter_ms: int = 500,
    exceptions: tuple = (Exception,),
    on_retry: Optional[Callable] = None,
):
    """
    Decorator for retrying async functions with exponential backoff + jitter.

    Parameters
    ----------
    max_retries : int
        Maximum number of retry attempts (excluding initial call).
    base_delay_ms : int
        Base delay in milliseconds for exponential backoff.
    max_delay_ms : int
        Maximum delay cap in milliseconds.
    max_jitter_ms : int
        Maximum random jitter to add (milliseconds).
    exceptions : tuple
        Exception types to catch and retry.
    on_retry : callable, optional
        Callback function(attempt, exception, delay_ms) called before each retry.

    Returns
    -------
    decorator
        Function decorator.

    Example
    -------
    @retry_with_backoff(max_retries=3, base_delay_ms=1000)
    async def fetch_data(ib, ticker):
        return await ib.reqHistoricalDataAsync(...)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> Any:
            last_exception = None

            for attempt in range(max_retries + 1):  # +1 for initial call
                try:
                    return await func(*args, **kwargs)

                except exceptions as e:
                    last_exception = e

                    # Don't retry on last attempt
                    if attempt == max_retries:
                        logger.error(
                            "%s failed after %d attempts: %s",
                            func.__name__, max_retries + 1, e
                        )
                        raise

                    # Calculate backoff delay with jitter
                    base_delay = min(
                        base_delay_ms * (2 ** attempt),
                        max_delay_ms
                    )
                    jitter = random.uniform(0, max_jitter_ms)
                    delay_ms = base_delay + jitter
                    delay_sec = delay_ms / 1000.0

                    logger.warning(
                        "%s attempt %d/%d failed: %s. Retrying in %.2fs...",
                        func.__name__, attempt + 1, max_retries + 1,
                        e, delay_sec
                    )

                    # Call user-provided callback
                    if on_retry:
                        on_retry(attempt + 1, e, delay_ms)

                    await asyncio.sleep(delay_sec)

            # Should never reach here, but satisfy type checker
            raise last_exception

        return wrapper
    return decorator


# ======================================================================
# Synchronous Retry (for blocking calls)
# ======================================================================

def retry_with_backoff_sync(
    max_retries: int = 3,
    base_delay_ms: int = 1000,
    max_delay_ms: int = 30000,
    max_jitter_ms: int = 500,
    exceptions: tuple = (Exception,),
    on_retry: Optional[Callable] = None,
):
    """
    Decorator for retrying synchronous functions with exponential backoff + jitter.

    Same as retry_with_backoff but for non-async functions.
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            import time

            last_exception = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)

                except exceptions as e:
                    last_exception = e

                    if attempt == max_retries:
                        logger.error(
                            "%s failed after %d attempts: %s",
                            func.__name__, max_retries + 1, e
                        )
                        raise

                    base_delay = min(
                        base_delay_ms * (2 ** attempt),
                        max_delay_ms
                    )
                    jitter = random.uniform(0, max_jitter_ms)
                    delay_ms = base_delay + jitter
                    delay_sec = delay_ms / 1000.0

                    logger.warning(
                        "%s attempt %d/%d failed: %s. Retrying in %.2fs...",
                        func.__name__, attempt + 1, max_retries + 1,
                        e, delay_sec
                    )

                    if on_retry:
                        on_retry(attempt + 1, e, delay_ms)

                    time.sleep(delay_sec)

            raise last_exception

        return wrapper
    return decorator


# ======================================================================
# Retry Function (procedural API)
# ======================================================================

async def retry_async(
    coro_func: Callable,
    *args,
    max_retries: int = 3,
    base_delay_ms: int = 1000,
    max_delay_ms: int = 30000,
    max_jitter_ms: int = 500,
    exceptions: tuple = (Exception,),
    **kwargs
) -> Any:
    """
    Retry an async function with exponential backoff (procedural API).

    Parameters
    ----------
    coro_func : callable
        Async function to retry.
    *args : tuple
        Positional arguments for coro_func.
    max_retries : int
        Maximum retry attempts.
    base_delay_ms : int
        Base delay in milliseconds.
    max_delay_ms : int
        Maximum delay cap.
    max_jitter_ms : int
        Maximum jitter.
    exceptions : tuple
        Exceptions to catch.
    **kwargs : dict
        Keyword arguments for coro_func.

    Returns
    -------
    Any
        Return value from coro_func.

    Example
    -------
    result = await retry_async(
        ib.reqHistoricalDataAsync,
        contract, '', '1 Y', '1 day',
        max_retries=3,
    )
    """
    last_exception = None

    for attempt in range(max_retries + 1):
        try:
            return await coro_func(*args, **kwargs)

        except exceptions as e:
            last_exception = e

            if attempt == max_retries:
                logger.error(
                    "%s failed after %d attempts: %s",
                    coro_func.__name__, max_retries + 1, e
                )
                raise

            base_delay = min(
                base_delay_ms * (2 ** attempt),
                max_delay_ms
            )
            jitter = random.uniform(0, max_jitter_ms)
            delay_ms = base_delay + jitter
            delay_sec = delay_ms / 1000.0

            logger.warning(
                "%s attempt %d/%d failed: %s. Retrying in %.2fs...",
                coro_func.__name__, attempt + 1, max_retries + 1,
                e, delay_sec
            )

            await asyncio.sleep(delay_sec)

    raise last_exception
