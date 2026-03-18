# modules/utils/exceptions.py
class APIError(Exception):
    """API-specific failures (rate limits, auth, connection, etc.)."""
    pass

class DataUnavailableError(Exception):
    """Required data missing, stale, or invalid."""
    pass

class LogicError(Exception):
    """Internal logic violation (constraint infeasibility, invalid state, etc.)."""
    pass

class DataIntegrityError(Exception):
    """Raised when data fails validation checks (zero variance, empty data, etc.)"""
    pass