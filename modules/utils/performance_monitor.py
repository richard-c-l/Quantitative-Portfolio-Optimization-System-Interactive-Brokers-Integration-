"""
Performance Monitoring — Phase 8 Remediation

Component-level performance tracking with instrumentation gates:
- Timing metrics (execution time per component)
- Memory usage tracking
- Operation counts
- Resource utilization alerts
"""

import time
import logging
import psutil
import functools
from dataclasses import dataclass
from typing import Dict, Optional, List

logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Performance metrics for a monitored operation."""
    operation: str
    start_time: float
    end_time: float
    duration_ms: float
    memory_start_mb: float
    memory_end_mb: float
    memory_delta_mb: float
    peak_memory_mb: float
    operation_count: int = 1
    alerts: List[str] = None

    def to_dict(self) -> dict:
        """Convert metrics to dictionary format."""
        return {
            'operation': self.operation,
            'duration_ms': self.duration_ms,
            'memory_delta_mb': self.memory_delta_mb,
            'peak_memory_mb': self.peak_memory_mb,
            'operation_count': self.operation_count,
            'alerts': self.alerts or []
        }


class PerformanceMonitor:
    """
    Component-level performance monitoring with alert thresholds.

    Usage:
        monitor = PerformanceMonitor()

        @monitor.track("optimize_portfolio")
        def optimize_portfolio():
            ...

        # Get metrics
        metrics = monitor.get_metrics("optimize_portfolio")
        all_metrics = monitor.get_all_metrics()
    """

    def __init__(self):
        self._metrics: Dict[str, PerformanceMetrics] = {}

        # Default thresholds
        self.max_duration_ms = 5000  # 5 seconds
        self.max_memory_mb = 1000    # 1 GB
        self.max_memory_delta_mb = 100  # 100 MB per operation

    def track(self, operation: str):
        """Decorator to track performance of an operation."""
        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                # Start monitoring
                start_time = time.perf_counter()
                process = psutil.Process()
                memory_start = process.memory_info().rss / 1024 / 1024

                try:
                    result = func(*args, **kwargs)

                    # End monitoring
                    end_time = time.perf_counter()
                    memory_end = process.memory_info().rss / 1024 / 1024
                    peak_memory = process.memory_info().peak_wset / 1024 / 1024

                    # Compute metrics
                    duration_ms = (end_time - start_time) * 1000
                    memory_delta = memory_end - memory_start

                    # Check for alerts
                    alerts = []
                    if duration_ms > self.max_duration_ms:
                        alerts.append(
                            f"Operation exceeded max duration: {duration_ms:.1f}ms > {self.max_duration_ms}ms"
                        )
                    if memory_end > self.max_memory_mb:
                        alerts.append(
                            f"Total memory exceeded: {memory_end:.1f}MB > {self.max_memory_mb}MB"
                        )
                    if memory_delta > self.max_memory_delta_mb:
                        alerts.append(
                            f"Memory growth exceeded: {memory_delta:.1f}MB > {self.max_memory_delta_mb}MB"
                        )

                    # Store metrics
                    if operation not in self._metrics:
                        self._metrics[operation] = PerformanceMetrics(
                            operation=operation,
                            start_time=start_time,
                            end_time=end_time,
                            duration_ms=duration_ms,
                            memory_start_mb=memory_start,
                            memory_end_mb=memory_end,
                            memory_delta_mb=memory_delta,
                            peak_memory_mb=peak_memory,
                            alerts=alerts
                        )
                    else:
                        # Update existing metrics
                        current = self._metrics[operation]
                        current.duration_ms = (
                            (current.duration_ms * current.operation_count + duration_ms) /
                            (current.operation_count + 1)  # Running average
                        )
                        current.memory_delta_mb += memory_delta
                        current.peak_memory_mb = max(current.peak_memory_mb, peak_memory)
                        current.operation_count += 1
                        if alerts:
                            if current.alerts is None:
                                current.alerts = alerts
                            else:
                                current.alerts.extend(alerts)

                    # Log any alerts
                    for alert in alerts:
                        logger.warning(f"Performance alert in {operation}: {alert}")

                    return result

                except Exception as e:
                    logger.error(f"Error in monitored operation {operation}: {e}")
                    raise

            return wrapper
        return decorator

    def get_metrics(self, operation: str) -> Optional[PerformanceMetrics]:
        """Get metrics for a specific operation."""
        return self._metrics.get(operation)

    def get_all_metrics(self) -> Dict[str, dict]:
        """Get all metrics in dictionary format."""
        return {
            op: metrics.to_dict()
            for op, metrics in self._metrics.items()
        }

    def clear_metrics(self):
        """Clear all stored metrics."""
        self._metrics.clear()


# Global instance
monitor = PerformanceMonitor()