"""Classic screenshot regression runner and offline comparison API."""

from .capture import capture_suite
from .regression import compare_reports

__all__ = ["capture_suite", "compare_reports"]
