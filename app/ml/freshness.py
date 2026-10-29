"""Fail-closed artifact age; legacy naive clocks have no inferred timezone."""
from datetime import datetime, timezone


def model_age_hours(trained_at):
    if not isinstance(trained_at, datetime) or trained_at.tzinfo is None:
        return float('inf')
    try:
        if trained_at.utcoffset() is None:
            return float('inf')
        age = (datetime.now(timezone.utc) - trained_at).total_seconds() / 3600
        return age if age >= 0 else float('inf')
    except (TypeError, ValueError, OverflowError):
        return float('inf')
