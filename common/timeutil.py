"""Time helpers shared across the backend."""

from datetime import datetime, timezone


def utcnow() -> datetime:
    """Current UTC time as a naive datetime.

    SQLite returns naive values even for ``DateTime(timezone=True)`` columns,
    so every stored and compared timestamp in Synapse uses naive UTC.
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)
