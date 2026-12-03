"""Tolerant parsing of numeric settings from environment variables."""

import os


def positive_float(variable: str, default: float) -> float:
    """Return ``$variable`` as a positive float, or ``default``.

    An unset, blank, unparsable, zero or negative value falls back to
    ``default`` instead of raising, so a mistyped setting cannot stop startup.
    """
    raw = os.environ.get(variable, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        value = default
    return value if value > 0 else default
