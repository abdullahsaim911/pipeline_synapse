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


FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def env_flag(variable: str, default: bool = True) -> bool:
    """Return ``$variable`` as an on/off switch.

    Unset or blank uses ``default``; "0", "false", "no" and "off" (any case)
    mean off; anything else means on.
    """
    raw = os.environ.get(variable, "").strip().lower()
    if not raw:
        return default
    return raw not in FALSE_VALUES
