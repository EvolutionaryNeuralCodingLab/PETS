"""Block time as people read it."""

from __future__ import annotations


def format_time(ms: float, decimals: int = 1) -> str:
    """Milliseconds in the block as ``m:ss.s`` (``116361.55`` -> ``1:56.4``)."""
    sign = "-" if ms < 0 else ""
    scale = 10**decimals
    ticks = int(round(abs(ms) / 1000.0 * scale))
    minutes, rest = divmod(ticks, 60 * scale)
    width = 3 + decimals if decimals else 2
    return f"{sign}{minutes}:{rest / scale:0{width}.{decimals}f}"
