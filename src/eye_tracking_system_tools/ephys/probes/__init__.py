"""Probe files shipped with PETS (see README.md here)."""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))


def probe_path(name: str) -> str:
    """A probe file by name (from this folder) or by path."""
    if os.path.exists(name):
        return os.path.abspath(name)
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        known = sorted(n for n in os.listdir(HERE) if n.endswith('.prb'))
        raise FileNotFoundError(f'probe {name} not found; known: {known}')
    return p
