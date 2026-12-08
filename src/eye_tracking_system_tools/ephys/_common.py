"""Small shared pieces: Open Ephys event reading, straight-line bridges, interval merging, safe writes."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

HEADER_BYTES = 1024
EVENT_DTYPE = np.dtype([('ts', '<i8'), ('sn', '<i2'), ('type', 'u1'), ('proc', 'u1'),
                        ('id', 'u1'), ('ch', 'u1'), ('rec', '<u2')])
TTL_EVENT = 3


class EphysError(RuntimeError):
    """A check failed; nothing was written past the point of failure."""


def events_file(rec_dir: str) -> str:
    names = [n for n in os.listdir(rec_dir) if n.endswith('.events') and n != 'messages.events']
    if len(names) != 1:
        raise EphysError(f'expected one TTL .events file in {rec_dir}, found {names}')
    return os.path.join(rec_dir, names[0])


def ttl_edges(rec_dir: str, line: int) -> np.ndarray:
    """Timestamps (OE samples) of every edge of TTL line `line` (1-based, as in the OE GUI)."""
    e = np.fromfile(events_file(rec_dir), dtype=EVENT_DTYPE, offset=HEADER_BYTES)
    e = e[(e['type'] == TTL_EVENT) & (e['ch'] == line - 1)]
    return np.sort(e['ts'].astype(np.int64))


def bridge_between(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """n rows on a straight line strictly between rows a and b (per channel), int16."""
    w = np.arange(1, n + 1) / (n + 1)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.rint(a[None, :] + (b - a)[None, :] * w[:, None]).astype('<i2')


def bridge_rows(x: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Rows lo..hi-1 of x replaced by a straight line from row lo-1 to row hi (ends clipped)."""
    return bridge_between(x[max(lo - 1, 0)], x[min(hi, len(x) - 1)], hi - lo)


def merge_intervals(lo, hi, gap: int = 0) -> list[list[int]]:
    """Sorted, merged [start, end) intervals; intervals closer than `gap` are joined."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    out: list[list[int]] = []
    for a, b in sorted(zip(lo.tolist(), hi.tolist())):
        if b <= a:
            continue
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], int(b))
        else:
            out.append([int(a), int(b)])
    return out


def refuse_existing(*paths: str) -> None:
    for p in paths:
        if os.path.exists(p) or os.path.exists(p + '.partial'):
            raise EphysError(f'{p} (or {p}.partial) already exists; not overwriting')


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


def write_json(path: str, obj) -> None:
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_channels(spec: str) -> list[int]:
    """'1-32' or '1,2,5-8' -> [1, 2, 5, 6, 7, 8]."""
    out: list[int] = []
    for part in str(spec).split(','):
        lo, _, hi = part.strip().partition('-')
        out += list(range(int(lo), int(hi or lo) + 1))
    return out
