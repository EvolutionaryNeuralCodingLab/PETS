"""LFP: a 1 kHz cache of every channel per block, filters and re-referencing.

The cache reads each legacy Open Ephys ``.continuous`` channel record by record and places every
record at its own timestamp (missing records stay NaN), scales by the file's ``bitVolts`` to µV,
and downsamples with ``scipy.signal.resample_poly`` (polyphase FIR with its anti-alias filter).
Sample k of the cache is then ms k on the block's ms axis. Samples that fall in a missing record
are marked in ``ok``.

The cache lives with the block: ``<block>/analysis/ephys_analysis/lfp_<fs>hz.npz`` (x: [ch, n]
float32 µV, ok: [n] bool) plus a ``.json`` saying what it was built from.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .blocks import AnalysisError, Block

FS_RAW = 20000
REC = np.dtype([("ts", "<i8"), ("n", "<u2"), ("rec", "<u2"), ("x", ">i2", 1024), ("m", "u1", 10)])


def channel_file(block: Block, ch: int, record_node: Path | None = None) -> Path:
    rn = record_node or block.record_node()
    return block.one(f"*_CH{ch}.continuous", under=rn)


def read_continuous(path: Path) -> np.ndarray:
    """A legacy ``.continuous`` file -> float32 µV, index = sample - first sample, NaN in gaps."""
    with open(path, "rb") as f:
        hdr = f.read(1024).decode("latin1")
    bitvolts = float(hdr.split("bitVolts = ")[1].split(";")[0])
    r = np.memmap(path, dtype=REC, mode="r", offset=1024)
    idx = r["ts"].astype(np.int64)
    idx -= idx[0]
    out = np.full(int(idx[-1]) + 1024, np.nan, dtype=np.float32)
    for i0, x in zip(idx, r["x"]):
        out[i0:i0 + 1024] = x
    return out * np.float32(bitvolts)


def cache_path(block: Block, fs: int = 1000, cache_dir: Path | None = None) -> Path:
    return Path(cache_dir or block.cache_dir) / (f"lfp_{fs}hz.npz" if cache_dir is None
                                                  else f"lfp_{fs}hz_{block.date}_{block.block}.npz")


def build_cache(block: Block, n_channels: int = 32, fs: int = 1000, cache_dir: Path | None = None,
                log=print) -> Path:
    """Build the block's LFP cache if it is missing; returns its path. Never overwrites."""
    path = cache_path(block, fs, cache_dir)
    if path.exists():
        return path
    if FS_RAW % fs:
        raise AnalysisError(f"fs {fs} must divide {FS_RAW}")
    q = FS_RAW // fs
    rn = block.record_node()
    t0 = time.time()
    chans, ok, sources = [], None, []
    for ch in range(1, n_channels + 1):
        f = channel_file(block, ch, rn)
        sources.append({"file": str(f), "bytes": f.stat().st_size, "mtime": f.stat().st_mtime})
        x = read_continuous(f)
        bad = ~np.isfinite(x)
        x[bad] = 0.0
        y = resample_poly(x, 1, q).astype(np.float32)
        if ok is None:
            ok = np.ones(len(y), bool)
            badk = np.unique(np.nonzero(bad)[0] // q)
            ok[badk[badk < len(y)]] = False
        chans.append(y[:len(ok)])
        log(f"  {block.name} ch{ch}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(tmp, x=np.stack(chans), ok=ok)
    meta = {"block": str(block.path), "fs": fs, "n_channels": n_channels, "unit": "uV",
            "method": f"legacy .continuous placed by record timestamp; scipy.signal.resample_poly(x, 1, {q})",
            "missing_samples_marked": int((~ok).sum()), "built": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.time() - t0), "sources": sources}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    os.replace(tmp, path)
    return path


def load(block: Block, n_channels: int = 32, fs: int = 1000, cache_dir: Path | None = None):
    """(x [ch, n] float32 µV, ok [n] bool), building the cache first if needed."""
    d = np.load(build_cache(block, n_channels, fs, cache_dir))
    return d["x"], d["ok"]


def butter_filter(x: np.ndarray, band, fs: int = 1000, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth (``sosfiltfilt``) along the last axis.

    band: [lo, hi] band-pass, [None, hi] low-pass, [lo, None] high-pass, None = unfiltered.
    """
    if band is None:
        return x
    lo, hi = band
    if lo is None:
        sos = butter(order, hi, btype="low", fs=fs, output="sos")
    elif hi is None:
        sos = butter(order, lo, btype="high", fs=fs, output="sos")
    else:
        sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def common_average(x: np.ndarray, exclude_channels=()) -> np.ndarray:
    """Subtract the mean of all channels except ``exclude_channels`` (1-based)."""
    keep = [c for c in range(x.shape[0]) if c + 1 not in set(exclude_channels)]
    return x - x[keep].mean(0, keepdims=True)


def robust_sd(x: np.ndarray, ok: np.ndarray, step: int = 50) -> np.ndarray:
    """Per channel 1.4826 * MAD over the good samples (every ``step``-th sample for the MAD)."""
    med = np.median(x[:, ok], axis=1)
    return 1.4826 * np.median(np.abs(x[:, ok][:, ::step] - med[:, None]), axis=1)
