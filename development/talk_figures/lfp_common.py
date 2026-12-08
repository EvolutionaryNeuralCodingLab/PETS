"""Shared loaders for the 2026-12-07 talk LFP figures (PV_210 day 3).

The LFP is cached once per block as all 32 channels at 1 kHz (FIR anti-alias, scipy
``resample_poly``), so sample k is ms k on the block's ``ms_axis`` (OE sample / 20).
Gaps in the Open Ephys records are kept as a boolean mask.

Read-only on the blocks. The cache goes to ``outputs/talk_2026_12_07/cache/`` (gitignored).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

REPO = Path(__file__).resolve().parents[2]
DAY3 = Path("/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03")
BLOCKS = ["013", "015", "016", "017", "018", "019"]  # day 3 with sync and saccade tables
CACHE = REPO / "outputs/talk_2026_12_07/cache"
OUT = REPO / "outputs/talk_2026_12_07"
FS_RAW = 20000
FS = 1000
N_CH = 32

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "src"))


def _raw_channel(block: Path, ch: int) -> np.ndarray:
    f = next((block / "oe_files").glob(f"*/Record Node */*_CH{ch}.continuous"))
    rec = np.dtype([("ts", "<i8"), ("n", "<u2"), ("rec", "<u2"), ("x", ">i2", 1024), ("m", "u1", 10)])
    hdr = f.open("rb").read(1024).decode("latin1")
    bitvolts = float(hdr.split("bitVolts = ")[1].split(";")[0])
    r = np.memmap(f, dtype=rec, mode="r", offset=1024)
    idx = r["ts"].astype(np.int64)
    idx -= idx[0]
    out = np.full(int(idx[-1]) + 1024, np.nan, dtype=np.float32)
    for i0, x in zip(idx, r["x"]):
        out[i0:i0 + 1024] = x
    return out * np.float32(bitvolts)


def build_cache(block_id: str) -> Path:
    """All channels at 1 kHz -> ``cache/lfp1k_<block>.npz`` (x: [32, n] float32, ok: [n] bool)."""
    path = CACHE / f"lfp1k_{block_id}.npz"
    if path.exists():
        return path
    CACHE.mkdir(parents=True, exist_ok=True)
    block = DAY3 / f"block_{block_id}"
    chans, ok = [], None
    for ch in range(1, N_CH + 1):
        x = _raw_channel(block, ch)
        bad = ~np.isfinite(x)
        x[bad] = 0.0
        y = resample_poly(x, 1, FS_RAW // FS).astype(np.float32)
        if ok is None:
            n = len(y)
            ok = np.ones(n, bool)
            badk = np.unique(np.nonzero(bad)[0] // (FS_RAW // FS))
            ok[badk[badk < n]] = False
        chans.append(y[:len(ok)])
        print(f"  {block_id} ch{ch}", flush=True)
    np.savez(path, x=np.stack(chans), ok=ok)
    return path


def load_lfp(block_id: str):
    d = np.load(build_cache(block_id))
    return d["x"], d["ok"]


def saccades(block_id: str) -> pd.DataFrame:
    """Saccade events (bad detections dropped), one row per *event*.

    concurrent pairs (same ``Main``) become one row: onset = earlier eye, size = mean of both eyes.
    group: 'concurrent', 'mono_L', 'mono_R'. size = ``magnitude_raw_angular`` [deg].
    """
    s = pd.read_csv(DAY3 / f"block_{block_id}/analysis/saccades/saccade_events.csv")
    s = s[~s["bad_detections"].astype(bool)]
    c = s[s["concurrency"] == "concurrent"]
    c = c.groupby("Main").agg(on_ms=("saccade_on_ms", "min"), off_ms=("saccade_off_ms", "max"),
                              size=("magnitude_raw_angular", "mean"), n=("eye", "size"))
    c = c[c["n"] == 2].assign(group="concurrent")
    m = s[s["concurrency"] == "monocular"]
    m = pd.DataFrame({"on_ms": m["saccade_on_ms"], "off_ms": m["saccade_off_ms"],
                      "size": m["magnitude_raw_angular"], "group": "mono_" + m["eye"]})
    out = pd.concat([c[["on_ms", "off_ms", "size", "group"]], m], ignore_index=True)
    return out.sort_values("on_ms").reset_index(drop=True).assign(block=block_id)


def eye_trace(block_id: str, side: str, col: str) -> tuple[np.ndarray, np.ndarray]:
    from eye_tracking_system_tools.analysis.eye_trace_io import resolve_eye_csv
    p = resolve_eye_csv(DAY3 / f"block_{block_id}/analysis", side).path
    d = pd.read_csv(p, usecols=["ms_axis", col])
    d = d[np.isfinite(d["ms_axis"])]
    return d["ms_axis"].to_numpy(float), d[col].to_numpy(float)


def strikes_ms(block_id: str) -> np.ndarray:
    from event_clips import load_block_events
    ev = load_block_events(DAY3 / f"block_{block_id}", camera="top")
    ev = ev[np.isfinite(ev["ms"]) & ev["kind"].str.startswith("strike")]
    return ev["ms"].to_numpy(float)


if __name__ == "__main__":
    for b in sys.argv[1:] or BLOCKS:
        print(build_cache(b), flush=True)


def head_gyro(block_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Head angular speed |gyro| [deg/s] on the block ms axis.

    The head IMU writes one row per arena TTL, so row k = arena frame k (its unix clock is
    20-30 s off the arena PC and is not used). Arena frame -> ms through ``final_sync_df``.
    Block 019's IMU file covers only about the first half of the block.
    """
    f = next((DAY3 / f"block_{block_id}/imu").glob("Recording_*.csv"))
    g = pd.read_csv(f, usecols=["Gyro Vec"])["Gyro Vec"].str.strip("()").str.split(",", expand=True)
    gyro = np.sqrt((g.astype(float).to_numpy() ** 2).sum(1))
    s = pd.read_csv(DAY3 / f"block_{block_id}/analysis/final_sync_df.csv",
                    usecols=["Arena_frame", "ms_axis"]).dropna()
    s = s[s["Arena_frame"] >= 0].groupby("Arena_frame")["ms_axis"].first()
    frames = np.arange(len(gyro))
    ok = np.isin(frames, s.index.to_numpy())
    return s.loc[frames[ok]].to_numpy(float), gyro[ok]
