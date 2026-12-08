"""Eye-defined states and the LFP spectrum inside them.

States, per block on a ``dt_ms`` grid:

* ``saccade``: saccade events (a concurrent pair counts once) binned and smoothed with a Gaussian
  (``rate_sigma_ms``), events/s; NaN where both eyes weren't tracked (the smoothed fraction of
  grid points with both eyes' ``k_phi`` within 100 ms of a sample, sigma ``tracked_sigma_ms``,
  must exceed ``tracked_min``).
* ``pupil``: one eye's ``major_ax``, gaps up to ``pupil_max_gap_ms`` bridged, Gaussian
  ``pupil_sigma_ms`` (normalised over valid points), z-scored over the block.

low / high = signal <= the block's ``low_pct`` / >= its ``high_pct`` percentile, held for more
than ``min_dur_ms``. Excluded everywhere: ``strike_exclusion_ms`` around each strike and LFP gaps.

Spectra: Hann windows of ``win_ms`` every ``step_ms`` inside the epochs, mean removed, one-sided
PSD in µV²/Hz; a window is NaN on a channel whose |x| exceeds ``reject_x_sd`` x that channel's
robust sd. Per block and state, the mean over windows (NaN-aware). Window sets:

* ``all``: every window;
* ``clean``: no saccade (onset..offset) within ``margin_ms`` of the window;
* ``still``: clean, and head speed < ``still_dps`` from ``margin_ms`` before to after the window
  (windows outside the IMU's coverage are dropped).

Head reference, whole block: windows with head speed peaking above ``moving_dps`` vs clean, still
windows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

BANDS = (("δ 1-4", 1, 4), ("θ 4-8", 4, 8), ("α 8-13", 8, 13), ("β 13-30", 13, 30),
         ("γ 30-80", 30, 80), ("high γ 80-200", 80, 200))


@dataclass
class StateParams:
    dt_ms: int = 100
    rate_sigma_ms: float = 1000
    tracked_sigma_ms: float = 2000
    tracked_min: float = 0.9
    pupil_eye: str = "right"
    pupil_col: str = "major_ax"
    pupil_max_gap_ms: float = 500
    pupil_sigma_ms: float = 500
    low_pct: float = 30
    high_pct: float = 70
    min_dur_ms: int = 3000
    strike_exclusion_ms: float = 10_000


@dataclass
class SpectrumParams:
    fs: int = 1000
    win_ms: int = 2000
    step_ms: int = 1000
    reject_x_sd: float = 8.0
    margin_ms: int = 300
    still_dps: float = 5.0
    moving_dps: float = 20.0
    bands: tuple = field(default_factory=lambda: BANDS)


def on_grid(t, v, grid, max_gap_ms):
    ok = np.isfinite(t) & np.isfinite(v)
    t, v = t[ok], v[ok]
    out = np.interp(grid, t, v)
    j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    gap = np.minimum(np.abs(grid - t[j - 1]), np.abs(t[j] - grid))
    out[gap > max_gap_ms] = np.nan
    return out


def runs(mask: np.ndarray, min_len: int):
    """[(i0, i1)] of True runs longer than ``min_len`` grid steps (i1 exclusive)."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(a, b) for a, b in zip(s, e) if b - a > min_len]


def block_states(n_ms: int, lfp_ok: np.ndarray, sacc_on_ms: np.ndarray, strikes: np.ndarray,
                 eye_k_phi: dict, pupil: tuple, p: StateParams = StateParams()) -> dict:
    """eye_k_phi: {side: (t_ms, k_phi)} for both eyes; pupil: (t_ms, value) of the pupil eye."""
    dt = p.dt_ms
    grid = np.arange(0, n_ms, dt, dtype=float)
    valid = np.ones(grid.size, bool)
    for st in strikes:
        valid &= np.abs(grid - st) > p.strike_exclusion_ms
    valid &= lfp_ok[grid.astype(int)]

    tracked = np.ones(grid.size, bool)
    for side in ("left", "right"):
        t, phi = eye_k_phi[side]
        tracked &= np.isfinite(on_grid(t, phi, grid, 100))
    tracked = gaussian_filter1d(tracked.astype(float), p.tracked_sigma_ms / dt) > p.tracked_min

    ev = np.asarray(sacc_on_ms, float)
    counts = np.bincount((ev // dt).astype(int), minlength=grid.size)[:grid.size].astype(float)
    rate = gaussian_filter1d(counts, p.rate_sigma_ms / dt) * (1000 / dt)
    rate[~tracked] = np.nan

    t, pup = pupil
    pz = on_grid(t, pup, grid, p.pupil_max_gap_ms)
    good = np.isfinite(pz)
    pf = np.where(good, pz, 0.0)
    w = gaussian_filter1d(good.astype(float), p.pupil_sigma_ms / dt)
    pz = gaussian_filter1d(pf, p.pupil_sigma_ms / dt) / np.maximum(w, 1e-9)
    pz[~good] = np.nan
    pz = (pz - np.nanmean(pz)) / np.nanstd(pz)

    res = {"grid": grid, "valid": valid, "rate": rate, "pupil_z": pz, "events": ev}
    for key, sig in (("saccade", rate), ("pupil", pz)):
        use = valid & np.isfinite(sig)
        lo, hi = np.percentile(sig[use], [p.low_pct, p.high_pct])
        res[key] = {"thr": (lo, hi),
                    "low": runs(use & (sig <= lo), p.min_dur_ms // dt),
                    "high": runs(use & (sig >= hi), p.min_dur_ms // dt)}
    return res


def freqs(win_ms: int, fs: int = 1000) -> np.ndarray:
    return np.fft.rfftfreq(win_ms, 1 / fs)


def _psd(x, k, win, han, scale, lim):
    seg = x[:, k:k + win]
    seg = seg - seg.mean(-1, keepdims=True)
    p = np.abs(np.fft.rfft(seg * han, axis=-1)) ** 2 * scale
    p[:, 1:-1] *= 2
    p[np.abs(seg).max(-1) > lim] = np.nan
    return p


def busy_mask(n: int, on_off_ms) -> np.ndarray:
    busy = np.zeros(n, bool)
    for on, off in on_off_ms:
        busy[int(on):int(np.ceil(off)) + 1] = True
    return busy


def head_window_max(head_ms: np.ndarray, win: int, margin: int) -> np.ndarray:
    """hmax[k] = max head speed over [k - margin, k + win + margin) (inf where any is missing)."""
    size = win + 2 * margin
    fwd = maximum_filter1d(np.nan_to_num(head_ms, nan=np.inf), size, origin=-(size // 2), mode="nearest")
    return np.r_[np.full(margin, np.inf), fwd[:-margin]]


def window_spectra(x, state_runs, dt_ms, sd, sp: SpectrumParams, sets=("all",), busy=None,
                   hmax=None, head=None):
    """Mean PSD per window set over the windows inside ``state_runs`` (grid-step runs).

    sets: any of ``all``, ``clean`` (needs ``busy``), ``still`` (needs ``busy`` and ``hmax``).
    Returns ({set: [ch, f]}, {set: n_windows}, fraction of windows with the head moving,
    median of the windows' peak head speed); the last two are NaN without ``head``.
    """
    win, step = sp.win_ms, sp.step_ms
    han = np.hanning(win).astype(np.float32)
    scale = 1.0 / (sp.fs * (han ** 2).sum())
    lim = sp.reject_x_sd * sd
    acc = {s: [] for s in sets}
    head_in = []
    for a, b in state_runs:
        for k in range(a * dt_ms, b * dt_ms - win + 1, step):
            if head is not None:
                h = head[k:k + win]
                if np.isfinite(h).all():
                    head_in.append(h.max())
            p = None
            if "all" in sets:
                p = _psd(x, k, win, han, scale, lim)
                acc["all"].append(p)
            if "clean" in sets or "still" in sets:
                if busy[max(0, k - sp.margin_ms):k + win + sp.margin_ms].any():
                    continue
                p = p if p is not None else _psd(x, k, win, han, scale, lim)
                if "clean" in sets:
                    acc["clean"].append(p)
                if "still" in sets and hmax[k] < sp.still_dps:
                    acc["still"].append(p)
    nf = win // 2 + 1
    mean = lambda v: np.nanmean(v, 0) if v else np.full((x.shape[0], nf), np.nan)
    head_in = np.asarray(head_in)
    return ({s: mean(acc[s]) for s in sets}, {s: len(acc[s]) for s in sets},
            float(np.mean(head_in > sp.moving_dps)) if head_in.size else np.nan,
            float(np.median(head_in)) if head_in.size else np.nan)


def head_reference(x, ok, valid_grid, dt_ms, sd, head, hmax, busy, sp: SpectrumParams):
    """Whole-block PSDs: head moving (peak > moving_dps) vs clean & still windows."""
    win, step = sp.win_ms, sp.step_ms
    han = np.hanning(win).astype(np.float32)
    scale = 1.0 / (sp.fs * (han ** 2).sum())
    lim = sp.reject_x_sd * sd
    acc = {"still": [], "moving": []}
    n = x.shape[1]
    for k in range(0, n - win, step):
        if not valid_grid[min(k // dt_ms, valid_grid.size - 1)] or not ok[k:k + win].all():
            continue
        h = head[k:k + win]
        if not np.isfinite(h).all():
            continue
        if h.max() > sp.moving_dps:
            acc["moving"].append(_psd(x, k, win, han, scale, lim))
        elif hmax[k] < sp.still_dps and not busy[max(0, k - sp.margin_ms):k + win + sp.margin_ms].any():
            acc["still"].append(_psd(x, k, win, han, scale, lim))
    nf = win // 2 + 1
    return ({v: (np.nanmean(a, 0) if a else np.full((x.shape[0], nf), np.nan)) for v, a in acc.items()},
            {v: len(a) for v, a in acc.items()})


def band_mean(p: np.ndarray, f: np.ndarray, lo: float, hi: float) -> np.ndarray:
    m = (f >= lo) & (f < hi)
    return p[..., m].mean(-1)


def band_table(hi_psd, lo_psd, f, bands, blocks, extra: dict) -> list[dict]:
    """Per band: 10 log10(high/low) per block (rows = blocks), mean, min, max, Wilcoxon p."""
    from scipy.stats import wilcoxon
    rows = []
    for bn, f0, f1 in bands:
        d = 10 * np.log10(band_mean(hi_psd, f, f0, f1) / band_mean(lo_psd, f, f0, f1))
        p = wilcoxon(d).pvalue if len(d) >= 5 and np.all(np.isfinite(d)) else np.nan
        rows.append({**extra, "band": bn, "mean_db": round(float(d.mean()), 2),
                     "min_db": round(float(d.min()), 2), "max_db": round(float(d.max()), 2),
                     "p": round(float(p), 3), **{f"block_{b}": round(float(v), 2) for b, v in zip(blocks, d)}})
    return rows


def epochs_table(states: dict, dt_ms: int) -> pd.DataFrame:
    rows = []
    for b, st in states.items():
        for key in ("saccade", "pupil"):
            for s in ("low", "high"):
                r = st[key][s]
                rows.append({"block": b, "state_def": key, "state": s, "epochs": len(r),
                             "seconds": round(sum(e - a for a, e in r) * dt_ms / 1000)})
    return pd.DataFrame(rows)
