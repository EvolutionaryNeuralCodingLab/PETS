#!/usr/bin/env python3
"""Are eye-defined states visible in the LFP spectrum? (PV_210 day 3, talk 2026-12-07)

Two state definitions, each per block on a 10 Hz grid:

* saccade rate: saccade events (a concurrent pair counts once) smoothed with a Gaussian
  (sigma 1 s), events/s. quiet = rate <= the block's 30th percentile, active = rate >= its 70th,
  each held for more than 3 s.
* pupil: right-eye pupil (``major_ax``), gaps up to 0.5 s interpolated, Gaussian sigma 0.5 s,
  z-scored per block. small = <= 30th percentile, large = >= 70th, held for more than 3 s.
  The right eye is used because the left pupil is noisy on the old DLC model.

Excluded everywhere: +-10 s around strikes, LFP record gaps, and (saccade rate only) stretches
where either eye was not tracked (missing tracking would look like "no saccades").

Spectra: 2 s Hann windows, 1 s step, inside each epoch; a window is dropped when its peak |x|
exceeds 8x the block's robust sd (MAD) on that channel. Per block, the windows of each state are
averaged; the figures show the mean over the 6 blocks (blocks are the n).

Outputs: ``outputs/talk_2026_12_07/spectral/``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lfp_common as L  # noqa: E402

OUT = L.OUT / "spectral"
DT = 100              # ms grid
MIN_DUR_MS = 3000
LO_P, HI_P = 30, 70
WIN, STEP = 2000, 1000  # ms (= samples at 1 kHz)
FREQ = np.fft.rfftfreq(WIN, 1 / L.FS)
FMAX = 200
BANDS = [("δ 1-4", 1, 4), ("θ 4-8", 4, 8), ("α 8-13", 8, 13), ("β 13-30", 13, 30),
         ("γ 30-80", 30, 80), ("high γ 80-200", 80, 200)]
STATES = {
    "saccade": ("quiet", "active", "saccade rate", "#5b8db8", "#d9822b"),
    "pupil": ("small pupil", "large pupil", "pupil diameter", "#5b8db8", "#d9822b"),
}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


# ----------------------------------------------------------------------------- state traces

def _on_grid(t, v, grid, max_gap_ms):
    ok = np.isfinite(t) & np.isfinite(v)
    t, v = t[ok], v[ok]
    out = np.interp(grid, t, v)
    j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    gap = np.minimum(np.abs(grid - t[j - 1]), np.abs(t[j] - grid))
    out[gap > max_gap_ms] = np.nan
    return out


def _runs(mask: np.ndarray, min_len: int):
    """[(i0, i1)] of True runs longer than min_len grid steps (i1 exclusive)."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(a, b) for a, b in zip(s, e) if b - a > min_len]


def block_states(b: str, n_ms: int, lfp_ok: np.ndarray):
    grid = np.arange(0, n_ms, DT, dtype=float)
    valid = np.ones(grid.size, bool)
    for st in L.strikes_ms(b):
        valid &= np.abs(grid - st) > 10_000
    valid &= lfp_ok[grid.astype(int)]

    # eye tracking validity (both eyes) for the saccade rate
    tracked = np.ones(grid.size, bool)
    for side in ("left", "right"):
        t, phi = L.eye_trace(b, side, "k_phi")
        tracked &= np.isfinite(_on_grid(t, phi, grid, 100))
    tracked = gaussian_filter1d(tracked.astype(float), 2000 / DT) > 0.9

    ev = L.saccades(b)["on_ms"].to_numpy()
    counts = np.bincount((ev // DT).astype(int), minlength=grid.size)[:grid.size].astype(float)
    rate = gaussian_filter1d(counts, 1000 / DT) * (1000 / DT)
    rate[~tracked] = np.nan

    t, pup = L.eye_trace(b, "right", "major_ax")
    p = _on_grid(t, pup, grid, 500)
    good = np.isfinite(p)
    pf = np.where(good, p, 0.0)
    w = gaussian_filter1d(good.astype(float), 500 / DT)
    p = gaussian_filter1d(pf, 500 / DT) / np.maximum(w, 1e-9)
    p[~good] = np.nan
    p = (p - np.nanmean(p)) / np.nanstd(p)

    res = {"grid": grid, "valid": valid, "rate": rate, "pupil_z": p, "events": ev}
    for key, sig in (("saccade", rate), ("pupil", p)):
        use = valid & np.isfinite(sig)
        lo, hi = np.percentile(sig[use], [LO_P, HI_P])
        res[key] = {
            "thr": (lo, hi),
            "low": _runs(use & (sig <= lo), MIN_DUR_MS // DT),
            "high": _runs(use & (sig >= hi), MIN_DUR_MS // DT),
        }
    return res


# ----------------------------------------------------------------------------- spectra

def _psd_windows(x: np.ndarray, runs, mad: np.ndarray):
    """x [ch, n]; runs on the 100 ms grid -> PSD [win, ch, f] (µV²/Hz)."""
    han = np.hanning(WIN).astype(np.float32)
    scale = 1.0 / (L.FS * (han ** 2).sum())
    out = []
    for a, b in runs:
        s0, s1 = a * DT, b * DT
        for k in range(s0, s1 - WIN + 1, STEP):
            seg = x[:, k:k + WIN]
            seg = seg - seg.mean(-1, keepdims=True)
            bad = np.abs(seg).max(-1) > 8 * mad
            p = np.abs(np.fft.rfft(seg * han, axis=-1)) ** 2 * scale
            p[:, 1:-1] *= 2
            p[bad] = np.nan
            out.append(p)
    return np.array(out) if out else np.empty((0, x.shape[0], FREQ.size))


def compute(force=False):
    path = L.CACHE / "state_spectra.npz"
    if path.exists() and not force:
        d = np.load(path, allow_pickle=True)
        return d["psd"].item(), d["meta"].item()
    psd = {k: {s: [] for s in ("low", "high")} for k in STATES}
    meta = {"blocks": L.BLOCKS, "epochs": {}, "states": {}}
    for b in L.BLOCKS:
        x, ok = L.load_lfp(b)
        med = np.median(x[:, ok], axis=1)
        mad = 1.4826 * np.median(np.abs(x[:, ok][:, ::50] - med[:, None]), axis=1)
        st = block_states(b, x.shape[1], ok)
        meta["states"][b] = st
        for key in STATES:
            for s in ("low", "high"):
                w = _psd_windows(x, st[key][s], mad)
                psd[key][s].append(np.nanmean(w, axis=0))
                dur = sum(r[1] - r[0] for r in st[key][s]) * DT / 1000
                meta["epochs"][(b, key, s)] = (len(st[key][s]), dur, len(w))
        print(f"  {b}: " + ", ".join(f"{k}/{s}: {meta['epochs'][(b, k, s)][0]} epochs "
                                      f"{meta['epochs'][(b, k, s)][1]:.0f} s"
                                      for k in STATES for s in ("low", "high")), flush=True)
    for key in psd:
        for s in psd[key]:
            psd[key][s] = np.stack(psd[key][s])  # [block, ch, f]
    np.savez(path, psd=np.array(psd, dtype=object), meta=np.array(meta, dtype=object))
    return psd, meta


# ----------------------------------------------------------------------------- figures

def fig_timeline(b="016"):
    x, ok = L.load_lfp(b)
    st = block_states(b, x.shape[1], ok)
    g = st["grid"] / 60000
    fig, axs = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
    for ax, key, sig, ylab in ((axs[0], "saccade", st["rate"], "saccade rate [1/s]"),
                               (axs[1], "pupil", st["pupil_z"], "right pupil [z]")):
        lo_name, hi_name, _, clo, chi = STATES[key]
        ax.plot(g, sig, color="k", lw=0.7)
        lo, hi = st[key]["thr"]
        ax.axhline(lo, color=clo, lw=0.8, ls="--")
        ax.axhline(hi, color=chi, lw=0.8, ls="--")
        for (a, e) in st[key]["low"]:
            ax.axvspan(g[a], g[min(e, len(g) - 1)], color=clo, alpha=0.3, lw=0)
        for (a, e) in st[key]["high"]:
            ax.axvspan(g[a], g[min(e, len(g) - 1)], color=chi, alpha=0.3, lw=0)
        inval = ~st["valid"] | ~np.isfinite(sig)
        for (a, e) in _runs(inval, 0):
            ax.axvspan(g[a], g[min(e, len(g) - 1)], color="0.85", lw=0)
        ax.set_ylabel(ylab)
        ax.text(1.005, 0.75, hi_name, color=chi, transform=ax.transAxes, fontsize=10)
        ax.text(1.005, 0.2, lo_name, color=clo, transform=ax.transAxes, fontsize=10)
    axs[0].plot(st["events"] / 60000, np.full(st["events"].size, axs[0].get_ylim()[1] * 0.97),
                "|", color="0.4", ms=4)
    axs[1].set_xlabel("time in block [min]")
    axs[0].set_title(f"How the states are defined (block {b}): 30th / 70th percentile, held > 3 s; "
                     f"grey = excluded (strikes ±10 s, tracking lost)", fontsize=10)
    fig.savefig(OUT / f"states_timeline_block{b}.png")
    plt.close(fig)


def _band(p, lo, hi):
    m = (FREQ >= lo) & (FREQ < hi)
    return p[..., m].mean(-1)


def fig_psd(psd, meta, key, ch):
    lo_name, hi_name, title, clo, chi = STATES[key]
    a, b = psd[key]["low"][:, ch - 1], psd[key]["high"][:, ch - 1]  # [block, f]
    fm = (FREQ >= 1) & (FREQ <= FMAX)
    f = FREQ[fm]
    fig = plt.figure(figsize=(15, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.2], wspace=0.32)
    ax0 = fig.add_subplot(gs[0])
    for p, c, n in ((a, clo, lo_name), (b, chi, hi_name)):
        for row in p:
            ax0.loglog(f, row[fm], color=c, lw=0.5, alpha=0.35)
        ax0.loglog(f, np.exp(np.log(p[:, fm]).mean(0)), color=c, lw=2.2, label=n)
    ax0.set_xlabel("frequency [Hz]")
    ax0.set_ylabel("power [µV²/Hz]")
    ax0.legend(frameon=False)
    ax0.set_title(f"ch {ch}: spectrum per state\n(thin = blocks, thick = mean)", fontsize=10)

    ax1 = fig.add_subplot(gs[1])
    r = 10 * np.log10(b[:, fm] / a[:, fm])
    for row in r:
        ax1.semilogx(f, row, color="0.6", lw=0.6)
    m, se = r.mean(0), r.std(0, ddof=1) / np.sqrt(len(r))
    ax1.fill_between(f, m - se, m + se, color="k", alpha=0.2, lw=0)
    ax1.semilogx(f, m, color="k", lw=2)
    ax1.axhline(0, color="0.3", lw=0.7)
    ax1.set_xlabel("frequency [Hz]")
    ax1.set_ylabel(f"{hi_name} vs {lo_name} [dB]")
    ax1.set_title("difference (mean ± sem over blocks)", fontsize=10)

    ax2 = fig.add_subplot(gs[2])
    for i, (bn, f0, f1) in enumerate(BANDS):
        d = 10 * np.log10(_band(b, f0, f1) / _band(a, f0, f1))
        x = i + np.linspace(-0.12, 0.12, len(d))
        ax2.scatter(x, d, color="0.4", s=18, zorder=3)
        ax2.bar(i, d.mean(), color=chi if d.mean() > 0 else clo, alpha=0.6, width=0.6)
        p = wilcoxon(d).pvalue if len(d) >= 5 else np.nan
        ax2.text(i, 1.0, f"p={p:.2f}", ha="center", va="bottom", fontsize=8,
                 transform=ax2.get_xaxis_transform())
    ax2.axhline(0, color="0.3", lw=0.7)
    y0, y1 = ax2.get_ylim()
    ax2.set_ylim(y0, y1 + 0.08 * (y1 - y0))
    ax2.set_xticks(range(len(BANDS)), [bn for bn, _, _ in BANDS], rotation=30, fontsize=9)
    ax2.set_ylabel("dB")
    ax2.set_title(f"per band (dots = {len(a)} blocks, Wilcoxon)", fontsize=10, pad=16)
    ep = meta["epochs"]
    nlo = sum(ep[(bb, key, "low")][1] for bb in meta["blocks"]) / 60
    nhi = sum(ep[(bb, key, "high")][1] for bb in meta["blocks"]) / 60
    fig.suptitle(f"States by {title}: {lo_name} ({nlo:.1f} min) vs {hi_name} ({nhi:.1f} min), "
                 f"PV_210 day 3, {len(a)} blocks", y=1.03)
    fig.savefig(OUT / f"psd_{key}_ch{ch}.png")
    plt.close(fig)


def fig_all_channels(psd, key):
    lo_name, hi_name, title, _, _ = STATES[key]
    fm = (FREQ >= 1) & (FREQ <= FMAX)
    r = 10 * np.log10(psd[key]["high"][..., fm] / psd[key]["low"][..., fm])  # [block, ch, f]
    m = r.mean(0)
    t = m / (r.std(0, ddof=1) / np.sqrt(r.shape[0]))
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    lim = np.nanpercentile(np.abs(m), 98)
    im = axs[0].pcolormesh(FREQ[fm], np.arange(1, L.N_CH + 1), m, cmap="RdBu_r", vmin=-lim,
                           vmax=lim, shading="nearest")
    fig.colorbar(im, ax=axs[0], label=f"{hi_name} vs {lo_name} [dB]")
    im = axs[1].pcolormesh(FREQ[fm], np.arange(1, L.N_CH + 1), t, cmap="RdBu_r", vmin=-6, vmax=6,
                           shading="nearest")
    fig.colorbar(im, ax=axs[1], label="mean / sem over blocks")
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel("frequency [Hz]")
    axs[0].set_ylabel("Open Ephys channel")
    axs[0].set_title("difference, mean over blocks", fontsize=10)
    axs[1].set_title("consistency over blocks (|t| > 2.6 ≈ p < .05, 5 df)", fontsize=10)
    fig.suptitle(f"All channels, states by {title}", y=1.0)
    fig.savefig(OUT / f"psd_{key}_all_channels.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch", type=int, nargs="+", default=[18])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    psd, meta = compute(args.force)
    fig_timeline()
    for key in STATES:
        for ch in args.ch:
            fig_psd(psd, meta, key, ch)
        fig_all_channels(psd, key)
    rows = [{"block": b, "state_def": k, "state": s, "epochs": v[0], "seconds": round(v[1]),
             "windows": v[2]} for (b, k, s), v in meta["epochs"].items()]
    pd.DataFrame(rows).to_csv(OUT / "epochs_summary.csv", index=False)
    bands = []
    for key in STATES:
        for ch in args.ch:
            for bn, f0, f1 in BANDS:
                d = 10 * np.log10(_band(psd[key]["high"][:, ch - 1], f0, f1)
                                  / _band(psd[key]["low"][:, ch - 1], f0, f1))
                bands.append({"state": key, "ch": ch, "band": bn, "mean_db": round(d.mean(), 2),
                              "min_db": round(d.min(), 2), "max_db": round(d.max(), 2),
                              "p": round(wilcoxon(d).pvalue, 3),
                              **{f"block_{b}": round(v, 2) for b, v in zip(L.BLOCKS, d)}})
    pd.DataFrame(bands).to_csv(OUT / "bands.csv", index=False)


if __name__ == "__main__":
    main()
