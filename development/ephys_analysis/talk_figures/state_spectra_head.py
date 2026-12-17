#!/usr/bin/env python3
"""Head-movement control for the eye-state spectra (PV_210 day 3, talk 2026-12-07).

Head angular speed |gyro| from the head IMU (row k = arena frame k; see ``lfp_common.head_gyro``).
The head is still most of the time (median 0.2-0.6 deg/s), with bursts of movement.

Same states and 0.5 s windows as ``state_spectra_clean.py``. Window sets:

* clean:        no saccade within 300 ms (as before)
* clean+still:  also head speed < STILL deg/s everywhere from 300 ms before to 300 ms after
                the window (windows outside the IMU's coverage are dropped; block 019's IMU covers
                only its first half)

Reference: what head movement does to the spectrum, whole block (strikes +-10 s excluded): windows
with the head moving (peak > MOVING deg/s inside the window, saccades allowed: head movements
almost never come without one) vs saccade-free windows with the head still.

``--ref car`` re-references every channel to the common average (mean of all channels except
7, 8 and 25) before anything else; outputs then go to ``head_check_car/``.

Outputs: ``outputs/talk_2026_12_07/spectral/head_check/``.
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
from scipy.ndimage import maximum_filter1d  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lfp_common as L  # noqa: E402
import state_spectra as S  # noqa: E402
from state_spectra_clean import BANDS, FREQ, MARGIN, STEP, WIN  # noqa: E402

OUT = S.OUT / "head_check"
REF = "raw"
CAR_EXCLUDE = (7, 8, 25)  # channels with onset-locked artifacts; left out of the common average
STILL = 5.0     # deg/s
MOVING = 20.0   # deg/s
SETS = ("clean", "still")
LBL = {"clean": f"no saccade within {MARGIN} ms",
       "still": f"... and head still (< {STILL:g}°/s)"}
COL = {"clean": "0.55", "still": "k"}


def _head_ms(b: str, n: int):
    """Per-ms head speed (nan where the IMU has no data)."""
    t, g = L.head_gyro(b)
    out = np.full(n, np.nan, np.float32)
    k = np.clip(np.round(t).astype(int), 0, n - 1)
    # each IMU row stands for its ~16.7 ms frame: fill forward up to the next row
    edges = np.r_[k, min(n, k[-1] + 17)]
    for i in range(len(k)):
        out[edges[i]:edges[i + 1]] = g[i]
    return out


def compute(force=False):
    path = L.CACHE / ("state_spectra_head.npz" if REF == "raw" else f"state_spectra_head_{REF}.npz")
    if path.exists() and not force:
        d = np.load(path, allow_pickle=True)
        return d["psd"].item(), d["counts"].item(), d["ref"].item()
    psd = {k: {s: {v: [] for v in SETS} for s in ("low", "high")} for k in S.STATES}
    ref = {"still": [], "moving": []}
    counts = {}
    han = np.hanning(WIN).astype(np.float32)
    scale = 1.0 / (L.FS * (han ** 2).sum())
    for b in L.BLOCKS:
        x, ok = L.load_lfp(b)
        if REF == "car":
            keep = [c - 1 for c in range(1, L.N_CH + 1) if c not in CAR_EXCLUDE]
            x = x - x[keep].mean(0, keepdims=True)
        n = x.shape[1]
        med = np.median(x[:, ok], axis=1)
        mad = 1.4826 * np.median(np.abs(x[:, ok][:, ::50] - med[:, None]), axis=1)
        st = S.block_states(b, n, ok)
        busy = np.zeros(n, bool)
        for on, off in L.saccades(b)[["on_ms", "off_ms"]].to_numpy():
            busy[int(on):int(np.ceil(off)) + 1] = True
        head = _head_ms(b, n)
        size = WIN + 2 * MARGIN  # fwd[i] = max(head[i : i + size]); hmax[k] covers k-MARGIN..k+WIN+MARGIN
        fwd = maximum_filter1d(np.nan_to_num(head, nan=np.inf), size, origin=-(size // 2),
                               mode="nearest")
        hmax = np.r_[np.full(MARGIN, np.inf), fwd[:-MARGIN]]

        def psd_at(k):
            seg = x[:, k:k + WIN]
            seg = seg - seg.mean(-1, keepdims=True)
            p = np.abs(np.fft.rfft(seg * han, axis=-1)) ** 2 * scale
            p[:, 1:-1] *= 2
            p[np.abs(seg).max(-1) > 8 * mad] = np.nan
            return p

        mean = lambda acc: np.nanmean(acc, 0) if acc else np.full((L.N_CH, FREQ.size), np.nan)
        for key in S.STATES:
            for s in ("low", "high"):
                acc = {v: [] for v in SETS}
                head_in = []
                for a, e in st[key][s]:
                    for k in range(a * S.DT, e * S.DT - WIN + 1, STEP):
                        h = head[k:k + WIN]
                        if np.isfinite(h).all():
                            head_in.append(h.max())
                        if busy[max(0, k - MARGIN):k + WIN + MARGIN].any():
                            continue
                        p = psd_at(k)
                        acc["clean"].append(p)
                        if hmax[k] < STILL:
                            acc["still"].append(p)
                for v in SETS:
                    psd[key][s][v].append(mean(acc[v]))
                head_in = np.asarray(head_in)
                counts[(b, key, s)] = (len(acc["clean"]), len(acc["still"]),
                                       float(np.mean(head_in > MOVING)) if head_in.size else np.nan,
                                       float(np.median(head_in)) if head_in.size else np.nan)
        # reference: head moving vs still, saccade-free, whole block
        acc = {"still": [], "moving": []}
        for k in range(0, n - WIN, STEP):
            if not st["valid"][min(k // S.DT, st["valid"].size - 1)] or not ok[k:k + WIN].all():
                continue
            h = head[k:k + WIN]
            if not np.isfinite(h).all():
                continue
            if h.max() > MOVING:
                acc["moving"].append(psd_at(k))
            elif hmax[k] < STILL and not busy[max(0, k - MARGIN):k + WIN + MARGIN].any():
                acc["still"].append(psd_at(k))
        for v in acc:
            ref[v].append(mean(acc[v]))
        counts[(b, "ref")] = (len(acc["still"]), len(acc["moving"]))
        print(f"  {b}: " + ", ".join(
            f"{k}/{s} still {counts[(b, k, s)][1]}/{counts[(b, k, s)][0]}, "
            f"moving {100 * counts[(b, k, s)][2]:.0f}%"
            for k in S.STATES for s in ("low", "high")) +
            f"; ref still {counts[(b, 'ref')][0]}, moving {counts[(b, 'ref')][1]}", flush=True)
    for k in psd:
        for s in psd[k]:
            for v in psd[k][s]:
                psd[k][s][v] = np.stack(psd[k][s][v])
    ref = {v: np.stack(a) for v, a in ref.items()}
    np.savez(path, psd=np.array(psd, dtype=object), counts=np.array(counts, dtype=object),
             ref=np.array(ref, dtype=object))
    return psd, counts, ref


def _band(p, lo, hi):
    m = (FREQ >= lo) & (FREQ < hi)
    return p[..., m].mean(-1)


def _db(hi, lo):
    return 10 * np.log10(hi / lo)


def fig_check(psd, counts, ref, key, ch):
    lo_name, hi_name, title, clo, chi = S.STATES[key]
    fm = (FREQ >= 4) & (FREQ <= S.FMAX)
    f = FREQ[fm]
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1.2, 0.8]})
    for v in SETS:
        r = _db(psd[key]["high"][v][:, ch - 1, fm], psd[key]["low"][v][:, ch - 1, fm])
        m, se = r.mean(0), r.std(0, ddof=1) / np.sqrt(len(r))
        axs[0].fill_between(f, m - se, m + se, color=COL[v], alpha=0.2, lw=0)
        axs[0].semilogx(f, m, color=COL[v], lw=2, label=LBL[v])
    r = _db(ref["moving"][:, ch - 1, fm], ref["still"][:, ch - 1, fm])
    axs[0].semilogx(f, r.mean(0), color="#7b3294", lw=1.4, ls="--",
                    label="reference: head moving vs still")
    axs[0].axhline(0, color="0.3", lw=0.7)
    axs[0].set_xlabel("frequency [Hz]")
    axs[0].set_ylabel(f"{hi_name} vs {lo_name} [dB]")
    axs[0].legend(frameon=False, fontsize=8)
    axs[0].set_title(f"ch {ch}, mean ± sem over blocks (0.5 s windows)", fontsize=10)

    ax = axs[1]
    for i, (bn, f0, f1) in enumerate(BANDS):
        for j, v in enumerate(SETS):
            d = _db(_band(psd[key]["high"][v][:, ch - 1], f0, f1),
                    _band(psd[key]["low"][v][:, ch - 1], f0, f1))
            xpos = i + (j - 0.5) * 0.36
            ax.bar(xpos, d.mean(), width=0.34, color=COL[v], alpha=0.5 if v == "clean" else 0.85,
                   label=LBL[v] if i == 0 else None)
            ax.scatter(xpos + np.linspace(-0.08, 0.08, len(d)), d, s=12, color="0.15", zorder=3)
            ax.text(xpos, 1.0, f"{wilcoxon(d).pvalue:.2f}", ha="center", va="bottom", fontsize=7,
                    transform=ax.get_xaxis_transform())
    ax.axhline(0, color="0.3", lw=0.7)
    ax.set_xticks(range(len(BANDS)), [b for b, _, _ in BANDS], rotation=20, fontsize=9)
    ax.set_ylabel("dB")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("per band (dots = blocks; numbers = Wilcoxon p)", fontsize=10, pad=14)

    ax = axs[2]
    for j, (s, name, c) in enumerate((("low", lo_name, clo), ("high", hi_name, chi))):
        v = np.array([100 * counts[(b, key, s)][2] for b in L.BLOCKS])
        ax.bar(j, np.nanmean(v), color=c, alpha=0.7, width=0.6)
        ax.scatter(j + np.linspace(-0.1, 0.1, len(v)), v, s=14, color="0.15", zorder=3)
        ax.text(j, 1.0, name, ha="center", va="bottom", fontsize=9,
                transform=ax.get_xaxis_transform())
    ax.set_xticks([0, 1], [lo_name, hi_name])
    ax.set_ylabel(f"% of windows with head > {MOVING:g}°/s")
    ax.set_title("head movement in each state", fontsize=10, pad=14)
    n = {s: [sum(counts[(b, key, s)][i] for b in L.BLOCKS) for i in (0, 1)] for s in ("low", "high")}
    fig.suptitle(f"{'Common-average reference. ' if REF == 'car' else ''}Head-movement check, states by {title}: still windows kept "
                 f"{lo_name} {n['low'][1]}/{n['low'][0]}, {hi_name} {n['high'][1]}/{n['high'][0]}",
                 y=1.04)
    fig.savefig(OUT / f"head_{key}_ch{ch}.png")
    plt.close(fig)


def fig_channels(psd, ref, key):
    lo_name, hi_name, title, _, _ = S.STATES[key]
    fm = (FREQ >= 4) & (FREQ <= S.FMAX)
    mats = [("no saccade", _db(psd[key]["high"]["clean"][..., fm], psd[key]["low"]["clean"][..., fm])),
            ("no saccade, head still", _db(psd[key]["high"]["still"][..., fm],
                                           psd[key]["low"]["still"][..., fm])),
            ("reference: head moving vs still", _db(ref["moving"][..., fm], ref["still"][..., fm]))]
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    lim = np.nanpercentile(np.abs(np.nanmean(mats[0][1], 0)), 98)
    for ax, (name, r) in zip(axs, mats):
        im = ax.pcolormesh(FREQ[fm], np.arange(1, L.N_CH + 1), np.nanmean(r, 0), cmap="RdBu_r",
                           vmin=-lim, vmax=lim, shading="nearest")
        ax.set_xscale("log")
        ax.set_xlabel("frequency [Hz]")
        ax.set_title(name, fontsize=10)
    axs[0].set_ylabel("Open Ephys channel")
    fig.colorbar(im, ax=axs, label="dB, mean over blocks")
    fig.suptitle(f"{'Common-average reference. ' if REF == 'car' else ''}All channels: {hi_name} vs {lo_name} (states by {title}), and head movement alone",
                 y=1.0)
    fig.savefig(OUT / f"head_{key}_all_channels.png")
    plt.close(fig)


def main():
    global OUT, REF
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", choices=["raw", "car"], default="raw",
                    help="car = subtract the mean of all channels except 7, 8, 25 (common average)")
    ap.add_argument("--force", action="store_true", help="recompute instead of using the cache")
    args = ap.parse_args()
    REF = args.ref
    if REF != "raw":
        OUT = S.OUT / f"head_check_{REF}"
    OUT.mkdir(parents=True, exist_ok=True)
    psd, counts, ref = compute(args.force)
    for key in S.STATES:
        for ch in (17, 18):
            fig_check(psd, counts, ref, key, ch)
        fig_channels(psd, ref, key)
    rows = []
    for key in S.STATES:
        for v in SETS:
            for bn, f0, f1 in BANDS:
                d = _db(_band(psd[key]["high"][v][:, 16], f0, f1), _band(psd[key]["low"][v][:, 16], f0, f1))
                rows.append({"state": key, "windows": v, "band": bn, "mean_db": round(d.mean(), 2),
                             "min_db": round(d.min(), 2), "max_db": round(d.max(), 2),
                             "p": round(wilcoxon(d).pvalue, 3)})
    for bn, f0, f1 in BANDS:
        d = _db(_band(ref["moving"][:, 16], f0, f1), _band(ref["still"][:, 16], f0, f1))
        d = d[np.isfinite(d)]
        rows.append({"state": "head_ref", "windows": "moving_vs_still", "band": bn,
                     "mean_db": round(d.mean(), 2), "min_db": round(d.min(), 2),
                     "max_db": round(d.max(), 2), "p": round(wilcoxon(d).pvalue, 3)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "bands_ch17.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
