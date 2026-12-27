#!/usr/bin/env python3
"""Artifact check for ``state_spectra.py``: does the state difference survive without saccades?

Same states as ``state_spectra.py`` (saccade rate, pupil; 30th/70th percentile held > 3 s). Inside
each state epoch the LFP is cut into 0.5 s Hann windows (0.25 s step; 2 Hz resolution, so delta is
not resolved). Each window is used twice:

* all:   every window (the 0.5 s version of the original analysis)
* clean: only windows with no saccade (onset to offset, either eye) within 300 ms of the window

If the active-vs-quiet difference is a saccade-locked artifact or the saccade-evoked response,
it should shrink or vanish in the clean windows. Blocks are the n.

Outputs: ``outputs/talk_2026_12_07/spectral/artifact_check/``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lfp_common as L  # noqa: E402
import state_spectra as S  # noqa: E402

OUT = S.OUT / "artifact_check"
WIN, STEP, MARGIN = 500, 250, 300
FREQ = np.fft.rfftfreq(WIN, 1 / L.FS)
BANDS = [("θ 4-8", 4, 8), ("α 8-13", 8, 13), ("β 13-30", 13, 30), ("γ 30-80", 30, 80),
         ("high γ 80-200", 80, 200)]


def windows(x, runs, mad, busy):
    """-> psd_all, psd_clean [ch, f] (nan if none), n_all, n_clean."""
    han = np.hanning(WIN).astype(np.float32)
    scale = 1.0 / (L.FS * (han ** 2).sum())
    acc_a, acc_c = [], []
    for a, b in runs:
        for k in range(a * S.DT, b * S.DT - WIN + 1, STEP):
            seg = x[:, k:k + WIN]
            seg = seg - seg.mean(-1, keepdims=True)
            p = np.abs(np.fft.rfft(seg * han, axis=-1)) ** 2 * scale
            p[:, 1:-1] *= 2
            p[np.abs(seg).max(-1) > 8 * mad] = np.nan
            acc_a.append(p)
            if not busy[max(0, k - MARGIN):k + WIN + MARGIN].any():
                acc_c.append(p)
    f = lambda acc: np.nanmean(acc, 0) if acc else np.full((x.shape[0], FREQ.size), np.nan)
    return f(acc_a), f(acc_c), len(acc_a), len(acc_c)


def compute():
    path = L.CACHE / "state_spectra_clean.npz"
    if path.exists():
        d = np.load(path, allow_pickle=True)
        return d["psd"].item(), d["counts"].item()
    psd = {k: {s: {v: [] for v in ("all", "clean")} for s in ("low", "high")} for k in S.STATES}
    counts = {}
    for b in L.BLOCKS:
        x, ok = L.load_lfp(b)
        med = np.median(x[:, ok], axis=1)
        mad = 1.4826 * np.median(np.abs(x[:, ok][:, ::50] - med[:, None]), axis=1)
        st = S.block_states(b, x.shape[1], ok)
        busy = np.zeros(x.shape[1], bool)
        for on, off in L.saccades(b)[["on_ms", "off_ms"]].to_numpy():
            busy[int(on):int(np.ceil(off)) + 1] = True
        for key in S.STATES:
            for s in ("low", "high"):
                pa, pc, na, nc = windows(x, st[key][s], mad, busy)
                psd[key][s]["all"].append(pa)
                psd[key][s]["clean"].append(pc)
                counts[(b, key, s)] = (na, nc)
        print(f"  {b}: " + ", ".join(f"{k}/{s} {counts[(b, k, s)][1]}/{counts[(b, k, s)][0]}"
                                      for k in S.STATES for s in ("low", "high")), flush=True)
    for k in psd:
        for s in psd[k]:
            for v in psd[k][s]:
                psd[k][s][v] = np.stack(psd[k][s][v])
    np.savez(path, psd=np.array(psd, dtype=object), counts=np.array(counts, dtype=object))
    return psd, counts


def _band(p, lo, hi):
    m = (FREQ >= lo) & (FREQ < hi)
    return p[..., m].mean(-1)


def fig_check(psd, counts, key, ch):
    lo_name, hi_name, title, clo, chi = S.STATES[key]
    fm = (FREQ >= 4) & (FREQ <= S.FMAX)
    f = FREQ[fm]
    cols = {"all": "0.55", "clean": "k"}
    lbl = {"all": "all windows", "clean": f"no saccade within {MARGIN} ms"}
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    for v in ("all", "clean"):
        r = 10 * np.log10(psd[key]["high"][v][:, ch - 1, fm] / psd[key]["low"][v][:, ch - 1, fm])
        m, se = r.mean(0), r.std(0, ddof=1) / np.sqrt(len(r))
        axs[0].fill_between(f, m - se, m + se, color=cols[v], alpha=0.2, lw=0)
        axs[0].semilogx(f, m, color=cols[v], lw=2, label=lbl[v])
    axs[0].axhline(0, color="0.3", lw=0.7)
    axs[0].set_xlabel("frequency [Hz]")
    axs[0].set_ylabel(f"{hi_name} vs {lo_name} [dB]")
    axs[0].legend(frameon=False, fontsize=9)
    axs[0].set_title(f"ch {ch}, mean ± sem over blocks (0.5 s windows)", fontsize=10)

    ax = axs[1]
    for i, (bn, f0, f1) in enumerate(BANDS):
        for j, v in enumerate(("all", "clean")):
            d = 10 * np.log10(_band(psd[key]["high"][v][:, ch - 1], f0, f1)
                              / _band(psd[key]["low"][v][:, ch - 1], f0, f1))
            xpos = i + (j - 0.5) * 0.36
            ax.bar(xpos, d.mean(), width=0.34, color=cols[v], alpha=0.5 if v == "all" else 0.85,
                   label=lbl[v] if i == 0 else None)
            ax.scatter(xpos + np.linspace(-0.08, 0.08, len(d)), d, s=12, color="0.15", zorder=3)
            ax.text(xpos, 1.0, f"{wilcoxon(d).pvalue:.2f}", ha="center", va="bottom", fontsize=7,
                    transform=ax.get_xaxis_transform())
    ax.axhline(0, color="0.3", lw=0.7)
    ax.set_xticks(range(len(BANDS)), [b for b, _, _ in BANDS], rotation=20, fontsize=9)
    ax.set_ylabel("dB")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("per band (dots = blocks; numbers = Wilcoxon p)", fontsize=10, pad=14)
    n = {s: [sum(counts[(b, key, s)][i] for b in L.BLOCKS) for i in (0, 1)] for s in ("low", "high")}
    fig.suptitle(f"Artifact check, states by {title}: clean windows kept "
                 f"{lo_name} {n['low'][1]}/{n['low'][0]}, {hi_name} {n['high'][1]}/{n['high'][0]}",
                 y=1.03)
    fig.savefig(OUT / f"check_{key}_ch{ch}.png")
    plt.close(fig)


def fig_channels(psd, key):
    lo_name, hi_name, title, _, _ = S.STATES[key]
    fm = (FREQ >= 4) & (FREQ <= S.FMAX)
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    ms = {}
    for v in ("all", "clean"):
        r = 10 * np.log10(psd[key]["high"][v][..., fm] / psd[key]["low"][v][..., fm])
        ms[v] = r.mean(0)
    lim = np.nanpercentile(np.abs(ms["all"]), 98)
    for ax, v in zip(axs, ("all", "clean")):
        im = ax.pcolormesh(FREQ[fm], np.arange(1, L.N_CH + 1), ms[v], cmap="RdBu_r", vmin=-lim,
                           vmax=lim, shading="nearest")
        ax.set_xscale("log")
        ax.set_xlabel("frequency [Hz]")
        ax.set_title("all windows" if v == "all" else f"no saccade within {MARGIN} ms", fontsize=10)
    axs[0].set_ylabel("Open Ephys channel")
    fig.colorbar(im, ax=axs, label=f"{hi_name} vs {lo_name} [dB], mean over blocks")
    fig.suptitle(f"All channels, states by {title}", y=1.0)
    fig.savefig(OUT / f"check_{key}_all_channels.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    psd, counts = compute()
    for key in S.STATES:
        for ch in (17, 18):
            fig_check(psd, counts, key, ch)
        fig_channels(psd, key)
    rows = []
    for key in S.STATES:
        for v in ("all", "clean"):
            for bn, f0, f1 in BANDS:
                d = 10 * np.log10(_band(psd[key]["high"][v][:, 16], f0, f1)
                                  / _band(psd[key]["low"][v][:, 16], f0, f1))
                rows.append({"state": key, "windows": v, "band": bn, "mean_db": d.mean().round(2),
                             "min_db": d.min().round(2), "max_db": d.max().round(2),
                             "p": round(wilcoxon(d).pvalue, 3)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "bands_ch17.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
