"""LFP around the first large saccade after each bug appearance (PV_210 day 3).

For every trial (bug appearance = ``trial_start`` in ``trials_data.csv``), take the first saccade
event whose size is in the block's top 30% (all events of the block, concurrent pairs counted
once, as in ``lfp_common.saccades``) with onset between the trial's start and end. Trials with
no such saccade are skipped.

Top: mean LFP of one channel, -5 s .. +20 s around that saccade (Butterworth 0.5-40 Hz,
order 3, zero phase, on the whole block; each trial minus its mean from -5 to -1 s),
mean +/- sem over trials. Bottom: spectrogram, the mean over trials of each trial's
log power (1 s Hann windows, 0.1 s step), in dB relative to that trial's 5 s before the
bug appeared (inter-trial interval). A strip above marks, per trial, when the bug appeared
and when the trial ended, relative to the saccade.

Read-only on the blocks. Output: ``outputs/talk_2026_12_07/bug_appearance_lfp/``.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, spectrogram

from lfp_common import BLOCKS, DAY3, FS, OUT, load_lfp, saccades
from event_clips import load_block_events

PRE, POST = 5000, 20000           # ms around the saccade
BASE = (-5000, -1000)             # LFP baseline, ms re saccade
ITI = 5000                        # spectrogram baseline: this many ms before the bug appeared
TOP = 70                          # percentile: "large" = top 30% of the block
NPERSEG, STEP = 1000, 100         # spectrogram window and step, samples (= ms)
FMIN, FMAX = 2, 150
DEST = OUT / "bug_appearance_lfp"


def first_large_saccades() -> pd.DataFrame:
    rows = []
    for b in BLOCKS:
        s = saccades(b)
        big = s[s["size"] >= np.nanpercentile(s["size"], TOP)]
        ev = load_block_events(DAY3 / f"block_{b}")
        st = ev[ev["kind"] == "trial_start"].sort_values("trial")
        en = ev[ev["kind"] == "trial_end"].set_index("trial")["ms"]
        hit = ev[ev["kind"] == "strike_hit"].groupby("trial")["ms"].min()
        for _, t in st.iterrows():
            a, e = t["ms"], en.get(t["trial"], np.nan)
            x = big[(big["on_ms"] >= a) & (big["on_ms"] < e)]
            if len(x):
                r = x.iloc[0]
                rows.append(dict(block=b, trial=int(t["trial"]), bug_ms=a, end_ms=e,
                                 sacc_ms=r["on_ms"], size=r["size"], group=r["group"],
                                 hit_ms=hit.get(t["trial"], np.nan)))
    return pd.DataFrame(rows)


def epochs(ev: pd.DataFrame, ch: int, lock: str = "sacc_ms", pre: int = PRE, post: int = POST,
           nperseg: int = NPERSEG, step: int = STEP):
    """LFP baseline: the window's first 4 s (-5..-1 s for the default window), or its first
    1 s when the window starts less than 5 s before the lock."""
    sos = butter(3, [0.5, 40], btype="band", fs=FS, output="sos")
    half = nperseg // 2
    nb = 4000 if pre >= 5000 else 1000
    lfp, spec, raws, keep = [], [], [], []
    f = None
    for b, g in ev.groupby("block"):
        x, ok = load_lfp(b)
        raw = x[ch - 1].astype(float)
        filt = sosfiltfilt(sos, raw)
        n = len(raw)
        for i, r in g.iterrows():
            s0 = int(round(r[lock]))
            b0 = int(round(r["bug_ms"]))
            lo, hi = s0 - pre - half, s0 + post + half
            if lo < 0 or hi > n or b0 - ITI - half < 0 or not ok[lo:hi].all():
                continue
            y = filt[s0 - pre:s0 + post]
            y = y - y[:nb].mean()
            f, _, p = spectrogram(raw[lo:hi], fs=FS, window="hann", nperseg=nperseg,
                                  noverlap=nperseg - step, detrend="constant")
            _, _, pb = spectrogram(raw[b0 - ITI - half:b0 + half], fs=FS, window="hann",
                                   nperseg=nperseg, noverlap=nperseg - step, detrend="constant")
            base = np.log10(pb).mean(1, keepdims=True)
            lfp.append(y)
            raws.append(raw[lo:hi])
            spec.append(10 * (np.log10(p) - base))
            keep.append(i)
    t_spec = np.arange(len(spec[0][0])) * step / FS - pre / FS
    return np.array(lfp), np.array(spec), f, t_spec, ev.loc[keep], np.mean(raws, 0)


def mean_spectrogram(mraw: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Spectrogram of the trial-averaged (unfiltered) LFP: only power phase-locked to the
    saccade survives the average. dB re its own mean over BASE (-5 to -1 s re saccade)."""
    _, _, p = spectrogram(mraw, fs=FS, window="hann", nperseg=NPERSEG,
                          noverlap=NPERSEG - STEP, detrend="constant")
    b = (ts >= BASE[0] / FS) & (ts <= BASE[1] / FS)
    lp = np.log10(p)
    return 10 * (lp - lp[:, b].mean(1, keepdims=True))


MARKS = {"bug_ms": ("bug appears", "#1b7837"), "sacc_ms": ("first large saccade", "#2166ac"),
         "hit_ms": ("strike (catch)", "#b2182b"), "end_ms": ("trial ends", "0.4")}
LOCK_NAME = {"sacc_ms": "first large saccade after bug appearance", "hit_ms": "the catching strike"}


def figure(ch: int, ev, lfp, spec, f, ts, path,
           cbar="dB re 5 s before bug appeared", what="", lock="sacc_ms", title=None,
           pre=PRE, post=POST, spec_win=0):
    t = (np.arange(-pre, post)) / FS
    m, se = lfp.mean(0), lfp.std(0) / np.sqrt(len(lfp))
    fig = plt.figure(figsize=(12, 8.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.9, 2.2, 3], width_ratios=[1, 0.018],
                          hspace=0.08, wspace=0.02)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)
    cax = fig.add_subplot(gs[2, 1])

    # strip: per trial, the other events re the lock (sorted by time since the bug appeared)
    o = np.argsort((ev[lock] - ev["bug_ms"]).to_numpy())
    y = np.arange(len(o))
    tick = max(3, min(9, 400 / len(o)))
    for col, (lab, colr) in MARKS.items():
        if col == lock or col not in ev or ev[col].isna().all():
            continue
        if col == "hit_ms" and len(ev) > 40:   # all-trials figure: catches are too few to mark
            continue
        xs = ((ev[col] - ev[lock]) / 1000).to_numpy()[o]
        if not ((xs >= -pre / FS) & (xs <= post / FS)).any():
            continue
        ax0.plot(xs, y, "|", color=colr, ms=tick, mew=1.4, label=lab)
    has_marks = bool(ax0.lines)
    if not has_marks:
        ax0.text(0.5, 0.5, "no bug appearance or trial end in this window", transform=ax0.transAxes,
                 ha="center", va="center", fontsize=8, color="0.4")
    ax0.axvline(0, color="k", lw=0.8)
    ax0.set_xlim(-pre / FS, post / FS)
    ax0.set_ylim(-1, len(o))
    ax0.set_yticks([])
    ax0.set_ylabel("trials", fontsize=9)
    if has_marks:
        ax0.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, frameon=False, ncol=4,
                   markerscale=3 if tick < 5 else 1.5, borderaxespad=0.2)
    ax0.spines[["top", "right"]].set_visible(False)
    ax0.tick_params(labelbottom=False)

    ax1.fill_between(t, m - se, m + se, color="0.75", lw=0)
    ax1.plot(t, m, color="k", lw=1)
    ax1.axvline(0, color="k", lw=0.8, ls="--")
    ax1.axhline(0, color="0.6", lw=0.5)
    ax1.set_ylabel(f"ch {ch} LFP (µV)\n0.5–40 Hz, mean ± sem")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.tick_params(labelbottom=False)

    keep = (f >= FMIN) & (f <= FMAX)
    s = spec.mean(0)[keep]
    v = np.nanpercentile(np.abs(s), 99)
    im = ax2.pcolormesh(ts, f[keep], s, cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest",
                        rasterized=True)
    ax2.set_yscale("log")
    yt = [v for v in (2, 4, 8, 16, 30, 60, 120) if f[keep][0] <= v <= f[keep][-1]]
    ax2.set_yticks(yt)
    ax2.set_yticklabels([str(v) for v in yt])
    if spec_win:
        ax2.axvspan(-spec_win / 2000, 0, color="k", alpha=0.08, lw=0)
        ax2.text(-spec_win / 4000, f[keep][-1], "window reaches\npast 0", ha="center",
                 va="top", fontsize=7, color="0.2")
    ax2.axvline(0, color="k", lw=0.8, ls="--")
    ax2.set_ylabel("frequency (Hz)")
    ax2.set_xlabel(f"time from {LOCK_NAME[lock]} (s)")
    ax2.set_xlim(-pre / FS, post / FS)
    fig.colorbar(im, cax=cax, label=cbar)

    lat = (ev[lock] - ev["bug_ms"]) / 1000
    head = title or "First large saccade after bug appearance"
    fig.suptitle(f"{head}, ch {ch}{what}: {len(ev)} trials, "
                 f"{ev['block'].nunique()} blocks (time from bug median {lat.median():.1f} s, "
                 f"{lat.quantile(.1):.1f}–{lat.quantile(.9):.1f} s)", fontsize=12, y=0.95)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch", type=int, nargs="+", default=[17])
    a = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    ev = first_large_saccades()
    for ch in a.ch:
        lfp, spec, f, ts, used, mraw = epochs(ev, ch)
        figure(ch, used, lfp, spec, f, ts, DEST / f"bug_first_large_saccade_ch{ch}.png")
        figure(ch, used, lfp, mean_spectrogram(mraw, ts)[None], f, ts,
               DEST / f"bug_first_large_saccade_ch{ch}_spectrogram_of_mean.png",
               cbar="dB re −5 to −1 s (spectrogram of the mean LFP)",
               what=", spectrogram of the mean")
        used.assign(latency_s=(used["sacc_ms"] - used["bug_ms"]) / 1000).to_csv(
            DEST / f"events_used_ch{ch}.csv", index=False)
        print(f"ch {ch}: {len(used)} of {len(ev)} trials", flush=True)

        # trials that ended in a catch: locked to the first large saccade, then to the strike
        hits = ev[ev["hit_ms"].notna()]
        for lock, name, head, pre, post in (
                ("sacc_ms", "first_large_saccade", "Catch trials, first large saccade", PRE, POST),
                ("hit_ms", "strike", "Catch trials, locked to the strike", 20000, 5000)):
            lfp, spec, f, ts, used, _ = epochs(hits, ch, lock, pre, post)
            figure(ch, used, lfp, spec, f, ts, DEST / f"catch_trials_{name}_ch{ch}.png",
                   lock=lock, title=head, pre=pre, post=post)
            print(f"ch {ch} catch trials, {name}: {len(used)} of {len(hits)}", flush=True)
        # zoom: -2 s .. +1 s around the first large saccade, short windows (0.25 s, 10 ms step)
        # so the spectrogram at time t holds only t +/- 125 ms; all trials, then only trials
        # whose bug appeared more than 2 s before the saccade (no bug onset in the window)
        far = ev[(ev["sacc_ms"] - ev["bug_ms"]) > 2000]
        for sub, tag, extra in ((ev, "", ""), (far, "_bug_over_2s_before",
                                                 ", bug > 2 s before")):
            lfp, spec, f, ts, used, _ = epochs(sub, ch, "sacc_ms", 2000, 1000, 250, 10)
            figure(ch, used, lfp, spec, f, ts,
                   DEST / f"bug_first_large_saccade_ch{ch}_zoom_pre2s{tag}.png",
                   pre=2000, post=1000, spec_win=250, what=f", zoom{extra}")
            print(f"ch {ch} zoom{extra}: {len(used)} trials", flush=True)
        hits.to_csv(DEST / f"catch_trials_events_ch{ch}.csv", index=False)


if __name__ == "__main__":
    main()
