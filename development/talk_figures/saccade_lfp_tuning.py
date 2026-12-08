#!/usr/bin/env python3
"""Saccade-triggered LFP for the 2026-12-07 talk: channel pick, filters, saccade selection.

PV_210 day 3, blocks 013 and 015-019. Saccade events from ``saccade_events.csv`` (bad detections
dropped): a concurrent pair is one event (onset = the earlier eye, size = mean of both eyes);
monocular left and right are their own groups. "Large" = top 30% by angular magnitude within each
block and group. Saccades within 10 s of a strike are dropped (the strike artifact is huge).

Filters are zero-phase Butterworth (order 3, ``sosfiltfilt``) on the whole 1 kHz block, then
epoched at +-1000 ms. Baseline: mean of -300..-100 ms. Trials whose sd is > 5x the median trial sd
are dropped. Grey = 50 random single trials (out of bounds allowed), black = mean of all.

Outputs: ``outputs/talk_2026_12_07/lfp/saccade_filter_tuning/``.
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
from scipy.signal import butter, sosfiltfilt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lfp_common as L  # noqa: E402

OUT = L.OUT / "lfp/saccade_filter_tuning"
HALF = 1000                     # ms each side
T = np.arange(-HALF, HALF + 1)  # ms
BASE = (-300, -100)
STRIKE_EXCL_MS = 10_000
TOP_FRAC = 0.30
GROUPS = [("concurrent", "Concurrent (both eyes)"), ("mono_L", "Monocular left"),
          ("mono_R", "Monocular right")]
FILTERS = [
    ("lp200", "LP 200 Hz (wideband LFP)", None, 200),
    ("lp40", "LP 40 Hz", None, 40),
    ("bp1_40", "BP 1-40 Hz", 1, 40),
    ("bp2_20", "BP 2-20 Hz", 2, 20),
    ("bp05_10", "BP 0.5-10 Hz (slow)", 0.5, 10),
]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def _filt(x: np.ndarray, lo, hi) -> np.ndarray:
    if lo is None:
        sos = butter(3, hi, btype="low", fs=L.FS, output="sos")
    else:
        sos = butter(3, [lo, hi], btype="band", fs=L.FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def all_events() -> pd.DataFrame:
    rows = []
    for b in L.BLOCKS:
        s = L.saccades(b)
        st = L.strikes_ms(b)
        if st.size:
            near = np.min(np.abs(s["on_ms"].to_numpy()[:, None] - st[None, :]), axis=1)
            s = s[near > STRIKE_EXCL_MS]
        on = s["on_ms"].to_numpy()
        gap_prev = np.r_[np.inf, np.diff(on)]
        gap_next = np.r_[np.diff(on), np.inf]
        s = s.assign(isolated=(gap_prev > 500) & (gap_next > 500))
        thr = s.groupby("group")["size"].transform(lambda v: v.quantile(1 - TOP_FRAC))
        rows.append(s.assign(large=s["size"] >= thr))
    return pd.concat(rows, ignore_index=True)


def epochs(x: np.ndarray, ok: np.ndarray, on_ms: np.ndarray) -> np.ndarray:
    """x: [n] or [ch, n] -> [trial, (ch,) time], baseline-subtracted; trials with gaps dropped."""
    k = np.round(on_ms).astype(int)
    k = k[(k - HALF >= 0) & (k + HALF < x.shape[-1])]
    keep = [i for i in k if ok[i - HALF:i + HALF + 1].all()]
    if not keep:
        return np.empty((0,) + x.shape[:-1] + (T.size,), np.float32)
    idx = np.asarray(keep)[:, None] + T[None, :]
    tr = x[..., idx]                       # [(ch,) trial, time]
    if tr.ndim == 3:
        tr = tr.transpose(1, 0, 2)
    b = (T >= BASE[0]) & (T < BASE[1])
    return tr - tr[..., b].mean(-1, keepdims=True)


def reject(tr: np.ndarray) -> np.ndarray:
    if len(tr) < 3:
        return tr
    sd = tr.std(-1)
    return tr[sd <= 5 * np.median(sd)]


# ----------------------------------------------------------------------------- channel pick

def pick_channel(ev: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    """Score each channel on all events (all groups, all sizes), LP 40 Hz.

    snr = max |mean| / sem over 0..500 ms (pooled trials); r = median pairwise correlation of the
    per-block averages over 0..500 ms (is the waveform the same in every block?).
    """
    win = (T >= 0) & (T <= 500)
    per_block, pooled = {}, {c: [] for c in range(L.N_CH)}
    for b in L.BLOCKS:
        x, ok = L.load_lfp(b)
        xf = _filt(x, None, 40)
        tr = epochs(xf, ok, ev.loc[ev["block"] == b, "on_ms"].to_numpy())  # [trial, ch, time]
        for c in range(L.N_CH):
            t = reject(tr[:, c])
            pooled[c].append(t)
            per_block.setdefault(c, []).append(t.mean(0))
        print(f"  pick: block {b}, {len(tr)} events", flush=True)
    rows = []
    for c in range(L.N_CH):
        t = np.concatenate(pooled[c])
        m, sem = t.mean(0), t.std(0) / np.sqrt(len(t))
        avgs = np.stack(per_block[c])[:, win]
        r = np.corrcoef(avgs)[np.triu_indices(len(avgs), 1)]
        rows.append({"ch": c + 1, "snr": np.max(np.abs(m[win]) / sem[win]),
                     "r_blocks": np.median(r), "p2p_uv": np.ptp(m[win]), "n": len(t)})
    sc = pd.DataFrame(rows)
    sc["score"] = sc["snr"] * sc["r_blocks"].clip(lower=0)
    best = int(sc.loc[sc["score"].idxmax(), "ch"])

    fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    col = np.where(sc["ch"] == best, "#c0392b", np.where(sc["ch"] == 18, "#2b6cb0", "0.6"))
    ax[0].bar(sc["ch"], sc["snr"], color=col)
    ax[0].set_ylabel("peak |mean| / sem\n(0-500 ms)")
    ax[1].bar(sc["ch"], sc["r_blocks"], color=col)
    ax[1].set_ylabel("same shape in\nevery block (r)")
    ax[1].set_xlabel("Open Ephys channel")
    ax[1].set_xticks(sc["ch"])
    ax[0].set_title(f"Which channel shows the saccade response most clearly? "
                    f"red = pick (ch {best}), blue = ch 18; all saccades, LP 40 Hz", fontsize=11)
    fig.savefig(OUT / "channel_pick.png")
    plt.close(fig)
    sc.round(3).to_csv(OUT / "channel_pick.csv", index=False)
    return best, sc


# ----------------------------------------------------------------------------- figures

def collect(ev: pd.DataFrame, ch: int):
    """{filter: {group: {'large': trials, 'all': trials, 'large_iso': trials}}}"""
    out = {f[0]: {g: {"large": [], "all": [], "large_iso": []} for g, _ in GROUPS} for f in FILTERS}
    for b in L.BLOCKS:
        x, ok = L.load_lfp(b)
        x = x[ch - 1]
        e = ev[ev["block"] == b]
        for key, _, lo, hi in FILTERS:
            xf = _filt(x, lo, hi)
            for g, _ in GROUPS:
                eg = e[e["group"] == g]
                sel = {"all": eg, "large": eg[eg["large"]], "large_iso": eg[eg["large"] & eg["isolated"]]}
                for k, s in sel.items():
                    out[key][g][k].append(epochs(xf, ok, s["on_ms"].to_numpy()))
        print(f"  epochs: block {b}", flush=True)
    for key in out:
        for g in out[key]:
            for k in out[key][g]:
                out[key][g][k] = reject(np.concatenate(out[key][g][k]))
    return out


N_SHOW = 50  # single trials drawn per panel (random, fixed seed); the mean uses all of them


def _panel(ax, tr, title, ylim=None):
    show = tr
    if len(tr) > N_SHOW:
        show = tr[np.random.default_rng(0).choice(len(tr), N_SHOW, replace=False)]
    ax.plot(T, show.T, color="0.55", lw=0.45, alpha=0.3, rasterized=True)
    ax.plot(T, tr.mean(0), color="k", lw=2.2)
    ax.axvline(0, color="#c0392b", lw=1, ls="--")
    ax.axhline(0, color="0.3", lw=0.5)
    ax.set_xlim(-HALF, HALF)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(f"{title}  (n = {len(tr)})", fontsize=10)


def _ylim(trs):
    """Zoomed on the means (trials run out of bounds): 2.5x the largest |mean|, at least 40 uV."""
    m = max(np.abs(t.mean(0)).max() for t in trs if len(t))
    lim = max(2.5 * m, 40.0)
    return (-lim, lim)


def fig_filters(data, ch: int):
    nF = len(FILTERS)
    fig, axs = plt.subplots(nF, 3, figsize=(14, 2.6 * nF), sharex=True)
    for i, (key, name, _, _) in enumerate(FILTERS):
        trs = [data[key][g]["large"] for g, _ in GROUPS]
        yl = _ylim(trs)
        for j, (g, gname) in enumerate(GROUPS):
            _panel(axs[i, j], trs[j], gname if i == 0 else "", yl)
            if i > 0:
                axs[i, j].set_title(f"n = {len(trs[j])}", fontsize=9)
        axs[i, 0].set_ylabel(f"{name}\nµV", fontsize=10)
        # one figure per filter for the slides
        f1, a1 = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
        for j, (g, gname) in enumerate(GROUPS):
            _panel(a1[j], trs[j], gname, yl)
            a1[j].set_xlabel("time from saccade onset [ms]")
        a1[0].set_ylabel("µV")
        f1.suptitle(f"ch {ch}, {name}, larger saccades (top 30%)", y=1.02)
        f1.savefig(OUT / f"ch{ch}_{key}_large.png")
        plt.close(f1)
    for j in range(3):
        axs[-1, j].set_xlabel("time from saccade onset [ms]")
    fig.suptitle(f"Saccade-triggered LFP, ch {ch}, larger saccades (top 30% per block), PV_210 day 3",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / f"ch{ch}_filters_grid_large.png")
    plt.close(fig)


def fig_selection(data, ch: int, key: str):
    name = next(f[1] for f in FILTERS if f[0] == key)
    rows = [("all", "all sizes"), ("large", "top 30%"), ("large_iso", "top 30%, isolated (±500 ms)")]
    fig, axs = plt.subplots(3, 3, figsize=(14, 8), sharex=True)
    yl = _ylim([data[key][g]["all"] for g, _ in GROUPS] + [data[key][g]["large"] for g, _ in GROUPS])
    for i, (k, kname) in enumerate(rows):
        for j, (g, gname) in enumerate(GROUPS):
            _panel(axs[i, j], data[key][g][k], gname if i == 0 else "", yl)
            if i > 0:
                axs[i, j].set_title(f"n = {len(data[key][g][k])}", fontsize=9)
        axs[i, 0].set_ylabel(f"{kname}\nµV", fontsize=10)
    for j in range(3):
        axs[-1, j].set_xlabel("time from saccade onset [ms]")
    fig.suptitle(f"Which saccades? ch {ch}, {name}", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / f"ch{ch}_{key}_selection.png")
    plt.close(fig)


def fig_means(data, ch: int):
    """All filters' means overlaid per group (no trials), to compare shapes directly."""
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(FILTERS)))
    for j, (g, gname) in enumerate(GROUPS):
        for (key, name, _, _), c in zip(FILTERS, cols):
            tr = data[key][g]["large"]
            axs[j].plot(T, tr.mean(0), color=c, lw=1.6, label=name)
        axs[j].axvline(0, color="#c0392b", lw=1, ls="--")
        axs[j].set_title(gname)
        axs[j].set_xlabel("time from saccade onset [ms]")
        axs[j].set_xlim(-HALF, HALF)
    axs[0].set_ylabel("µV")
    axs[-1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle(f"ch {ch}, mean of larger saccades, each filter", y=1.03)
    fig.savefig(OUT / f"ch{ch}_filters_means_large.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, nargs="*", help="extra channels to render (18 is always)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ev = all_events()
    ev.to_csv(OUT / "events_used.csv", index=False)
    print(ev.groupby(["group", "large"]).size().to_string(), flush=True)
    best, sc = pick_channel(ev)
    print(sc.sort_values("score", ascending=False).head(10).to_string(index=False), flush=True)
    print("pick:", best, flush=True)
    for ch in dict.fromkeys([best, 18] + (args.channels or [])):
        data = collect(ev, ch)
        fig_filters(data, ch)
        fig_means(data, ch)
        fig_selection(data, ch, "bp1_40")
        print(f"done ch {ch}", flush=True)


if __name__ == "__main__":
    main()
