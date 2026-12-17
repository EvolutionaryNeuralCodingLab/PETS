#!/usr/bin/env python3
"""Saccade-triggered LFP, BP 1-40 Hz, the three saccade types on one axis, at +-1 s and +-5 s.

Same events and steps as ``saccade_lfp_tuning.py``: larger saccades (top 30% per block and group),
none within 10 s of a strike; zero-phase Butterworth BP 1-40 Hz (order 3) on the whole 1 kHz block;
baseline = mean of -300..-100 ms; trials with sd > 5x the median trial sd dropped. Mean +- SEM.

Outputs: ``outputs/talk_2026_12_07/lfp/saccade_types_bp1_40/``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lfp_common as L  # noqa: E402
from saccade_lfp_tuning import BASE, _filt, all_events, reject  # noqa: E402

OUT = L.OUT / "lfp/saccade_types_bp1_40"
GROUPS = [("concurrent", "binocular", "k"), ("mono_L", "left eye only (contralateral)", "C0"),
          ("mono_R", "right eye only (ipsilateral)", "C3")]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def epochs(x, ok, on_ms, half):
    t = np.arange(-half, half + 1)
    k = np.round(on_ms).astype(int)
    k = k[(k - half >= 0) & (k + half < x.size)]
    keep = [i for i in k if ok[i - half:i + half + 1].all()]
    if not keep:
        return np.empty((0, t.size), np.float32)
    tr = x[np.asarray(keep)[:, None] + t[None, :]]
    b = (t >= BASE[0]) & (t < BASE[1])
    return tr - tr[:, b].mean(-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, nargs="+", default=[17])
    ap.add_argument("--all-sizes", action="store_true", help="every saccade, not only the top 30%%")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ev = all_events()
    if not args.all_sizes:
        ev = ev[ev["large"]]
    sel, sfx = ("all saccades", "_all") if args.all_sizes else ("larger saccades (top 30%)", "")
    halves = (1000, 5000)
    data = {ch: {h: {g: [] for g, _, _ in GROUPS} for h in halves} for ch in args.channels}
    for b in L.BLOCKS:
        x, ok = L.load_lfp(b)
        e = ev[ev["block"] == b]
        for ch in args.channels:
            xf = _filt(x[ch - 1], 1, 40)
            for h in halves:
                for g, _, _ in GROUPS:
                    data[ch][h][g].append(epochs(xf, ok, e.loc[e["group"] == g, "on_ms"].to_numpy(), h))
        print(f"  block {b}", flush=True)
    summary = {}
    for ch in args.channels:
        for h in halves:
            t = np.arange(-h, h + 1) / 1000
            fig, ax = plt.subplots(figsize=(8, 4.2))
            for g, name, col in GROUPS:
                tr = reject(np.concatenate(data[ch][h][g]))
                m, e = tr.mean(0), tr.std(0) / np.sqrt(len(tr))
                ax.plot(t, m, color=col, lw=1.4, label=f"{name} (n={len(tr)})")
                ax.fill_between(t, m - e, m + e, color=col, alpha=.2, lw=0)
                summary[f"ch{ch}_pm{h // 1000}s_{g}"] = len(tr)
            ax.axvline(0, color="0.5", lw=.6, ls="--")
            ax.axhline(0, color="0.7", lw=.5)
            ax.set_xlim(-h / 1000, h / 1000)
            ax.set_xlabel("time from saccade onset (s)")
            ax.set_ylabel("LFP (µV)")
            ax.set_title(f"PV_210 2026-12-03, saccade-triggered LFP, ch {ch}, BP 1-40 Hz\n"
                         f"blocks {', '.join(L.BLOCKS)}; {sel}, none within 10 s of a strike; "
                         f"baseline −300…−100 ms; band = SEM", fontsize=8)
            ax.legend(frameon=False, fontsize=8)
            fig.savefig(OUT / f"ch{ch}_saccade_types_pm{h // 1000}s{sfx}.png")
            plt.close(fig)
    json.dump(summary, open(OUT / f"summary{sfx}.json", "w"), indent=1)
    print(summary)


if __name__ == "__main__":
    main()
