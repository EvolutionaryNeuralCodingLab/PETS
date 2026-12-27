"""LFP band power around saccades and bug appearance: a first, preliminary pass (2026-12-21).

Mark's points from the lab meeting of 2026-12-07 (L) and the meeting of 2026-12-09 (M), as listed
in the eye-tracking-paper channel's week todo:

- L 2.1-2.2, M D4: no raw LFP averages (oscillations not locked to the event cancel out). Use band
  power (Hilbert envelope, squared) and the absolute value of the band-passed LFP.
- M D1: baseline = 1 s, from -2 to -1 s before the event (not 5 s).
- M D2: plot the reference window; align to trial onset as a control.
- M D3: the bug-appearance spectrogram with the same parameters.
- L 2.5, L 2.8: the PSD on a linear y axis, to choose bands from the data (the stock bands are
  placeholders).
- M D5: single trials, to see whether the spectral signature is consistent.

Run (from the repo root, env eye_repo_mac):
    python development/ephys_analysis/lfp_band_power/lfp_band_power.py \
        --config development/ephys_analysis/lfp_band_power/lfp_band_power_PV_210.yaml [--tag prelim]

Reads the blocks and their LFP caches only. Writes one run folder:
<experiments_root>/<animal>/_analysis/ephys_analysis/lfp_band_power/<date>_<tag>/
with run_manifest.json and README.md (the package's Run). Every figure is provisional.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, hilbert, sosfiltfilt, spectrogram, welch

from eye_tracking_system_tools.ephys_analysis import events as E
from eye_tracking_system_tools.ephys_analysis import lfp as L
from eye_tracking_system_tools.ephys_analysis.blocks import Block, blocks_from_config, results_root
from eye_tracking_system_tools.ephys_analysis.manifest import Run

DEFAULTS = {
    "channels": [17, 18],
    "bands": {"delta": [1, 4], "theta": [4, 8], "alpha": [8, 13], "beta": [13, 30],
              "gamma": [30, 80], "high_gamma": [80, 200]},
    "abs_band": [1, 40],
    "filter_order": 3,
    "baseline_ms": [-2000, -1000],
    "sacc_window_ms": [-3000, 3000],
    "sacc_groups": ["all", "concurrent", "mono_L", "mono_R"],
    "strike_exclusion_ms": 10000,
    "reject_sd": 8,
    "bug_window_ms": [-5000, 20000],
    "spec_nperseg": 1000,
    "spec_step": 100,
    "spec_fmax": 150,
    "psd_seg_s": 2,
    "control_seed": 0,
    "pair_onset": "earliest",
    "pair_requires_both": True,
}
GROUP_COLOR = {"all": "k", "concurrent": "tab:purple", "mono_L": "tab:blue", "mono_R": "tab:red",
               "random": "0.6"}


def load_cfg(path):
    raw = yaml.safe_load(Path(path).read_text())
    a = {**DEFAULTS, **(raw.pop("band_power", {}) or {})}
    unknown = set(a) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"unknown keys {sorted(unknown)}")
    raw.setdefault("lfp_fs", 1000)
    raw.setdefault("n_channels", 32)
    raw.setdefault("arena_camera", "top")
    return raw, a


def envelope_power(x, band, fs, order):
    sos = butter(order, band, btype="band", fs=fs, output="sos")
    return np.abs(hilbert(sosfiltfilt(sos, x))) ** 2


DEC = 10  # power and |LFP| kept at 100 Hz (10 ms boxcar, then every 10th sample) to keep memory small


def dec(v):
    return np.convolve(v, np.ones(DEC) / DEC, mode="same")[::DEC].astype(np.float32)


def epochs(sig, centers, w0, w1):
    """centers and window in ms; sig at 1000/DEC Hz."""
    out, keep = [], []
    w0, w1 = w0 // DEC, w1 // DEC
    for i, c in enumerate(np.round(np.asarray(centers) / DEC).astype(int)):
        if c + w0 >= 0 and c + w1 <= len(sig):
            out.append(sig[c + w0:c + w1])
            keep.append(i)
    return np.array(out), np.array(keep, int)


def good_epochs(raw, ok, centers, w0, w1, limit):
    """True where the whole window is recorded and never past `limit` µV."""
    res = []
    for c in np.round(centers).astype(int):
        lo, hi = c + w0, c + w1
        res.append(lo >= 0 and hi <= len(raw) and ok[lo:hi].all() and np.abs(raw[lo:hi]).max() < limit)
    return np.array(res, bool)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="prelim")
    args = ap.parse_args(argv)
    cfg, a = load_cfg(args.config)
    fs, order = cfg["lfp_fs"], a["filter_order"]
    blocks = blocks_from_config(cfg)
    run = Run(results_root(cfg) / "lfp_band_power" / f"{pd.Timestamp.now():%Y-%m-%d}_{args.tag}",
              "lfp_band_power", cfg, a)
    b0, b1 = a["baseline_ms"]
    s0, s1 = a["sacc_window_ms"]
    g0, g1 = a["bug_window_ms"]
    bands = a["bands"]
    rng = np.random.default_rng(a["control_seed"])
    counts = {}

    # per channel, per event kind: band -> list of [n, t] power epochs; abs -> list of epochs
    S = {ch: {k: {"pow": {bn: [] for bn in bands}, "abs": []} for k in a["sacc_groups"] + ["random"]}
         for ch in a["channels"]}
    BUG = {ch: {"pow": {bn: [] for bn in bands}, "spec": [], "rows": []} for ch in a["channels"]}
    psd = {ch: {} for ch in a["channels"]}
    baseline_busy = []
    f_spec = t_spec = None

    for b in blocks:
        x, ok = L.load(b, cfg["n_channels"], fs)
        run.input(L.cache_path(b, fs), b.saccade_csv, b.sync_csv, b.arena / "trials_data.csv",
                  b.arena / "screen_touches.csv")
        sac = E.saccade_events(b, a["pair_onset"], a["pair_requires_both"])
        st = E.strikes_ms(b, cfg["arena_camera"])
        sac = E.exclude_near(sac, st, a["strike_exclusion_ms"])
        on = sac["on_ms"].to_numpy(float)
        # how often another saccade falls inside the baseline window
        busy = np.array([np.any((on > t + b0) & (on < t + b1)) for t in on])
        baseline_busy.append(busy)
        ev = E.arena_events(b, cfg["arena_camera"])
        bug_ms = ev.loc[ev["kind"] == "trial_start", ["trial", "ms"]].dropna()
        hit = ev[ev["kind"] == "strike_hit"].groupby("trial")["ms"].min()
        # random control: same count, uniform over recorded time, away from strikes
        n = x.shape[1]
        cand = rng.uniform(-s0, n - s1, size=len(on) * 4)
        if len(st):
            cand = cand[np.min(np.abs(cand[:, None] - st[None]), axis=1) > a["strike_exclusion_ms"]]
        rnd = cand[:len(on)]
        for ch in a["channels"]:
            raw = x[ch - 1].astype(float)
            raw = np.where(ok, raw, 0.0)
            limit = a["reject_sd"] * L.robust_sd(raw[None], ok)[0] + np.median(raw[ok])
            f, p = welch(raw[ok], fs=fs, nperseg=int(a["psd_seg_s"] * fs))
            psd[ch][b.block] = (f, p)
            pows = {bn: dec(envelope_power(raw, bd, fs, order)) for bn, bd in bands.items()}
            absx = dec(np.abs(L.butter_filter(raw, a["abs_band"], fs, order)))
            sets = {g: (on if g == "all" else sac.loc[sac["group"] == g, "on_ms"].to_numpy(float))
                    for g in a["sacc_groups"]}
            sets["random"] = rnd
            for g, c in sets.items():
                c = c[good_epochs(raw, ok, c, s0, s1, limit)]
                counts[f"ch{ch}_{g}_{b.block}"] = int(len(c))
                for bn in bands:
                    ep, _ = epochs(pows[bn], c, s0, s1)
                    if len(ep):
                        S[ch][g]["pow"][bn].append(ep)
                ep, _ = epochs(absx, c, s0, s1)
                if len(ep):
                    S[ch][g]["abs"].append(ep)
            # bug appearance
            bm = bug_ms["ms"].to_numpy(float)
            gm = good_epochs(raw, ok, bm, g0, g1, limit)
            half = a["spec_nperseg"] // 2
            for (_, r), good in zip(bug_ms.iterrows(), gm):
                if not good:
                    continue
                c = int(round(r["ms"]))
                for bn in bands:
                    BUG[ch]["pow"][bn].append(pows[bn][(c + g0) // DEC:(c + g0) // DEC + (g1 - g0) // DEC])
                lo, hi = c + g0 - half, c + g1 + half
                if lo < 0 or hi > n:
                    continue
                f_spec, tt, sp = spectrogram(raw[lo:hi], fs=fs, window="hann", nperseg=a["spec_nperseg"],
                                             noverlap=a["spec_nperseg"] - a["spec_step"], detrend="constant")
                t_spec = tt - half / fs + g0 / fs
                BUG[ch]["spec"].append(sp)
                BUG[ch]["rows"].append(dict(block=b.block, trial=int(r["trial"]), bug_ms=r["ms"],
                                            hit_s=(hit.get(r["trial"], np.nan) - r["ms"]) / 1000))
        print(f"{b.name}: {len(on)} saccades, {len(bug_ms)} bug trials")

    busy = np.concatenate(baseline_busy)
    counts["baseline_has_other_saccade_frac"] = round(float(busy.mean()), 3)
    t_s = np.arange(s0, s1, DEC) / 1000
    t_g = np.arange(g0, g1, DEC) / 1000
    bsel_s = (t_s >= b0 / 1000) & (t_s < b1 / 1000)
    bsel_g = (t_g >= b0 / 1000) & (t_g < b1 / 1000)

    def db_of_mean(ep, bsel):
        m = ep.mean(0)
        return 10 * np.log10(m / m[bsel].mean())

    def db_trials(ep, bsel):
        return 10 * np.log10(ep / ep[:, bsel].mean(1, keepdims=True))

    def boot_ci(ep, bsel, n=200):
        idx = rng.integers(0, len(ep), size=(n, len(ep)))
        bs = np.array([db_of_mean(ep[i], bsel) for i in idx])
        return np.percentile(bs, [2.5, 97.5], axis=0)

    def shade(ax, lo=b0 / 1000, hi=b1 / 1000):
        ax.axvspan(lo, hi, color="gold", alpha=0.25, lw=0)
        ax.axvline(0, color="k", lw=0.6, ls="--")

    for ch in a["channels"]:
        # 1. PSD, linear and log y
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for blk, (f, p) in psd[ch].items():
            sel = (f >= 1) & (f <= 120)
            axs[0].plot(f[sel], p[sel], lw=1, label=blk)
            axs[1].semilogy(f[sel], p[sel], lw=1, label=blk)
        for ax, yl in zip(axs, ("power (µV²/Hz), linear", "power (µV²/Hz), log")):
            ax.set_xlabel("Hz")
            ax.set_ylabel(yl)
            for lo, hi in bands.values():
                ax.axvline(lo, color="0.85", lw=0.6)
        axs[0].legend(title="block", fontsize=7)
        fig.suptitle(f"PV_210 day 3, ch {ch}: whole-block PSD (Welch {a['psd_seg_s']} s). Grey lines: current band edges")
        fig.tight_layout()
        fig.savefig(run.path(f"01_psd_ch{ch}.png"), dpi=130)
        plt.close(fig)

        # 2. saccade-locked band power, groups and random control
        fig, axs = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
        for ax, bn in zip(axs.flat, bands):
            for g in a["sacc_groups"] + ["random"]:
                if not S[ch][g]["pow"][bn]:
                    continue
                ep = np.concatenate(S[ch][g]["pow"][bn])
                ax.plot(t_s, db_of_mean(ep, bsel_s), color=GROUP_COLOR[g], lw=1.2 if g == "all" else 0.9,
                        label=f"{g} (n={len(ep)})")
                if g in ("all", "random"):
                    lo, hi = boot_ci(ep, bsel_s)
                    ax.fill_between(t_s, lo, hi, color=GROUP_COLOR[g], alpha=0.15, lw=0)
            shade(ax)
            ax.set_title(f"{bn} {bands[bn][0]}-{bands[bn][1]} Hz")
            ax.set_xlim(-2.2, 2)
            ax.set_ylabel("dB re baseline")
        axs[0, 0].legend(fontsize=7)
        for ax in axs[1]:
            ax.set_xlabel("s from saccade onset")
        fig.suptitle(f"Ch {ch}: band power around saccade onset (Hilbert envelope²), dB re -2..-1 s (gold). "
                     f"Shading: 95% bootstrap CI for all saccades and random times")
        fig.tight_layout()
        fig.savefig(run.path(f"02_saccade_band_power_ch{ch}.png"), dpi=130)
        plt.close(fig)

        # 3. |LFP| around saccades
        fig, ax = plt.subplots(figsize=(8, 4))
        for g in a["sacc_groups"] + ["random"]:
            if not S[ch][g]["abs"]:
                continue
            ep = np.concatenate(S[ch][g]["abs"])
            m = ep.mean(0)
            ax.plot(t_s, m - m[bsel_s].mean(), color=GROUP_COLOR[g], lw=1, label=f"{g} (n={len(ep)})")
        shade(ax)
        ax.set_xlim(-2.2, 2)
        ax.set_xlabel("s from saccade onset")
        ax.set_ylabel("|LFP| change (µV)")
        ax.legend(fontsize=7)
        ax.set_title(f"Ch {ch}: mean absolute value of the {a['abs_band'][0]}-{a['abs_band'][1]} Hz LFP, minus its -2..-1 s mean")
        fig.tight_layout()
        fig.savefig(run.path(f"03_saccade_abs_lfp_ch{ch}.png"), dpi=130)
        plt.close(fig)

        # 4. bug appearance: spectrogram (same parameters for every trial) and band power
        sp = np.array(BUG[ch]["spec"])
        bs = (t_spec >= b0 / 1000) & (t_spec < b1 / 1000)
        mean_db = 10 * np.log10(sp.mean(0) / sp.mean(0)[:, bs].mean(1, keepdims=True))
        fsel = f_spec <= a["spec_fmax"]
        fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]}, layout="constrained")
        im = axs[0].pcolormesh(t_spec, f_spec[fsel], mean_db[fsel], cmap="RdBu_r", vmin=-3, vmax=3, shading="auto")
        fig.colorbar(im, ax=axs.tolist(), label="dB re -2..-1 s (top panel)")
        axs[0].set_ylabel("Hz")
        shade(axs[0])
        axs[0].set_title(f"Ch {ch}: around the bug appearing (trial start), {len(sp)} trials, spectrogram "
                         f"{a['spec_nperseg']} ms Hann, {a['spec_step']} ms step")
        for bn in bands:
            ep = np.array(BUG[ch]["pow"][bn])
            k = int(0.25 * fs / DEC)
            m = np.convolve(ep.mean(0), np.ones(k) / k, mode="same")
            axs[1].plot(t_g, 10 * np.log10(m / m[bsel_g].mean()), lw=1, label=bn)
        shade(axs[1])
        axs[1].set_xlabel("s from bug appearance")
        axs[1].set_ylabel("dB re -2..-1 s (250 ms smoothing)")
        axs[1].legend(fontsize=7, ncol=6)
        axs[1].set_xlim(g0 / 1000 + 0.6, g1 / 1000 - 0.6)  # filter and smoothing edges left out
        fig.savefig(run.path(f"04_bug_spectrogram_band_power_ch{ch}.png"), dpi=130)
        plt.close(fig)

        # 5. single trials (bug appearance), gamma and theta
        rows = pd.DataFrame(BUG[ch]["rows"])
        fig, axs = plt.subplots(1, 3, figsize=(16, 6), sharey=True, layout="constrained")
        k = int(1.0 * fs / DEC)  # 1 s smoothing for single trials
        for ax, bn in zip(axs, ("theta", "gamma", "high_gamma")):
            ep = np.array(BUG[ch]["pow"][bn])
            ep = np.apply_along_axis(lambda v: np.convolve(v, np.ones(k) / k, mode="same"), 1, ep)
            d = db_trials(ep, bsel_g)
            im = ax.imshow(d, aspect="auto", cmap="RdBu_r", vmin=-6, vmax=6,
                           extent=[t_g[0], t_g[-1], len(d) - 0.5, -0.5], interpolation="nearest")
            if len(rows) == len(d):
                hs = rows["hit_s"].where(rows["hit_s"] < g1 / 1000)
                ax.plot(hs, np.arange(len(d)), "k.", ms=5, label="first hit")
            ax.set_xlim(g0 / 1000 + 0.6, g1 / 1000 - 0.6)
            shade(ax)
            ax.set_title(f"{bn}, 1 s smoothing")
            ax.set_xlabel("s from bug appearance")
        axs[0].set_ylabel("trial (blocks 013, 015-019 in order)")
        fig.colorbar(im, ax=axs, label="dB re each trial's own -2..-1 s")
        fig.suptitle(f"Ch {ch}: band power in every bug trial (dots: first hit, when within 20 s)")
        fig.savefig(run.path(f"05_bug_single_trials_ch{ch}.png"), dpi=130)
        plt.close(fig)
        rows.to_csv(run.path(f"bug_trials_used_ch{ch}.csv"), index=False)

        # 6. the reference window itself: how stable is the baseline across trials
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for g in ("all", "random"):
            ep = np.concatenate(S[ch][g]["pow"]["gamma"])
            axs[0].hist(10 * np.log10(ep[:, bsel_s].mean(1)), bins=60, alpha=0.5, color=GROUP_COLOR[g],
                        label=f"{g}", density=True)
        axs[0].set_xlabel("gamma power in -2..-1 s (dB µV²)")
        axs[0].set_title("Baseline gamma power: saccades vs random times")
        axs[0].legend(fontsize=8)
        ep = np.array(BUG[ch]["pow"]["gamma"])
        axs[1].plot(10 * np.log10(ep[:, bsel_g].mean(1)), "o", ms=3)
        axs[1].set_xlabel("bug trial (in order)")
        axs[1].set_ylabel("gamma power in -2..-1 s (dB µV²)")
        axs[1].set_title("Baseline before each bug appearance")
        fig.tight_layout()
        fig.savefig(run.path(f"06_baseline_window_ch{ch}.png"), dpi=130)
        plt.close(fig)
        counts[f"ch{ch}_bug_trials"] = int(len(sp))

    run.count(**counts)
    run.note("Preliminary pass; every figure is provisional.")
    (run.path("counts.json")).write_text(json.dumps(counts, indent=1))
    out = run.finish(
        "# LFP band power around saccades and bug appearance (preliminary, 2026-12-21)\n\n"
        "Band power (Hilbert envelope squared) and |LFP|, baseline -2..-1 s, PV_210 day 3.\n"
        "Figures 01-06 per channel; every figure is provisional.\n")
    print(out)


if __name__ == "__main__":
    main()
