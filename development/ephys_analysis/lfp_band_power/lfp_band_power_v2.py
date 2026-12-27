"""LFP band power, second preliminary pass (2026-12-21), after Nimrod's review of the first.

A. Bug trials: locked to the first large saccade after the bug appears (top 30% of the block by
   size), baseline = -2..-1 s before that trial's bug appeared (Mark, 2026-12-09, D1). Control:
   the same trials locked to the bug appearing, with the baseline window drawn (D2). Spectrogram
   1000 ms Hann, 100 ms step, as before (D3). Single trials (D5).
B. All saccades: each saccade's baseline is the nearest earlier 2 s window with no saccade (either
   eye, onset-100 ms to offset+100 ms) and the head still (IMU |gyro| below head_still_dps all the
   way through), ending at least gap_ms before the onset and at most max_lookback_ms before it.
   Saccades without one are left out and counted. Split by head moving vs still at the saccade,
   and by eye: concurrent, contra (left eye; the probe is in the right hemisphere), ipsi (right).
   A noise channel is drawn next to the LFP channel as a possible eye-muscle (EMG) reference.
C. Saccades by context: between trials, bug on screen, the last seconds before a strike.

Band power = Hilbert envelope squared of a 3rd-order zero-phase Butterworth band, kept at 100 Hz.
dB = 10 log10(mean power at t / mean power in the baselines), over the events of a line.
Every figure is provisional. Reads only; writes one run folder (the package's Run).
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
from scipy.signal import butter, hilbert, sosfiltfilt, spectrogram

from eye_tracking_system_tools.ephys_analysis import events as E
from eye_tracking_system_tools.ephys_analysis import imu as I
from eye_tracking_system_tools.ephys_analysis import lfp as L
from eye_tracking_system_tools.ephys_analysis.blocks import blocks_from_config, results_root
from eye_tracking_system_tools.ephys_analysis.manifest import Run

DEFAULTS = {
    "channels": [17],
    "noise_channels": [25, 8],
    "bands": {"delta": [1, 4], "theta": [4, 8], "alpha": [8, 13], "beta": [13, 30],
              "gamma": [30, 80], "high_gamma": [80, 200]},
    "quiet_ms": 2000,
    "gap_ms": 300,
    "max_lookback_ms": 60000,
    "head_still_dps": 5.0,
    "head_pad_ms": 50,
    "sacc_pad_ms": 100,
    "window_ms": [-3000, 3000],
    "reject_window_ms": [-1000, 2000],
    "reject_sd": 8,
    "pre_strike_ms": 3000,
    "strike_exclusion_ms": 10000,
    "top_frac": 0.30,
    "bug_baseline_ms": [-2000, -1000],
    "bug_window_ms": [-5000, 15000],
    "spec_nperseg": 1000,
    "spec_step": 100,
    "spec_fmax": 150,
    "seed": 0,
}
DEC = 10
COL = {"all": "k", "still": "tab:green", "moving": "tab:orange", "random": "0.6", "concurrent": "tab:purple",
       "contra": "tab:blue", "ipsi": "tab:red", "between_trials": "tab:gray", "bug_on_screen": "tab:cyan",
       "before_strike": "tab:brown"}


def dec(v):
    return np.convolve(v, np.ones(DEC) / DEC, mode="same")[::DEC].astype(np.float32)


def bandpow(raw, band, fs):
    sos = butter(3, band, btype="band", fs=fs, output="sos")
    return np.abs(hilbert(sosfiltfilt(sos, raw))) ** 2


def quiet_ends(quiet, length):
    """Indices e where quiet[e-length:e] is all True."""
    c = np.r_[0, np.cumsum(quiet, dtype=np.int64)]
    e = np.arange(length, len(quiet) + 1)
    return e[(c[e] - c[e - length]) == length]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="prelim2")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    a = {**DEFAULTS, **(cfg.pop("band_power_v2", {}) or {})}
    cfg.pop("band_power", None)
    cfg.setdefault("lfp_fs", 1000)
    cfg.setdefault("n_channels", 32)
    cfg.setdefault("arena_camera", "top")
    fs = cfg["lfp_fs"]
    run = Run(results_root(cfg) / "lfp_band_power" / f"{pd.Timestamp.now():%Y-%m-%d}_{args.tag}",
              "lfp_band_power_v2", cfg, a)
    rng = np.random.default_rng(a["seed"])
    bands = a["bands"]
    chans = a["channels"] + a["noise_channels"]
    w0, w1 = a["window_ms"]
    nt = (w1 - w0) // DEC
    t = np.arange(w0, w1, DEC) / 1000
    g0, g1 = a["bug_window_ms"]
    tg = np.arange(g0, g1, DEC) / 1000

    ev_rows = []                                   # one row per event (saccade or random time)
    EP = {ch: {bn: [] for bn in bands} for ch in chans}     # [n, nt] power epochs, row-aligned to ev_rows
    BASE = {ch: {bn: [] for bn in bands} for ch in chans}   # baseline mean power per event
    OKC = {ch: [] for ch in chans}                          # epoch and baseline clean on this channel
    A_rows, A = [], {ch: {"spec": [], "bspec": [], "pow_s": {bn: [] for bn in bands},
                          "pow_b": {bn: [] for bn in bands}, "base": {bn: [] for bn in bands},
                          "ok": []} for ch in chans}
    f_spec = t_spec = None

    for b in blocks_from_config(cfg):
        x, ok = L.load(b, cfg["n_channels"], fs)
        n = x.shape[1]
        run.input(L.cache_path(b, fs), b.saccade_csv, b.sync_csv, b.arena / "trials_data.csv",
                  b.arena / "screen_touches.csv")
        hs = I.head_speed(b, "ms_axis")
        head = I.head_speed_per_ms(*hs, n) if hs is not None else np.full(n, np.nan, np.float32)
        if hs is not None:
            run.input(I.imu_file(b))
        # every saccade row of either eye marks busy time
        rows = E.read_saccade_table(b)
        busy = np.zeros(n + 1, np.int32)
        for on, off in zip(rows["saccade_on_ms"].to_numpy(), rows["saccade_off_ms"].to_numpy()):
            lo, hi = max(0, int(on) - a["sacc_pad_ms"]), min(n, int(off) + a["sacc_pad_ms"])
            busy[lo] += 1
            busy[hi] -= 1
        busy = np.cumsum(busy)[:n] > 0
        quiet = ok & ~busy & (head < a["head_still_dps"])          # NaN head -> False
        qe = quiet_ends(quiet, a["quiet_ms"])

        def baseline_for(tt):
            out = np.full(len(tt), -1, np.int64)
            k = np.searchsorted(qe, np.asarray(tt) - a["gap_ms"], side="right") - 1
            good = k >= 0
            e = np.where(good, qe[np.clip(k, 0, None)], -1)
            good &= (np.asarray(tt) - e) <= a["max_lookback_ms"]
            out[good] = e[good]
            return out

        sac = E.saccade_events(b)
        st = E.strikes_ms(b, cfg["arena_camera"])
        aev = E.arena_events(b, cfg["arena_camera"])
        tr = aev[aev["kind"] == "trial_start"].set_index("trial")["ms"]
        te = aev[aev["kind"] == "trial_end"].set_index("trial")["ms"]
        on = sac["on_ms"].to_numpy(float)
        in_trial = np.zeros(len(on), bool)
        for k_, s_ in tr.items():
            in_trial |= (on >= s_) & (on < te.get(k_, s_))
        d_strike = (np.array([np.min(st - v) if np.any(st >= v) else np.inf for v in on])
                    if len(st) else np.full(len(on), np.inf))          # time to the next strike
        near = (np.min(np.abs(on[:, None] - st[None]), axis=1) if len(st) else np.full(len(on), np.inf))
        ctx = np.where((d_strike > 0) & (d_strike <= a["pre_strike_ms"]), "before_strike",
                       np.where(near <= a["strike_exclusion_ms"], "near_strike",
                                np.where(in_trial, "bug_on_screen", "between_trials")))
        hmax = np.array([np.nanmax(head[max(0, int(v) - a["head_pad_ms"]):int(v) + a["head_pad_ms"] + 1])
                         if np.isfinite(head[max(0, int(v) - a["head_pad_ms"]):int(v) + a["head_pad_ms"] + 1]).any()
                         else np.nan for v in on])
        hstate = np.where(np.isnan(hmax), "unknown", np.where(hmax > a["head_still_dps"], "moving", "still"))
        eye = sac["group"].map({"concurrent": "concurrent", "mono_L": "contra", "mono_R": "ipsi"}).to_numpy()
        # random times: same count as the non-strike saccades, away from strikes
        nr = int((ctx != "near_strike").sum())
        cand = rng.uniform(-w0, n - w1, nr * 4)
        if len(st):
            cand = cand[np.min(np.abs(cand[:, None] - st[None]), axis=1) > a["strike_exclusion_ms"]]
        rnd = cand[:nr]
        evs = pd.concat([
            pd.DataFrame(dict(block=b.block, ms=on, kind="saccade", ctx=ctx, head=hstate, eye=eye,
                              size=sac["size"].to_numpy())),
            pd.DataFrame(dict(block=b.block, ms=rnd, kind="random", ctx="random", head="", eye="", size=np.nan)),
        ], ignore_index=True)
        evs["base_end"] = baseline_for(evs["ms"].to_numpy())
        evs["lookback_s"] = np.where(evs["base_end"] >= 0, (evs["ms"] - evs["base_end"]) / 1000, np.nan)

        # bug trials: first large saccade after the bug appears
        fl = E.first_large_saccade_per_trial(b, sac, a["top_frac"], cfg["arena_camera"])

        for ch in chans:
            raw = np.where(ok, x[ch - 1], 0).astype(np.float64)
            lim = a["reject_sd"] * L.robust_sd(raw[None], ok)[0]
            med = np.median(raw[ok])
            clean = lambda lo, hi: lo >= 0 and hi <= n and ok[lo:hi].all() and np.abs(raw[lo:hi] - med).max() < lim
            pw = {bn: bandpow(raw, bd, fs) for bn, bd in bands.items()}
            pwd = {bn: dec(v) for bn, v in pw.items()}
            r0, r1 = a["reject_window_ms"]
            for _, r in evs.iterrows():
                c = int(round(r["ms"]))
                e = int(r["base_end"])
                good = e >= 0 and clean(c + r0, c + r1) and clean(e - a["quiet_ms"], e) and c + w0 >= 0 and c + w1 <= n
                OKC[ch].append(good)
                k0 = (c + w0) // DEC
                for bn in bands:
                    seg = pwd[bn][k0:k0 + nt] if good else np.full(nt, np.nan, np.float32)
                    EP[ch][bn].append(seg if len(seg) == nt else np.full(nt, np.nan, np.float32))
                    BASE[ch][bn].append(pw[bn][e - a["quiet_ms"]:e].mean() if good else np.nan)
            # A
            half = a["spec_nperseg"] // 2
            b0, b1 = a["bug_baseline_ms"]
            for _, r in fl.iterrows():
                s, bm = int(round(r["sacc_ms"])), int(round(r["bug_ms"]))
                good = (clean(s + g0 - half, s + g1 + half) and clean(bm + b0, bm + b1)
                        and bm + g0 - half >= 0 and bm + g1 + half <= n)
                A[ch]["ok"].append(good)
                if not good:
                    for k in ("spec", "bspec"):
                        A[ch][k].append(None)
                    for bn in bands:
                        A[ch]["pow_s"][bn].append(np.full((g1 - g0) // DEC, np.nan, np.float32))
                        A[ch]["pow_b"][bn].append(np.full((g1 - g0) // DEC, np.nan, np.float32))
                        A[ch]["base"][bn].append(np.nan)
                    continue
                f_spec, tt, sp = spectrogram(raw[s + g0 - half:s + g1 + half], fs=fs, window="hann",
                                             nperseg=a["spec_nperseg"], noverlap=a["spec_nperseg"] - a["spec_step"],
                                             detrend="constant")
                t_spec = tt - half / fs + g0 / fs
                _, _, bsp = spectrogram(raw[bm + b0:bm + b1], fs=fs, window="hann", nperseg=a["spec_nperseg"],
                                        noverlap=0, detrend="constant")
                _, _, spb = spectrogram(raw[bm + g0 - half:bm + g1 + half], fs=fs, window="hann",
                                        nperseg=a["spec_nperseg"], noverlap=a["spec_nperseg"] - a["spec_step"],
                                        detrend="constant")
                A[ch]["spec"].append(sp)
                A[ch]["bspec"].append((spb, bsp.mean(1)))
                for bn in bands:
                    A[ch]["pow_s"][bn].append(pwd[bn][(s + g0) // DEC:(s + g0) // DEC + (g1 - g0) // DEC])
                    A[ch]["pow_b"][bn].append(pwd[bn][(bm + g0) // DEC:(bm + g0) // DEC + (g1 - g0) // DEC])
                    A[ch]["base"][bn].append(pw[bn][bm + b0:bm + b1].mean())
        ev_rows.append(evs)
        A_rows.append(fl)
        print(f"{b.name}: {len(on)} saccades, {len(fl)} bug trials with a first large saccade", flush=True)

    ev = pd.concat(ev_rows, ignore_index=True)
    fl = pd.concat(A_rows, ignore_index=True)
    fl["latency_s"] = (fl["sacc_ms"] - fl["bug_ms"]) / 1000
    counts = {}

    def db(ch, bn, sel):
        m = sel & np.array(OKC[ch])
        ep = np.array(EP[ch][bn])[m]
        bs = np.array(BASE[ch][bn])[m]
        if not len(ep):
            return None, 0, None
        curve = 10 * np.log10(np.nanmean(ep, 0) / np.nanmean(bs))
        idx = rng.integers(0, len(ep), (200, len(ep)))
        boots = np.array([10 * np.log10(np.nanmean(ep[i], 0) / np.nanmean(bs[i])) for i in idx])
        return curve, len(ep), np.percentile(boots, [2.5, 97.5], 0)

    sacc = (ev["kind"] == "saccade").to_numpy()
    general = sacc & ev["ctx"].isin(["between_trials", "bug_on_screen"]).to_numpy()
    rnd = (ev["kind"] == "random").to_numpy()

    def panel_fig(ch, lines, fname, title, ci=("all", "random")):
        fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True, layout="constrained")
        for ax, bn in zip(axs.flat, bands):
            for name, sel in lines.items():
                cur, nn, band = db(ch, bn, sel)
                if cur is None:
                    continue
                ax.plot(t, cur, color=COL.get(name, None), lw=1.3 if name == "all" else 1, label=f"{name} (n={nn})")
                if name in ci:
                    ax.fill_between(t, band[0], band[1], color=COL.get(name), alpha=0.15, lw=0)
                counts[f"{fname}_ch{ch}_{name}"] = nn
            ax.axvline(0, color="k", ls="--", lw=0.6)
            ax.axhline(0, color="0.8", lw=0.6)
            ax.set_xlim(-2, 2)
            ax.set_title(f"{bn} {bands[bn][0]}-{bands[bn][1]} Hz")
        for ax in axs[:, 0]:
            ax.set_ylabel("dB re each event's quiet 2 s")
        for ax in axs[1]:
            ax.set_xlabel("s from saccade onset")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle(title)
        fig.savefig(run.path(fname + f"_ch{ch}.png"), dpi=130)
        plt.close(fig)

    for ch in a["channels"]:
        # B1: all, head still vs moving, random
        panel_fig(ch, {"all": general, "still": general & (ev["head"] == "still").to_numpy(),
                       "moving": general & (ev["head"] == "moving").to_numpy(), "random": rnd},
                  "B1_saccades_head", f"B. Ch {ch}: all saccades (not near strikes), and split by head still vs moving "
                  f"(|gyro| > {a['head_still_dps']:g}°/s within ±{a['head_pad_ms']} ms). Baseline: nearest earlier "
                  f"quiet 2 s. Shading: 95% bootstrap CI")
        # B2: by eye
        panel_fig(ch, {"concurrent": general & (ev["eye"] == "concurrent").to_numpy(),
                       "contra": general & (ev["eye"] == "contra").to_numpy(),
                       "ipsi": general & (ev["eye"] == "ipsi").to_numpy(), "random": rnd},
                  "B2_saccades_eye", f"B. Ch {ch}: concurrent, contra (left eye only) and ipsi (right eye only) saccades. "
                  f"Probe in the right hemisphere", ci=("random",))
        # C: context
        panel_fig(ch, {"between_trials": sacc & (ev["ctx"] == "between_trials").to_numpy(),
                       "bug_on_screen": sacc & (ev["ctx"] == "bug_on_screen").to_numpy(),
                       "before_strike": sacc & (ev["ctx"] == "before_strike").to_numpy(), "random": rnd},
                  "C_saccades_context", f"C. Ch {ch}: saccades by context: between trials, bug on screen (not near a "
                  f"strike), in the last {a['pre_strike_ms'] / 1000:g} s before a strike", ci=("random",))

    # B3: LFP channel vs noise channels, high gamma and gamma, head still vs moving
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
    for j, bn in enumerate(("gamma", "high_gamma")):
        for i, hsel in enumerate(("still", "moving")):
            ax = axs[j, i]
            for ch, cl in zip(chans, ("k", "tab:red", "tab:pink", "tab:olive")):
                cur, nn, _ = db(ch, bn, general & (ev["head"] == hsel).to_numpy())
                if cur is not None:
                    ax.plot(t, cur, color=cl, lw=1, label=f"ch {ch} (n={nn})")
            ax.axvline(0, color="k", ls="--", lw=0.6)
            ax.set_xlim(-1, 1.5)
            ax.set_title(f"{bn}, head {hsel}")
            ax.set_ylabel("dB re quiet 2 s")
    axs[0, 0].legend(fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("s from saccade onset")
    fig.suptitle(f"B. LFP channel {a['channels']} next to channels that look like noise {a['noise_channels']} "
                 f"(possible eye-muscle reference)")
    fig.savefig(run.path("B3_lfp_vs_noise_channels.png"), dpi=130)
    plt.close(fig)

    # B4: how far back the baseline sits, and how many saccades have one
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    s_all = ev[sacc & (ev["ctx"] != "near_strike")]
    axs[0].hist(s_all["lookback_s"].dropna(), bins=60, color="k")
    axs[0].set_xlabel("s from the end of the quiet 2 s to the saccade")
    axs[0].set_ylabel("saccades")
    have = s_all.groupby("ctx")["base_end"].apply(lambda v: (v >= 0).mean())
    axs[1].bar(have.index, have.values, color=[COL.get(k, "k") for k in have.index])
    axs[1].set_ylabel(f"share with a quiet 2 s within {a['max_lookback_ms'] / 1000:g} s")
    fig.suptitle("Where each saccade's baseline comes from")
    fig.savefig(run.path("B4_baseline_lookback.png"), dpi=130)
    plt.close(fig)
    counts["saccades_with_baseline_share"] = round(float((s_all["base_end"] >= 0).mean()), 3)
    counts["lookback_s_median"] = round(float(s_all["lookback_s"].median()), 2)
    counts.update({f"ctx_{k}": int(v) for k, v in ev[sacc]["ctx"].value_counts().items()})
    counts.update({f"head_{k}": int(v) for k, v in ev[general]["head"].value_counts().items()})

    # A
    for ch in a["channels"]:
        okA = np.array(A[ch]["ok"])
        use = fl[okA].reset_index(drop=True)
        sp = np.array([s for s in A[ch]["spec"] if s is not None])
        bsp = np.array([v[1] for v in A[ch]["bspec"] if v is not None])
        spb = np.array([v[0] for v in A[ch]["bspec"] if v is not None])
        fsel = f_spec <= a["spec_fmax"]
        base_spec = bsp.mean(0)[:, None]
        fig, axs = plt.subplots(3, 1, figsize=(12, 11), layout="constrained",
                                gridspec_kw={"height_ratios": [1.2, 1.2, 1]})
        for ax, S_, lock in ((axs[0], sp, "the first large saccade"), (axs[1], spb, "the bug appearing (control)")):
            im = ax.pcolormesh(t_spec, f_spec[fsel], 10 * np.log10(S_.mean(0) / base_spec)[fsel], cmap="RdBu_r",
                               vmin=-3, vmax=3, shading="auto")
            ax.axvline(0, color="k", ls="--", lw=0.6)
            ax.set_ylabel("Hz")
            ax.set_title(f"Ch {ch}, {len(S_)} bug trials, locked to {lock}. dB re -2..-1 s before the bug appeared")
        lat = use["latency_s"].to_numpy()
        axs[1].axvspan(a["bug_baseline_ms"][0] / 1000, a["bug_baseline_ms"][1] / 1000, color="gold", alpha=0.35, lw=0)
        axs[1].plot(lat, np.full(len(lat), a["spec_fmax"] * 0.95), "k|", ms=8, label="first large saccade")
        axs[1].legend(fontsize=8, loc="upper right")
        fig.colorbar(im, ax=axs[:2].tolist(), label="dB")
        for bn in bands:
            ps = np.array(A[ch]["pow_s"][bn])[okA]
            bb = np.array(A[ch]["base"][bn])[okA]
            k = 25
            m = np.convolve(np.nanmean(ps, 0), np.ones(k) / k, mode="same")
            axs[2].plot(tg, 10 * np.log10(m / np.nanmean(bb)), lw=1, label=bn)
        axs[2].axvline(0, color="k", ls="--", lw=0.6)
        axs[2].axhline(0, color="0.8", lw=0.6)
        axs[2].set_xlim(g0 / 1000 + 0.5, g1 / 1000 - 0.5)
        axs[2].set_xlabel("s from the first large saccade")
        axs[2].set_ylabel("dB re pre-bug -2..-1 s (250 ms smoothing)")
        axs[2].legend(fontsize=7, ncol=6)
        for ax in axs[:2]:
            ax.set_xlim(g0 / 1000 + 0.5, g1 / 1000 - 0.5)
        fig.savefig(run.path(f"A1_bug_first_saccade_ch{ch}.png"), dpi=130)
        plt.close(fig)
        # A2 single trials, sorted by latency
        order = np.argsort(lat)
        fig, axs = plt.subplots(1, 3, figsize=(16, 6), sharey=True, layout="constrained")
        for ax, bn in zip(axs, ("theta", "gamma", "high_gamma")):
            ps = np.array(A[ch]["pow_s"][bn])[okA]
            bb = np.array(A[ch]["base"][bn])[okA]
            k = 100
            ps = np.apply_along_axis(lambda v: np.convolve(v, np.ones(k) / k, mode="same"), 1, ps)
            d = 10 * np.log10(ps / bb[:, None])[order]
            im = ax.imshow(d, aspect="auto", cmap="RdBu_r", vmin=-6, vmax=6, interpolation="nearest",
                           extent=[tg[0], tg[-1], len(d) - 0.5, -0.5])
            ax.plot(-lat[order], np.arange(len(d)), "k.", ms=3, label="bug appeared")
            ax.axvline(0, color="k", ls="--", lw=0.6)
            ax.set_xlim(g0 / 1000 + 0.6, g1 / 1000 - 0.6)
            ax.set_title(f"{bn}, 1 s smoothing")
            ax.set_xlabel("s from the first large saccade")
        axs[0].set_ylabel("bug trial, sorted by the saccade's latency after the bug")
        axs[0].legend(fontsize=8, loc="lower left")
        fig.colorbar(im, ax=axs, label="dB re that trial's -2..-1 s before the bug")
        fig.suptitle(f"A. Ch {ch}: every bug trial (dots: when the bug appeared)")
        fig.savefig(run.path(f"A2_bug_single_trials_ch{ch}.png"), dpi=130)
        plt.close(fig)
        use.to_csv(run.path(f"A_trials_used_ch{ch}.csv"), index=False)
        counts[f"A_ch{ch}_trials"] = int(len(use))
        counts[f"A_ch{ch}_trials_available"] = int(len(fl))
        counts[f"A_latency_s_median"] = round(float(np.median(lat)), 2)

    ev.to_csv(run.path("events.csv"), index=False)
    run.count(**counts)
    run.path("counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))
    print(run.finish("# LFP band power, second preliminary pass (2026-12-21)\n\nA: bug trials, locked to the first "
                     "large saccade, baseline before the bug. B: all saccades with a quiet 2 s baseline, head and "
                     "eye splits, noise channels. C: saccades by context. Every figure is provisional.\n"))


if __name__ == "__main__":
    main()
