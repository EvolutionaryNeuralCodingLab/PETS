"""Saccade-triggered LFP: the original average next to the average Hilbert envelope (Mark, L 2.1-2.2).

Same events and trials for both measures, chosen as in talk_figures/saccade_lfp_types.py: top 30% by
size per block and saccade type, none within 10 s of a strike, no recording gap in the epoch, trials
with sd > 5x the median trial sd (1-40 Hz, baseline-subtracted) dropped.

For a band, z = hilbert(zero-phase Butterworth of the whole block). Per time point, over trials:
  average LFP     = mean(Re z)              signed; keeps only what has the same phase in every trial
  mean envelope   = mean(|z|)               amplitude; phase is discarded before averaging
  phase-locked    = |mean z| / mean(|z|)    0 = cancels completely, 1 = same phase every trial
  non-locked env. = mean(|z - mean z|)      envelope after taking the average response out of each trial
The envelope is always > 0, so its reference is the same measure at random times (away from strikes,
blocks in the same proportion). Chance for the phase-locked share: same number of random times.
Reads only; every figure is provisional.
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
from scipy.signal import hilbert

from eye_tracking_system_tools.ephys_analysis import events as E
from eye_tracking_system_tools.ephys_analysis import lfp as L
from eye_tracking_system_tools.ephys_analysis.blocks import blocks_from_config, results_root
from eye_tracking_system_tools.ephys_analysis.manifest import Run

DEFAULTS = {"channel": 17, "wide_band": [1, 40],
            "bands": {"delta": [1, 4], "theta": [4, 8], "alpha": [8, 13], "beta": [13, 30],
                      "gamma": [30, 80], "high_gamma": [80, 200]},
            "halves_ms": [1000, 5000], "baseline_ms": [-300, -100], "top_frac": 0.30,
            "strike_exclusion_ms": 10000, "reject_sd_ratio": 5, "random_per_event": 3,
            "n_boot": 500, "seed": 0}
GROUPS = [("concurrent", "both eyes", "k"), ("mono_L", "left eye only (contra)", "C0"),
          ("mono_R", "right eye only (ipsi)", "C3")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def analytic(raw, band, fs):
    return hilbert(L.butter_filter(raw, band, fs).astype(np.float64)).astype(np.complex64)


def measures(z):
    m = z.mean(0)
    env = np.abs(z)
    return {"avg": m.real, "avg_sem": z.real.std(0) / np.sqrt(len(z)), "env": env.mean(0),
            "env_sem": env.std(0) / np.sqrt(len(z)), "lock": np.abs(m) / env.mean(0),
            "nonlocked": np.abs(z - m).mean(0)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--results-root")
    ap.add_argument("--tag", default="envelope_vs_average")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    a = {**DEFAULTS, **(cfg.pop("envelope", {}) or {})}
    for k in ("band_power", "band_power_v2"):
        cfg.pop(k, None)
    if args.results_root:
        cfg["results_root"] = args.results_root
    fs, ch = cfg["lfp_fs"], a["channel"]
    assert fs == 1000                       # sample k of the cache is ms k
    run = Run(results_root(cfg) / "lfp_envelope" / f"{pd.Timestamp.now():%Y-%m-%d}_{args.tag}",
              "lfp_envelope_vs_average", cfg, a)
    rng = np.random.default_rng(a["seed"])
    bands = {"wide": a["wide_band"], **a["bands"]}
    Z = {h: {bn: [] for bn in bands} for h in a["halves_ms"]}
    M = {h: [] for h in a["halves_ms"]}

    for b in blocks_from_config(cfg):
        x, ok = L.load(b, cfg["n_channels"], fs)
        run.input(L.cache_path(b, fs), b.saccade_csv)
        raw, n = x[ch - 1], x.shape[1]
        st = E.strikes_ms(b, cfg["arena_camera"])
        ev = E.mark_large(E.exclude_near(E.saccade_events(b), st, a["strike_exclusion_ms"]), a["top_frac"])
        ev = ev[ev["large"]]
        r = pd.DataFrame({"on_ms": rng.uniform(0, n, len(ev) * a["random_per_event"]), "group": "random"})
        ev = pd.concat([ev[["on_ms", "group", "size"]], E.exclude_near(r, st, a["strike_exclusion_ms"])],
                       ignore_index=True).assign(block=b.block)
        za = {bn: analytic(raw, bd, fs) for bn, bd in bands.items()}
        for h in a["halves_ms"]:
            c = np.round(ev["on_ms"].to_numpy()).astype(int)
            keep = np.array([k - h >= 0 and k + h < n and ok[k - h:k + h + 1].all() for k in c])
            idx = c[keep][:, None] + np.arange(-h, h + 1)[None]
            M[h].append(ev[keep])
            for bn in bands:
                Z[h][bn].append(za[bn][idx])
        print(f"{b.name}: {int((ev['group'] != 'random').sum())} large saccades", flush=True)

    counts, res, table = {}, {}, []
    for h in a["halves_ms"]:
        t = np.arange(-h, h + 1)
        ev = pd.concat(M[h], ignore_index=True)
        z = {bn: np.concatenate(v) for bn, v in Z[h].items()}
        Z[h] = None
        base = (t >= a["baseline_ms"][0]) & (t < a["baseline_ms"][1])
        w = z["wide"].real
        sd = (w - w[:, base].mean(1, keepdims=True)).std(1)
        good = np.zeros(len(ev), bool)
        for g in ev["group"].unique():
            m = (ev["group"] == g).to_numpy()
            good[m] = sd[m] <= a["reject_sd_ratio"] * np.median(sd[m])
        grp = ev["group"].to_numpy()
        sel = {g: good & (grp == g) for g in ("concurrent", "mono_L", "mono_R", "random")}
        sel["all"] = good & (grp != "random")
        counts.update({f"pm{h // 1000}s_{k}": int(v.sum()) for k, v in sel.items()})
        res[h] = dict(t=t, z=z, sel=sel, base=base, ev=ev)
    run.count(**counts)

    # Fig 1: the original average over the mean envelope, 1-40 Hz, three saccade types
    fig, axs = plt.subplots(2, 2, figsize=(14, 7.5), layout="constrained", sharex="col")
    for j, h in enumerate(a["halves_ms"]):
        r = res[h]
        t = r["t"] / 1000
        for g, name, col in GROUPS:
            zz = r["z"]["wide"][r["sel"][g]]
            tr = zz.real - zz.real[:, r["base"]].mean(1, keepdims=True)     # as the original figure
            m, e = tr.mean(0), tr.std(0) / np.sqrt(len(tr))
            axs[0, j].plot(t, m, color=col, lw=1.2, label=f"{name} (n={len(zz)})")
            axs[0, j].fill_between(t, m - e, m + e, color=col, alpha=.2, lw=0)
            q = measures(zz)
            axs[1, j].plot(t, q["env"], color=col, lw=1.2)
            axs[1, j].fill_between(t, q["env"] - q["env_sem"], q["env"] + q["env_sem"], color=col, alpha=.2, lw=0)
        rnd = np.abs(r["z"]["wide"][r["sel"]["random"]]).mean()
        axs[1, j].axhline(rnd, color="0.5", ls=":", lw=1.2, label=f"random times ({rnd:.0f} µV)")
        axs[0, j].axhline(0, color="0.7", lw=.5)
        for ax in axs[:, j]:
            ax.axvline(0, color="0.5", lw=.6, ls="--")
            ax.set_xlim(t[0], t[-1])
        axs[0, j].set_title("Original: average LFP (signed)")
        axs[1, j].set_title("Average Hilbert envelope, same trials")
        axs[1, j].set_xlabel("s from saccade onset")
        axs[0, j].legend(frameon=False, fontsize=8)
        axs[1, j].legend(frameon=False, fontsize=8)
    axs[0, 0].set_ylabel("LFP (µV)")
    axs[1, 0].set_ylabel("envelope (µV)")
    fig.suptitle(f"Ch {ch}, 1-40 Hz, large saccades (top 30%), none within 10 s of a strike. Band = SEM. Provisional")
    fig.savefig(run.path(f"1_average_vs_envelope_1-40Hz_ch{ch}.png"), dpi=130)
    plt.close(fig)

    # Fig 2: band by band, all large saccades
    h = a["halves_ms"][0]
    r = res[h]
    t = r["t"] / 1000
    fig, axs = plt.subplots(3, 6, figsize=(21, 9.5), layout="constrained", sharex=True)
    for j, bn in enumerate(a["bands"]):
        zz, zr = r["z"][bn][r["sel"]["all"]], r["z"][bn][r["sel"]["random"]]
        q, k = measures(zz), len(zz)
        renv = np.abs(zr)
        rlev = renv.mean()
        boot_l, boot_e = [], []
        for _ in range(a["n_boot"]):
            i = rng.integers(0, len(zr), k)
            s = zr[i, ::50]
            boot_l.append(np.abs(s.mean(0)) / np.abs(s).mean(0))
            boot_e.append(np.abs(s).mean(0))
        chance = np.percentile(boot_l, 95)
        elo, ehi = np.percentile(boot_e, [2.5, 97.5])
        ax = axs[0, j]
        ax.fill_between(t, -q["env"], q["env"], color="tab:orange", alpha=.25, lw=0, label="± mean envelope")
        ax.plot(t, q["avg"], color="k", lw=1.1, label="average LFP")
        ax.set_title(f"{bn} {bands[bn][0]}-{bands[bn][1]} Hz")
        ax = axs[1, j]
        ax.axhspan(elo, ehi, color="0.85", lw=0, label="random times, 95%")
        ax.plot(t, q["env"], color="tab:orange", lw=1.4, label="mean envelope")
        ax.fill_between(t, q["env"] - q["env_sem"], q["env"] + q["env_sem"], color="tab:orange", alpha=.25, lw=0)
        ax.plot(t, q["nonlocked"], color="tab:green", lw=1, ls="--", label="average response removed")
        ax = axs[2, j]
        ax.plot(t, 100 * q["lock"], color="k", lw=1.1)
        ax.axhline(100 * chance, color="0.5", ls=":", label="chance, 95%")
        ax.set_ylim(0, None)
        ax.set_xlabel("s from saccade onset")
        for ax in axs[:, j]:
            ax.axvline(0, color="0.5", lw=.6, ls="--")
            ax.set_xlim(-1, 1)
        pk, near = int(np.argmax(q["env"])), (r["t"] >= 0) & (r["t"] <= 500)
        table.append(dict(band=bn, n=k, env_random_uv=rlev, env_peak_uv=q["env"][pk], env_peak_ms=int(r["t"][pk]),
                          env_peak_change_pct=100 * (q["env"][pk] / rlev - 1),
                          env_peak_nonlocked_change_pct=100 * (q["nonlocked"][pk] / rlev - 1),
                          lock_max_pct_0_500=100 * q["lock"][near].max(),
                          lock_median_pct_0_500=100 * np.median(q["lock"][near]), lock_chance95_pct=100 * chance,
                          env_at_minus1s_change_pct=100 * (q["env"][:100].mean() / rlev - 1)))
    for i, lab in enumerate(("µV, same scale for both", "envelope (µV)", "phase-locked share (%)")):
        axs[i, 0].set_ylabel(lab)
        axs[i, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Ch {ch}, all large saccades (n={counts[f'pm{h // 1000}s_all']}). Top: what the average keeps. Middle: "
                 "the envelope. Bottom: how much of the amplitude has the same phase in every trial. Provisional")
    fig.savefig(run.path(f"2_by_band_ch{ch}.png"), dpi=120)
    plt.close(fig)

    # Fig 3: single trials, two bands
    fig, axs = plt.subplots(2, 2, figsize=(13, 8), layout="constrained", sharex=True)
    pick = np.sort(rng.choice(np.flatnonzero(r["sel"]["all"]), min(200, counts[f"pm{h // 1000}s_all"]), replace=False))
    for j, bn in enumerate(("theta", "gamma")):
        zz = r["z"][bn][pick]
        v = np.percentile(np.abs(zz), 95)
        im = axs[0, j].imshow(zz.real, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, extent=[-1, 1, len(zz), 0],
                              interpolation="nearest")
        fig.colorbar(im, ax=axs[0, j], label="µV")
        im = axs[1, j].imshow(np.abs(zz), aspect="auto", cmap="magma", vmin=0, vmax=v, extent=[-1, 1, len(zz), 0],
                              interpolation="nearest")
        fig.colorbar(im, ax=axs[1, j], label="µV")
        axs[0, j].set_title(f"{bn}: filtered LFP")
        axs[1, j].set_title(f"{bn}: envelope of the same trials")
        for ax in axs[:, j]:
            ax.axvline(0, color="lime", lw=.8, ls="--")
        axs[1, j].set_xlabel("s from saccade onset")
    for ax in axs[:, 0]:
        ax.set_ylabel("saccade (random 200)")
    fig.suptitle(f"Ch {ch}: single saccades. Provisional")
    fig.savefig(run.path(f"3_single_trials_ch{ch}.png"), dpi=130)
    plt.close(fig)

    tb = pd.DataFrame(table).round(1)
    tb.to_csv(run.path("by_band.csv"), index=False)
    pd.concat(M[h]).to_csv(run.path("events.csv"), index=False)
    print(tb.T.to_string())
    print(json.dumps(counts, indent=1))
    print(run.finish("# Saccade-triggered LFP: average vs Hilbert envelope\n\nSame trials, two ways of averaging. "
                     "Every figure is provisional.\n"))


if __name__ == "__main__":
    main()
