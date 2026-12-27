"""Broadband LFP envelope around isolated saccades and saccades in sequences (no frequency bands).

Signal: one channel, zero-phase band-pass from 1 Hz (removes drift, so the envelope is meaningful) to
each of ``lowpass_hz``, then |hilbert|, averaged in 10 ms bins. Curves are medians over saccades.

Merging: detections of either eye that overlap in time, or are at most merge_gap_ms apart (offset to
next onset; one video frame is ~17 ms), are one saccade: earliest onset, latest offset, largest size.
Without it, one eye movement detected twice counts as a sequence. merge_gap_ms: null = no merging (a
both-eyes pair is then one saccade, everything else is as detected).

Centre saccades: the large ones (top 30% per block, and per saccade type when not merged, none within 10 s of a strike, no
recording gap within the window, trials with sd > 5x the median sd at 1-40 Hz dropped; the same
trials for every low-pass). Neighbours: every other saccade, any size, either eye.
  isolated: no neighbour within iso_ms before or after
  first:    none within iso_ms before, at least one within iso_ms after
  later:    at least one within iso_ms before
References: random times away from strikes, and the random times with no saccade within iso_ms either
side (the fair one for isolated saccades). Reads only; every figure is provisional.
"""
from __future__ import annotations

import argparse
import zipfile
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

DEFAULTS = {"channel": 17, "highpass_hz": 1, "lowpass_hz": [200, 40], "half_ms": 3000, "iso_ms": 1500, "merge_gap_ms": 20, "smooth_ms": 50,
            "baseline_ms": [-300, -100], "top_frac": 0.30, "strike_exclusion_ms": 10000,
            "reject_sd_ratio": 5, "random_per_event": 4, "n_boot": 500, "seed": 0,
            "windows_ms": {"before": [-300, -50], "after": [0, 300], "late": [300, 1000]}}
BIN = 10
GROUPS = [("isolated", "isolated", "tab:green"), ("first", "first in a sequence", "tab:blue"),
          ("later", "later in a sequence", "tab:red")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load_channel(path, ch):
    """One channel (float32 uV) and ok from the cache, without reading the other channels."""
    with zipfile.ZipFile(path) as z:
        with z.open("ok.npy") as f:
            ok = np.lib.format.read_array(f)
        with z.open("x.npy") as f:
            assert np.lib.format.read_magic(f) == (1, 0)
            shape, fortran, dt = np.lib.format.read_array_header_1_0(f)
            assert not fortran
            f.seek((ch - 1) * shape[1] * dt.itemsize, 1)
            return np.frombuffer(f.read(shape[1] * dt.itemsize), dt).copy(), ok


def merge(rows, gap):
    """Saccade table rows -> one row per eye movement (columns on_ms, off_ms, size, group, n_rows)."""
    r = rows.sort_values("saccade_on_ms")
    on, off = r["saccade_on_ms"].to_numpy(float), r["saccade_off_ms"].to_numpy(float)
    new = np.r_[True, on[1:] > np.maximum.accumulate(off)[:-1] + gap]
    g = pd.DataFrame({"k": np.cumsum(new), "on_ms": on, "off_ms": off, "size": r["magnitude_raw_angular"].to_numpy()})
    return g.groupby("k").agg(on_ms=("on_ms", "min"), off_ms=("off_ms", "max"), size=("size", "max"),
                              n_rows=("on_ms", "size")).reset_index(drop=True).assign(group="merged")


def gaps(centres, others):
    """Time since the previous and until the next of the sorted ``others``, leaving the centre itself out."""
    prev, nxt = np.full(len(centres), np.inf), np.full(len(centres), np.inf)
    for i, c in enumerate(centres):
        d = others - c
        d = d[np.abs(d) > 0.5]
        if (d < 0).any():
            prev[i] = -d[d < 0].max()
        if (d > 0).any():
            nxt[i] = d[d > 0].min()
    return prev, nxt


def classify(prev, nxt, iso):
    return np.where(prev <= iso, "later", np.where(nxt <= iso, "first", "isolated"))


def med_ci(y, rng, n_boot):
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    lo, hi = np.percentile([np.median(y[i], 0) for i in idx], [2.5, 97.5], 0)
    return np.median(y, 0), lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--results-root")
    ap.add_argument("--tag", default="sequences")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    a = {**DEFAULTS, **(cfg.pop("sequences", {}) or {})}
    for k in ("band_power", "band_power_v2", "envelope"):
        cfg.pop(k, None)
    if args.results_root:
        cfg["results_root"] = args.results_root
    fs, ch, h, iso = cfg["lfp_fs"], a["channel"], a["half_ms"], a["iso_ms"]
    assert fs == 1000                                   # sample k of the cache is ms k
    run = Run(results_root(cfg) / "lfp_envelope" / f"{pd.Timestamp.now():%Y-%m-%d}_{args.tag}",
              "lfp_envelope_sequences", cfg, a)
    rng = np.random.default_rng(a["seed"])
    t = np.arange(-h, h)
    tb = t.reshape(-1, BIN).mean(1) / 1000
    base = (t >= a["baseline_ms"][0]) & (t < a["baseline_ms"][1])
    EV, NB = [], []                                     # centre events; neighbour dots (row = event uid)
    ENV, SIG, SD = {lp: [] for lp in a["lowpass_hz"]}, {lp: [] for lp in a["lowpass_hz"]}, []
    uid0 = 0
    for b in blocks_from_config(cfg):
        x, ok = load_channel(L.cache_path(b, fs), ch)
        run.input(L.cache_path(b, fs), b.saccade_csv, b.sync_csv)
        st = E.strikes_ms(b, cfg["arena_camera"])
        if a["merge_gap_ms"] is None:
            cen, nb = E.saccade_events(b), E.saccade_events(b, pair_requires_both=False)
        else:
            cen = nb = merge(E.read_saccade_table(b), a["merge_gap_ms"])
        ev = E.mark_large(E.exclude_near(cen, st, a["strike_exclusion_ms"]), a["top_frac"])
        ev = ev[ev["large"]][["on_ms", "size", "group"]].assign(kind="saccade")
        r = pd.DataFrame({"on_ms": rng.uniform(h, len(x) - h, len(ev) * a["random_per_event"]), "kind": "random"})
        ev = pd.concat([ev, E.exclude_near(r, st, a["strike_exclusion_ms"])], ignore_index=True).assign(block=b.block)
        c = np.round(ev["on_ms"].to_numpy()).astype(int)
        ev = ev[[k - h >= 0 and k + h <= len(x) and ok[k - h:k + h].all() for k in c]].reset_index(drop=True)
        nb = E.mark_large(nb, a["top_frac"]).sort_values("on_ms")
        nbt = nb["on_ms"].to_numpy()
        ev["prev_ms"], ev["next_ms"] = gaps(ev["on_ms"].to_numpy(), nbt)
        ev["seq"] = classify(ev["prev_ms"], ev["next_ms"], iso)
        ev["uid"] = np.arange(len(ev)) + uid0
        uid0 += len(ev)
        for u, o in zip(ev["uid"], ev["on_ms"]):
            d = nbt - o
            m = (np.abs(d) <= h) & (np.abs(d) > 0.5)
            NB.append(pd.DataFrame({"uid": u, "dt_ms": d[m], "large": nb["large"].to_numpy()[m]}))
        idx = np.round(ev["on_ms"].to_numpy()).astype(int)[:, None] + t[None]
        w = L.butter_filter(x, [1, 40], fs)[idx]
        SD.append((w - w[:, base].mean(1, keepdims=True)).std(1))
        for lp in a["lowpass_hz"]:
            y = L.butter_filter(x, [a["highpass_hz"], lp], fs)
            env = np.abs(hilbert(y.astype(np.float64))).astype(np.float32)
            ENV[lp].append(env[idx].reshape(len(idx), -1, BIN).mean(2))
            s = y[idx]
            SIG[lp].append((s - s[:, base].mean(1, keepdims=True)).reshape(len(idx), -1, BIN).mean(2))
        EV.append(ev)
        print(b.name, ev["seq"][ev["kind"] == "saccade"].value_counts().to_dict(), flush=True)

    ev, nb, sd = pd.concat(EV, ignore_index=True), pd.concat(NB, ignore_index=True), np.concatenate(SD)
    sac = (ev["kind"] == "saccade").to_numpy()
    good = np.where(sac, sd <= a["reject_sd_ratio"] * np.median(sd[sac]), sd <= a["reject_sd_ratio"] * np.median(sd[~sac]))
    sac, rnd = sac & good, ~sac & good
    seq = ev["seq"].to_numpy()
    rnd_q = rnd & (seq == "isolated")
    sel = {g: sac & (seq == g) for g, _, _ in GROUPS}
    counts = {**{g: int(m.sum()) for g, m in sel.items()}, "all": int(sac.sum()), "random": int(rnd.sum()),
              "random_no_saccade_near": int(rnd_q.sum())}
    run.count(**counts)
    print(counts)

    # rows of the scatter and heatmap: by time since the previous saccade, shortest at the bottom
    order = np.flatnonzero(sac)[np.argsort(ev["prev_ms"].to_numpy()[sac], kind="stable")]
    row = pd.Series(np.arange(len(order)), index=ev["uid"].to_numpy()[order])
    dots = nb[nb["uid"].isin(row.index)].assign(row=lambda d: d["uid"].map(row))
    edges = np.arange(-h, h + 1, 50)
    rate = np.histogram(dots["dt_ms"], edges)[0] / len(order) / 0.05
    rdots = nb[nb["uid"].isin(ev["uid"][rnd])]
    rrate = len(rdots) / rnd.sum() / (2 * h / 1000)
    n_iso_split = int((ev["prev_ms"].to_numpy()[order] <= iso).sum())

    table = []
    for lp in a["lowpass_hz"]:
        env, sig = np.concatenate(ENV[lp]), np.concatenate(SIG[lp])
        lab = f"{a['highpass_hz']}-{lp} Hz"
        k = max(1, a["smooth_ms"] // BIN)
        smo = np.apply_along_axis(np.convolve, 1, env, np.ones(k) / k, mode="same")[:, k:-k]   # curves only
        ts = tb[k:-k]
        ref, refq = np.median(smo[rnd]), np.median(smo[rnd_q])

        fig, axs = plt.subplots(2, 1, figsize=(10, 8.5), sharex=True, layout="constrained")
        for g, name, col in GROUPS:
            m, lo, hi = med_ci(smo[sel[g]], rng, a["n_boot"])
            axs[0].plot(ts, m, color=col, lw=1.4, label=f"{name} (n={counts[g]})")
            axs[0].fill_between(ts, lo, hi, color=col, alpha=.2, lw=0)
            s = sig[sel[g]]
            mm, se = s.mean(0), s.std(0) / np.sqrt(len(s))
            axs[1].plot(tb, mm, color=col, lw=1.1)
            axs[1].fill_between(tb, mm - se, mm + se, color=col, alpha=.2, lw=0)
        axs[0].axhline(ref, color="0.4", ls=":", label=f"random times (n={counts['random']})")
        axs[0].axhline(refq, color="0.4", ls="--", lw=1,
                       label=f"random times, no saccade within {iso / 1000:g} s (n={counts['random_no_saccade_near']})")
        axs[0].legend(frameon=False, fontsize=8)
        axs[0].set_ylabel("median envelope (µV)")
        axs[0].set_title(f"Hilbert envelope: median, 95% bootstrap CI, {a['smooth_ms']} ms smoothing")
        axs[1].set_ylabel("average LFP (µV)")
        axs[1].set_title("The original measure: signed average, SEM, same saccades")
        axs[1].set_xlabel("s from saccade onset")
        for ax in axs:
            ax.axvline(0, color="0.5", lw=.7, ls="--")
            ax.set_xlim(-h / 1000, h / 1000)
        fig.suptitle(f"Ch {ch}, {lab}, large saccades. Sequence = another saccade within {iso / 1000:g} s. Provisional")
        fig.savefig(run.path(f"1_groups_{lp}Hz_ch{ch}.png"), dpi=130)
        plt.close(fig)

        fig, axs = plt.subplots(3, 1, figsize=(10, 12.5), sharex=True, layout="constrained",
                                gridspec_kw={"height_ratios": [3, .9, 1.4]})
        for big, col, name in ((False, "0.55", "small neighbour"), (True, "tab:orange", "large neighbour")):
            d = dots[dots["large"] == big]
            axs[0].scatter(d["dt_ms"] / 1000, d["row"], s=2.5, color=col, lw=0, label=name, rasterized=True)
        axs[0].axhline(n_iso_split, color="tab:purple", lw=.8)
        axs[0].text(-h / 1000 + .03, n_iso_split + 0.01 * len(order), f"above: no saccade in the {iso / 1000:g} s before",
                    color="tab:purple", fontsize=8)
        axs[0].set_ylim(0, len(order))
        axs[0].set_ylabel("saccade, sorted by time since the previous one")
        axs[0].legend(loc="upper right", fontsize=8, markerscale=4)
        axs[1].stairs(rate, edges / 1000, color="k", fill=True, alpha=.6)
        axs[1].axhline(rrate, color="0.4", ls=":", label=f"random times ({rrate:.2f}/s)")
        axs[1].legend(frameon=False, fontsize=8)
        axs[1].set_ylabel("other saccades\nper second")
        m, lo, hi = med_ci(smo[sac], rng, a["n_boot"])
        axs[2].plot(ts, m, color="k", lw=1.4, label=f"all (n={counts['all']})")
        axs[2].fill_between(ts, lo, hi, color="k", alpha=.15, lw=0)
        for g, name, col in GROUPS:
            axs[2].plot(ts, np.median(smo[sel[g]], 0), color=col, lw=.9, label=name)
        axs[2].axhline(ref, color="0.4", ls=":")
        axs[2].legend(frameon=False, fontsize=8)
        axs[2].set_ylabel("median envelope (µV)")
        axs[2].set_xlabel("s from saccade onset")
        for ax in axs:
            ax.axvline(0, color="tab:blue", lw=.7, ls="--")
            ax.set_xlim(-h / 1000, h / 1000)
        fig.suptitle(f"Ch {ch}, {lab}: large saccades and every saccade around them. Provisional")
        fig.savefig(run.path(f"2_scatter_{lp}Hz_ch{ch}.png"), dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
        im = ax.imshow(env[order], aspect="auto", origin="lower", cmap="magma", vmin=np.percentile(env[order], 5),
                       vmax=np.percentile(env[order], 95), extent=[-h / 1000, h / 1000, 0, len(order)], interpolation="antialiased")
        p = -ev["prev_ms"].to_numpy()[order] / 1000
        ax.plot(p, np.arange(len(order)) + .5, ".", color="cyan", ms=1.5, label="previous saccade")
        ax.axvline(0, color="lime", lw=.8, ls="--")
        ax.set_xlim(-h / 1000, h / 1000)
        ax.legend(loc="upper left", fontsize=8, markerscale=5)
        ax.set_xlabel("s from saccade onset")
        ax.set_ylabel("saccade, sorted by time since the previous one")
        fig.colorbar(im, ax=ax, label="envelope (µV)")
        fig.suptitle(f"Ch {ch}, {lab}: every saccade's envelope. Provisional")
        fig.savefig(run.path(f"3_single_trials_{lp}Hz_ch{ch}.png"), dpi=130)
        plt.close(fig)

        for g, _, _ in GROUPS:
            for wn, (w0, w1) in a["windows_ms"].items():
                m = (tb * 1000 >= w0) & (tb * 1000 < w1)
                y = env[sel[g]][:, m].mean(1)
                rr = env[rnd_q if g == "isolated" else rnd][:, m].mean(1)       # the matching random times
                bt = [np.median(rng.choice(y, len(y))) / np.median(rng.choice(rr, len(rr))) for _ in range(a["n_boot"])]
                lo, hi = 100 * (np.percentile(bt, [2.5, 97.5]) - 1)
                table.append(dict(lowpass=lp, group=g, window=wn, n=len(y), uv=np.median(y), random_uv=np.median(rr),
                                  change_pct=100 * (np.median(y) / np.median(rr) - 1), lo=lo, hi=hi))
    tab = pd.DataFrame(table).round(1)
    tab.to_csv(run.path("windows.csv"), index=False)
    ev.assign(used=good).to_csv(run.path("events.csv"), index=False)
    dots.to_csv(run.path("neighbours.csv"), index=False)
    print(tab.to_string(index=False))
    pb = rate[(edges[:-1] >= -h) & (edges[:-1] < 0)]
    print("share later:", round(counts["later"] / counts["all"], 2), "rate peak before (s, /s):",
          edges[:-1][edges[:-1] < 0][pb.argmax()] / 1000, pb.max().round(2), "random", round(rrate, 2),
          "median prev (s)", round(np.median(ev["prev_ms"][sac]) / 1000, 2))
    print(run.finish("# LFP envelope: isolated saccades and sequences\n\nBroadband, no frequency bands. "
                     "Every figure is provisional.\n"))


if __name__ == "__main__":
    main()
