"""Figures. Every function takes computed results (never files) and a path to save to."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GROUP_STYLE = {"concurrent": ("binocular", "k"), "mono_L": ("left eye only (contralateral)", "C0"),
               "mono_R": ("right eye only (ipsilateral)", "C3")}
STATE_STYLE = {"saccade": ("quiet", "active", "saccade rate", "#5b8db8", "#d9822b"),
               "pupil": ("small pupil", "large pupil", "pupil diameter", "#5b8db8", "#d9822b")}
RC = {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
      "savefig.dpi": 200, "savefig.bbox": "tight"}


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def traces_one_axis(curves, t_s, path, title, ylabel, xlabel="time from saccade onset (s)",
                    lw=1.4, figsize=(8, 4.2), hline=True, style=GROUP_STYLE):
    """curves: [(group, mean, sem, n)] -> one axis, a colour per group, n in the legend."""
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=figsize)
        for g, m, e, n in curves:
            name, col = style.get(g, (g, None))
            ax.plot(t_s, m, color=col, lw=lw, label=f"{name} (n={n})")
            ax.fill_between(t_s, m - e, m + e, color=col, alpha=.2, lw=0)
        ax.axvline(0, color="0.5", lw=.6, ls="--")
        if hline:
            ax.axhline(0, color="0.7", lw=.5)
        ax.set_xlim(t_s[0], t_s[-1])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8)
        ax.legend(frameon=False, fontsize=8)
        _save(fig, path)


def head_split(panels, t_s, path, suptitle):
    """panels: [(group, [(label, colour, mean, sem, n)])] -> one panel per group."""
    fig, axs = plt.subplots(1, len(panels), figsize=(14, 4), sharey=True)
    for ax, (g, lines) in zip(np.atleast_1d(axs), panels):
        for lab, col, m, e, n in lines:
            ax.plot(t_s, m, color=col, lw=1.2, label=f"{lab} (n={n})")
            ax.fill_between(t_s, m - e, m + e, color=col, alpha=.2, lw=0)
        ax.axvline(0, color="0.5", lw=.6, ls="--")
        ax.set_title(GROUP_STYLE.get(g, (g,))[0], fontsize=10)
        ax.set_xlabel("time from saccade onset (s)")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axs)[0].set_ylabel("population rate (spikes/s)")
    fig.suptitle(suptitle, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def channel_pick(sc, best, path, mark=18):
    with plt.rc_context(RC):
        fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
        col = np.where(sc["ch"] == best, "#c0392b", np.where(sc["ch"] == mark, "#2b6cb0", "0.6"))
        ax[0].bar(sc["ch"], sc["snr"], color=col)
        ax[0].set_ylabel("peak |mean| / sem\n(0-500 ms)")
        ax[1].bar(sc["ch"], sc["r_blocks"], color=col)
        ax[1].set_ylabel("same shape in\nevery block (r)")
        ax[1].set_xlabel("Open Ephys channel")
        ax[1].set_xticks(sc["ch"])
        ax[0].set_title(f"Which channel shows the saccade response most clearly? red = pick (ch {best}); "
                        f"all saccades, LP 40 Hz", fontsize=11)
        _save(fig, path)


def state_timeline(st, block, path, dt_ms, p):
    g = st["grid"] / 60000
    from .spectral import runs
    with plt.rc_context(RC):
        fig, axs = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
        for ax, key, sig, ylab in ((axs[0], "saccade", st["rate"], "saccade rate [1/s]"),
                                   (axs[1], "pupil", st["pupil_z"], f"{p.pupil_eye} pupil [z]")):
            lo_name, hi_name, _, clo, chi = STATE_STYLE[key]
            ax.plot(g, sig, color="k", lw=0.7)
            lo, hi = st[key]["thr"]
            ax.axhline(lo, color=clo, lw=0.8, ls="--")
            ax.axhline(hi, color=chi, lw=0.8, ls="--")
            for (a, e) in st[key]["low"]:
                ax.axvspan(g[a], g[min(e, len(g) - 1)], color=clo, alpha=0.3, lw=0)
            for (a, e) in st[key]["high"]:
                ax.axvspan(g[a], g[min(e, len(g) - 1)], color=chi, alpha=0.3, lw=0)
            for (a, e) in runs(~st["valid"] | ~np.isfinite(sig), 0):
                ax.axvspan(g[a], g[min(e, len(g) - 1)], color="0.85", lw=0)
            ax.set_ylabel(ylab)
            ax.text(1.005, 0.75, hi_name, color=chi, transform=ax.transAxes, fontsize=10)
            ax.text(1.005, 0.2, lo_name, color=clo, transform=ax.transAxes, fontsize=10)
        axs[0].plot(st["events"] / 60000, np.full(st["events"].size, axs[0].get_ylim()[1] * 0.97),
                    "|", color="0.4", ms=4)
        axs[1].set_xlabel("time in block [min]")
        axs[0].set_title(f"How the states are defined (block {block}): {p.low_pct:g}th / {p.high_pct:g}th "
                         f"percentile, held > {p.min_dur_ms / 1000:g} s; grey = excluded "
                         f"(strikes ±{p.strike_exclusion_ms / 1000:g} s, tracking lost)", fontsize=10)
        _save(fig, path)


def psd_states(lo_psd, hi_psd, f, key, ch, bands, epoch_minutes, path, fmax=200):
    """Spectra per state (blocks thin, geometric mean thick), dB difference, per-band dots."""
    from scipy.stats import wilcoxon
    from .spectral import band_mean
    lo_name, hi_name, title, clo, chi = STATE_STYLE[key]
    a, b = lo_psd, hi_psd     # [block, f]
    fm = (f >= 1) & (f <= fmax)
    ff = f[fm]
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(15, 4.6))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.2], wspace=0.32)
        ax0 = fig.add_subplot(gs[0])
        for p, c, n in ((a, clo, lo_name), (b, chi, hi_name)):
            for row in p:
                ax0.loglog(ff, row[fm], color=c, lw=0.5, alpha=0.35)
            ax0.loglog(ff, np.exp(np.log(p[:, fm]).mean(0)), color=c, lw=2.2, label=n)
        ax0.set_xlabel("frequency [Hz]")
        ax0.set_ylabel("power [µV²/Hz]")
        ax0.legend(frameon=False)
        ax0.set_title(f"ch {ch}: spectrum per state\n(thin = blocks, thick = mean)", fontsize=10)
        ax1 = fig.add_subplot(gs[1])
        r = 10 * np.log10(b[:, fm] / a[:, fm])
        for row in r:
            ax1.semilogx(ff, row, color="0.6", lw=0.6)
        m, se = r.mean(0), r.std(0, ddof=1) / np.sqrt(len(r))
        ax1.fill_between(ff, m - se, m + se, color="k", alpha=0.2, lw=0)
        ax1.semilogx(ff, m, color="k", lw=2)
        ax1.axhline(0, color="0.3", lw=0.7)
        ax1.set_xlabel("frequency [Hz]")
        ax1.set_ylabel(f"{hi_name} vs {lo_name} [dB]")
        ax1.set_title("difference (mean ± sem over blocks)", fontsize=10)
        ax2 = fig.add_subplot(gs[2])
        for i, (bn, f0, f1) in enumerate(bands):
            d = 10 * np.log10(band_mean(b, f, f0, f1) / band_mean(a, f, f0, f1))
            x = i + np.linspace(-0.12, 0.12, len(d))
            ax2.scatter(x, d, color="0.4", s=18, zorder=3)
            ax2.bar(i, d.mean(), color=chi if d.mean() > 0 else clo, alpha=0.6, width=0.6)
            pv = wilcoxon(d).pvalue if len(d) >= 5 else np.nan
            ax2.text(i, 1.0, f"p={pv:.2f}", ha="center", va="bottom", fontsize=8,
                     transform=ax2.get_xaxis_transform())
        ax2.axhline(0, color="0.3", lw=0.7)
        y0, y1 = ax2.get_ylim()
        ax2.set_ylim(y0, y1 + 0.08 * (y1 - y0))
        ax2.set_xticks(range(len(bands)), [bn for bn, _, _ in bands], rotation=30, fontsize=9)
        ax2.set_ylabel("dB")
        ax2.set_title(f"per band (dots = {len(a)} blocks, Wilcoxon)", fontsize=10, pad=16)
        fig.suptitle(f"States by {title}: {lo_name} ({epoch_minutes[0]:.1f} min) vs {hi_name} "
                     f"({epoch_minutes[1]:.1f} min), {len(a)} blocks", y=1.03)
        _save(fig, path)


def psd_all_channels(mats, f, key, path, fmin=1, fmax=200):
    """mats: [(title, dB [block, ch, f])] -> one channel x frequency map per entry (mean over blocks);
    a single entry also gets its consistency map (mean / sem over blocks)."""
    lo_name, hi_name, title, _, _ = STATE_STYLE[key]
    fm = (f >= fmin) & (f <= fmax)
    n_ch = mats[0][1].shape[1]
    panels = [(t, np.nanmean(r[..., fm], 0)) for t, r in mats]
    tmaps = []
    if len(mats) == 1:
        r = mats[0][1][..., fm]
        tmaps = [("consistency over blocks (mean / sem)", r.mean(0) / (r.std(0, ddof=1) / np.sqrt(r.shape[0])))]
    with plt.rc_context(RC):
        fig, axs = plt.subplots(1, len(panels) + len(tmaps), figsize=(7 * (len(panels) + len(tmaps)), 5.5),
                                sharey=True)
        axs = np.atleast_1d(axs)
        lim = np.nanpercentile(np.abs(panels[0][1]), 98)
        for ax, (t, m) in zip(axs, panels):
            im = ax.pcolormesh(f[fm], np.arange(1, n_ch + 1), m, cmap="RdBu_r", vmin=-lim, vmax=lim,
                               shading="nearest")
            ax.set_title(t, fontsize=10)
        fig.colorbar(im, ax=list(axs[:len(panels)]), label=f"{hi_name} vs {lo_name} [dB]")
        for ax, (t, m) in zip(axs[len(panels):], tmaps):
            im = ax.pcolormesh(f[fm], np.arange(1, n_ch + 1), m, cmap="RdBu_r", vmin=-6, vmax=6,
                               shading="nearest")
            fig.colorbar(im, ax=ax, label="mean / sem over blocks")
            ax.set_title(t, fontsize=10)
        for ax in axs:
            ax.set_xscale("log")
            ax.set_xlabel("frequency [Hz]")
        axs[0].set_ylabel("Open Ephys channel")
        fig.suptitle(f"All channels, states by {title}", y=1.0)
        _save(fig, path)


def psd_controls(psd_sets, ref, counts, key, ch, f, bands, labels, path, fmin=4, fmax=200):
    """Control sets (dB high vs low, mean ± sem over blocks) with the head reference, and bands."""
    from scipy.stats import wilcoxon
    from .spectral import band_mean
    lo_name, hi_name, title, clo, chi = STATE_STYLE[key]
    fm = (f >= fmin) & (f <= fmax)
    ff = f[fm]
    cols = {"all": "0.75", "clean": "0.55", "still": "k"}
    with plt.rc_context(RC):
        fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
        for v, (lo, hi) in psd_sets.items():
            r = 10 * np.log10(hi[:, ch - 1, fm] / lo[:, ch - 1, fm])
            m, se = np.nanmean(r, 0), np.nanstd(r, 0, ddof=1) / np.sqrt(np.isfinite(r).sum(0))
            axs[0].fill_between(ff, m - se, m + se, color=cols.get(v, "0.3"), alpha=0.2, lw=0)
            axs[0].semilogx(ff, m, color=cols.get(v, "0.3"), lw=2, label=labels.get(v, v))
        if ref is not None:
            r = 10 * np.log10(ref["moving"][:, ch - 1, fm] / ref["still"][:, ch - 1, fm])
            axs[0].semilogx(ff, np.nanmean(r, 0), color="#7b3294", lw=1.5, ls="--",
                            label="reference: head moving vs still")
        axs[0].axhline(0, color="0.3", lw=0.7)
        axs[0].set_xlabel("frequency [Hz]")
        axs[0].set_ylabel(f"{hi_name} vs {lo_name} [dB]")
        axs[0].legend(frameon=False, fontsize=8)
        axs[0].set_title(f"ch {ch}, mean ± sem over blocks", fontsize=10)
        ax = axs[1]
        sets = list(psd_sets)
        width = 0.8 / len(sets)
        for i, (bn, f0, f1) in enumerate(bands):
            for j, v in enumerate(sets):
                lo, hi = psd_sets[v]
                d = 10 * np.log10(band_mean(hi[:, ch - 1], f, f0, f1) / band_mean(lo[:, ch - 1], f, f0, f1))
                xpos = i + (j - (len(sets) - 1) / 2) * width
                ax.bar(xpos, np.nanmean(d), width=width * 0.95, color=cols.get(v, "0.3"), alpha=0.8,
                       label=labels.get(v, v) if i == 0 else None)
                ax.scatter(xpos + np.linspace(-0.05, 0.05, len(d)), d, s=10, color="0.15", zorder=3)
                ok = np.isfinite(d)
                if ok.sum() >= 5:
                    ax.text(xpos, 1.0, f"{wilcoxon(d[ok]).pvalue:.2f}", ha="center", va="bottom",
                            fontsize=7, transform=ax.get_xaxis_transform())
        ax.axhline(0, color="0.3", lw=0.7)
        ax.set_xticks(range(len(bands)), [b for b, _, _ in bands], rotation=20, fontsize=9)
        ax.set_ylabel("dB")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.set_title("per band (dots = blocks; numbers = Wilcoxon p)", fontsize=10, pad=14)
        fig.suptitle(f"Controls, states by {title}: windows kept " +
                     "; ".join(f"{labels.get(v, v)}: low {counts[v][0]}, high {counts[v][1]}" for v in sets), y=1.04,
                     fontsize=10)
        _save(fig, path)


def bug_lock(ev, lock, lfp, spec, f, ts, path, ch, fs, pre, post, fmin, fmax, cbar, what="",
             title=None, spec_win=0):
    """Strip of other events per trial, mean LFP ± sem, mean spectrogram (dB)."""
    marks = {"bug_ms": ("bug appears", "#1b7837"), "sacc_ms": ("first large saccade", "#2166ac"),
             "hit_ms": ("strike (catch)", "#b2182b"), "end_ms": ("trial ends", "0.4")}
    t = (np.arange(-pre, post)) / fs
    m, se = lfp.mean(0), lfp.std(0) / np.sqrt(len(lfp))
    fig = plt.figure(figsize=(12, 8.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.9, 2.2, 3], width_ratios=[1, 0.018], hspace=0.08, wspace=0.02)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)
    cax = fig.add_subplot(gs[2, 1])
    o = np.argsort((ev[lock] - ev["bug_ms"]).to_numpy())
    y = np.arange(len(o))
    tick = max(3, min(9, 400 / max(len(o), 1)))
    for col, (lab, colr) in marks.items():
        if col == lock or col not in ev or ev[col].isna().all():
            continue
        if col == "hit_ms" and len(ev) > 40:
            continue
        xs = ((ev[col] - ev[lock]) / 1000).to_numpy()[o]
        if not ((xs >= -pre / fs) & (xs <= post / fs)).any():
            continue
        ax0.plot(xs, y, "|", color=colr, ms=tick, mew=1.4, label=lab)
    if ax0.lines:
        ax0.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, frameon=False, ncol=4,
                   markerscale=3 if tick < 5 else 1.5, borderaxespad=0.2)
    ax0.axvline(0, color="k", lw=0.8)
    ax0.set_ylabel("trials")
    ax0.set_yticks([])
    ax0.spines[["top", "right"]].set_visible(False)
    ax1.fill_between(t, m - se, m + se, color="0.75", lw=0)
    ax1.plot(t, m, color="k", lw=1)
    ax1.axvline(0, color="k", lw=0.8, ls="--")
    ax1.axhline(0, color="0.6", lw=0.5)
    ax1.set_ylabel(f"ch {ch} LFP (µV), mean ± sem")
    ax1.spines[["top", "right"]].set_visible(False)
    keep = (f >= fmin) & (f <= fmax)
    s = spec.mean(0)[keep]
    v = np.nanpercentile(np.abs(s), 99)
    im = ax2.pcolormesh(ts, f[keep], s, cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest", rasterized=True)
    ax2.set_yscale("log")
    yt = [q for q in (2, 4, 8, 16, 30, 60, 120) if f[keep][0] <= q <= f[keep][-1]]
    ax2.set_yticks(yt, [str(q) for q in yt])
    if spec_win:
        ax2.axvspan(-spec_win / 2000, 0, color="k", alpha=0.08, lw=0)
    ax2.axvline(0, color="k", lw=0.8, ls="--")
    ax2.set_ylabel("frequency (Hz)")
    ax2.set_xlabel(f"time from {'the lock' if title else 'first large saccade after bug appearance'} (s)")
    ax2.set_xlim(-pre / fs, post / fs)
    fig.colorbar(im, cax=cax, label=cbar)
    lat = (ev[lock] - ev["bug_ms"]) / 1000
    head = title or "First large saccade after bug appearance"
    fig.suptitle(f"{head}, ch {ch}{what}: {len(ev)} trials, {ev['block'].nunique()} blocks (time from bug "
                 f"median {lat.median():.1f} s, {lat.quantile(.1):.1f}–{lat.quantile(.9):.1f} s)", fontsize=12, y=0.95)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def event_rate(panels, c, path, ylabel, suptitle):
    """panels: [(title, rates [lock, bin], line colour)] side by side, mean ± sem."""
    fig, ax = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.4), sharey=True)
    for a, (name, A, col) in zip(np.atleast_1d(ax), panels):
        m, se = A.mean(0), A.std(0) / np.sqrt(len(A))
        a.fill_between(c, m - se, m + se, color="#E87722", alpha=.25, lw=0)
        a.plot(c, m, color="#E87722", lw=2)
        a.axvline(0, color=col, lw=2)
        a.set_title(f"{name}  (n={len(A)})", fontsize=11)
        a.set_xlabel("time from event [s]")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    np.atleast_1d(ax)[0].set_ylabel(ylabel)
    fig.suptitle(suptitle, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(str(path).rsplit(".", 1)[0] + ".pdf")
    plt.close(fig)
