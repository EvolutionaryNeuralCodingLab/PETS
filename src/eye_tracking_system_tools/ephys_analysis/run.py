"""The analyses, each writing one run folder (see ``manifest.Run``), and the command line."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, spectrogram

from . import config as C
from . import events as E
from . import figures as F
from . import imu as I
from . import lfp as L
from . import peri_event as P
from . import spectral as S
from . import spikes as SP
from .blocks import AnalysisError, Block, blocks_from_config, run_dir
from .manifest import Run

FS_OE = 20000.0


def _lfp(cfg, b: Block, cache_dir=None):
    return L.load(b, cfg["n_channels"], cfg["lfp_fs"], cache_dir)


def _sacc(cfg, b: Block, a: dict) -> pd.DataFrame:
    ev = E.saccade_events(b, a["pair_onset"], a["pair_requires_both"])
    if a.get("strike_exclusion_ms"):
        ev = E.exclude_near(ev, E.strikes_ms(b, cfg["arena_camera"]), a["strike_exclusion_ms"])
    return ev


def _inputs(run: Run, b: Block, lfp=True, cfg=None, cache_dir=None):
    run.input(b.saccade_csv, b.sync_csv, b.arena / "trials_data.csv", b.arena / "screen_touches.csv")
    if lfp:
        run.input(L.cache_path(b, cfg["lfp_fs"], cache_dir))


def _blocks_line(blocks):
    by = {}
    for b in blocks:
        by.setdefault(b.date, []).append(b.block)
    return "; ".join(f"{d}: {', '.join(v)}" for d, v in by.items())


# ----------------------------------------------------------------------------- saccade LFP

def saccade_lfp(cfg, blocks, a, run: Run, cache_dir=None, log=print):
    fs = cfg["lfp_fs"]
    evs = []
    for b in blocks:
        e = _sacc(cfg, b, a)
        evs.append(E.mark_large(e, a["top_frac"], by=("group",)))
        _inputs(run, b, cfg=cfg, cache_dir=cache_dir)
    ev = pd.concat(evs, ignore_index=True)
    ev.to_csv(run.path("events_used.csv"), index=False)
    run.count(events={g: int((ev["group"] == g).sum()) for g in a["groups"]},
              large={g: int(((ev["group"] == g) & ev["large"]).sum()) for g in a["groups"]})

    if a["channel_pick"]:
        sc, best = _channel_pick(cfg, blocks, ev, a, cache_dir, log)
        sc.to_csv(run.path("channel_pick.csv"), index=False)
        F.channel_pick(sc, best, run.path("channel_pick.png"))
        run.count(channel_pick=best)

    halves = [int(w * 1000) for w in a["windows_s"]]
    summary, traces = {}, {}
    for size in a["sizes"]:
        sel = ev if size == "all" else ev[ev["large"]]
        data = {ch: {h: {g: [] for g in a["groups"]} for h in halves} for ch in a["channels"]}
        for b in blocks:
            x, ok = _lfp(cfg, b, cache_dir)
            e = sel[sel["block"] == b.block]
            for ch in a["channels"]:
                xf = L.butter_filter(x[ch - 1], a["band"], fs, a["filter_order"])
                for h in halves:
                    for g in a["groups"]:
                        data[ch][h][g].append(P.epochs(xf, ok, e.loc[e["group"] == g, "on_ms"].to_numpy(),
                                                       h, a["baseline_ms"]))
            log(f"  saccade_lfp {size}: {b.name}")
        for ch in a["channels"]:
            for h in halves:
                t = np.arange(-h, h + 1) / 1000
                curves = []
                for g in a["groups"]:
                    tr = P.reject_by_sd(np.concatenate(data[ch][h][g]), a["reject_sd"])
                    m, e = P.mean_sem(tr)
                    curves.append((g, m, e, len(tr)))
                    key = f"ch{ch}_pm{h // 1000}s_{g}_{size}"
                    summary[key] = len(tr)
                    traces[key + "_mean"], traces[key + "_sem"] = m, e
                band = a["band"]
                btxt = ("unfiltered" if band is None else f"LP {band[1]:g} Hz" if band[0] is None
                        else f"HP {band[0]:g} Hz" if band[1] is None else f"BP {band[0]:g}-{band[1]:g} Hz")
                stxt = "all saccades" if size == "all" else f"larger saccades (top {a['top_frac']:.0%})"
                F.traces_one_axis(
                    curves, t, run.path(f"ch{ch}_saccade_types_pm{h // 1000}s_{size}.png"),
                    f"{cfg['animal']}, saccade-triggered LFP, ch {ch}, {btxt}\n{_blocks_line(blocks)}; {stxt}"
                    + (f", none within {a['strike_exclusion_ms'] / 1000:g} s of a strike" if a.get("strike_exclusion_ms") else "")
                    + f"; baseline {a['baseline_ms'][0]}…{a['baseline_ms'][1]} ms; band = SEM", "LFP (µV)")
    np.savez(run.path("traces.npz"), **traces)
    (run.path("summary.json")).write_text(json.dumps(summary, indent=1))
    run.count(trials=summary)
    return summary


def _channel_pick(cfg, blocks, ev, a, cache_dir, log):
    half, base = 1000, a["baseline_ms"]
    t = np.arange(-half, half + 1)
    win = (t >= 0) & (t <= 500)
    n_ch = cfg["n_channels"]
    per_block, pooled = {}, {c: [] for c in range(n_ch)}
    for b in blocks:
        x, ok = _lfp(cfg, b, cache_dir)
        xf = L.butter_filter(x, [None, 40], cfg["lfp_fs"], a["filter_order"])
        tr = P.epochs(xf, ok, ev.loc[ev["block"] == b.block, "on_ms"].to_numpy(), half, base)
        for c in range(n_ch):
            tt = P.reject_by_sd(tr[:, c], a["reject_sd"])
            pooled[c].append(tt)
            per_block.setdefault(c, []).append(tt.mean(0))
        log(f"  channel pick: {b.name}")
    rows = []
    for c in range(n_ch):
        tt = np.concatenate(pooled[c])
        m, sem = tt.mean(0), tt.std(0) / np.sqrt(len(tt))
        avgs = np.stack(per_block[c])[:, win]
        r = np.corrcoef(avgs)[np.triu_indices(len(avgs), 1)] if len(avgs) > 1 else np.array([np.nan])
        rows.append({"ch": c + 1, "snr": np.max(np.abs(m[win]) / sem[win]), "r_blocks": np.median(r),
                     "p2p_uv": np.ptp(m[win]), "n": len(tt)})
    sc = pd.DataFrame(rows)
    sc["score"] = sc["snr"] * sc["r_blocks"].clip(lower=0)
    return sc, int(sc.loc[sc["score"].idxmax(), "ch"])


# ----------------------------------------------------------------------------- spikes

def saccade_psth(cfg, blocks, a, run: Run, cache_dir=None, log=print):
    if not a["sort_tag"]:
        raise AnalysisError("saccade_psth: set sort_tag")
    groups, bin_s = a["groups"], a["bin_s"]
    pad = a["head_pad_ms"] * FS_OE / 1000
    per = {w: {"type": {g: [] for g in groups}, "head": {}} for w in a["windows_s"]}
    used, used_imu, units = [], [], {}
    for b in blocks:
        t, u = SP.pooled_spike_samples(b, a["sort_tag"], a["unit_labels"])
        if t is None:
            run.note(f"{b.name}: no sort '{a['sort_tag']}', left out")
            continue
        units[b.name] = u
        run.input(SP.sort_dir(b, a["sort_tag"]) / "spike_times.npy", b.saccade_csv)
        ev = _sacc(cfg, b, a)
        imu = I.head_speed(b, "arena_ttl", a["imu_require_full"]) if a["head_split"] else None
        used.append(b.name)
        if imu is not None:
            used_imu.append(b.name)
            mov = imu[0][imu[1] > a["head_moving_dps"]]
        for g in groups:
            e = ev[ev["group"] == g]
            on, off = e["on_ms"].to_numpy() * 20, e["off_ms"].to_numpy() * 20   # ms -> OE samples
            for w in a["windows_s"]:
                c, centres = P.psth_counts(t, on, w, bin_s, FS_OE)
                per[w]["type"][g].append(c)
                if imu is not None:
                    inside = (imu[0][0] <= on) & (off <= imu[0][-1])
                    for i in np.nonzero(inside)[0]:
                        lo, hi = np.searchsorted(mov, [on[i] - pad, off[i] + pad])
                        per[w]["head"].setdefault((g, "head" if hi > lo else "still"), []).append(c[i])
        log(f"  saccade_psth: {b.name}")
    note = (f"{', '.join(a['unit_labels'])} units summed; artifact spikes dropped; {bin_s * 1000:g} ms bins, "
            f"{a['smooth_sd_bins'] * bin_s * 1000:g} ms Gaussian smoothing; band = SEM")
    summary = {"blocks": used, "blocks_imu": used_imu, "units": units}
    curves_out = {}
    for w in a["windows_s"]:
        tag = f"pm{w:g}s"
        edges = np.arange(-w, w + bin_s / 2, bin_s)
        centres = edges[:-1] + bin_s / 2
        curves = []
        for g in groups:
            c = np.concatenate(per[w]["type"][g]) if per[w]["type"][g] else np.zeros((0, len(centres)))
            m, e = P.rate_curve(c, bin_s, a["smooth_sd_bins"])
            curves.append((g, m, e, len(c)))
            curves_out[f"{tag}_{g}_mean"], curves_out[f"{tag}_{g}_sem"] = m, e
        F.traces_one_axis(curves, centres, run.path(f"saccade_types_{tag}.png"),
                          f"{cfg['animal']}, saccade-triggered population rate\n{', '.join(used)}\n{note}",
                          "population rate (spikes/s)", lw=1.3, hline=False)
        summary[f"n_by_type_{tag}"] = {g: n for g, _, _, n in curves}
        if a["head_split"]:
            panels = []
            for g in groups:
                lines = []
                for h, col, hn in (("still", "C0", "head still"), ("head", "C3", "head moving")):
                    c = per[w]["head"].get((g, h), [])
                    m, e = P.rate_curve(np.array(c).reshape(-1, len(centres)), bin_s, a["smooth_sd_bins"]) if len(c) \
                        else (np.full(len(centres), np.nan),) * 2
                    lines.append((hn, col, m, e, len(c)))
                    curves_out[f"{tag}_{g}_{h}_mean"], curves_out[f"{tag}_{g}_{h}_sem"] = m, e
                panels.append((g, lines))
            F.head_split(panels, centres, run.path(f"head_movement_{tag}.png"),
                         f"Head moving = |gyro| > {a['head_moving_dps']:g} °/s within {a['head_pad_ms']} ms of the "
                         f"saccade; {', '.join(used_imu)}; {note}")
            summary[f"n_by_head_{tag}"] = {f"{g}_{h}": len(v) for (g, h), v in per[w]["head"].items()}
    np.savez(run.path("curves.npz"), **curves_out)
    run.path("summary.json").write_text(json.dumps(summary, indent=1))
    run.count(**{k: v for k, v in summary.items() if k.startswith("n_by")})
    return summary


# ----------------------------------------------------------------------------- spectral states

def _eye(b: Block, side: str, col: str):
    from eye_tracking_system_tools.analysis.eye_trace_io import resolve_eye_csv
    p = resolve_eye_csv(b.analysis, side).path
    d = pd.read_csv(p, usecols=["ms_axis", col])
    d = d[np.isfinite(d["ms_axis"])]
    return d["ms_axis"].to_numpy(float), d[col].to_numpy(float), p


def spectral_states(cfg, blocks, a, run: Run, cache_dir=None, log=print):
    sp_ = S.StateParams(**a["state"])
    main = S.SpectrumParams(fs=cfg["lfp_fs"], **a["main"])
    ctl = S.SpectrumParams(fs=cfg["lfp_fs"], **a["controls"])
    keys = ("saccade", "pupil")
    sets = ("all", "clean", "still")
    psd_main = {k: {s: [] for s in ("low", "high")} for k in keys}
    psd_ctl = {r: {k: {s: {v: [] for v in sets} for s in ("low", "high")} for k in keys} for r in a["references"]}
    ref_head = {r: {"still": [], "moving": []} for r in a["references"]}
    counts, states, epoch_rows = {}, {}, []
    tl_block = a["timeline_block"] or blocks[0].block
    for b in blocks:
        x, ok = _lfp(cfg, b, cache_dir)
        n = x.shape[1]
        ev = E.saccade_events(b, a["pair_onset"], a["pair_requires_both"])
        strikes = E.strikes_ms(b, cfg["arena_camera"])
        kphi = {}
        for side in ("left", "right"):
            t, v, p = _eye(b, side, "k_phi")
            kphi[side] = (t, v)
            run.input(p)
        tp, vp, _ = _eye(b, sp_.pupil_eye, sp_.pupil_col)
        st = S.block_states(n, ok, ev["on_ms"].to_numpy(), strikes, kphi, (tp, vp), sp_)
        states[b.block] = st
        _inputs(run, b, cfg=cfg, cache_dir=cache_dir)
        if b.block == tl_block:
            F.state_timeline(st, b.block, run.path(f"states_timeline_block{b.block}.png"), sp_.dt_ms, sp_)
        sd = L.robust_sd(x, ok)
        for k in keys:
            for s in ("low", "high"):
                r, nw, _, _ = S.window_spectra(x, st[k][s], sp_.dt_ms, sd, main, ("all",))
                psd_main[k][s].append(r["all"])
                dur = sum(e - a0 for a0, e in st[k][s]) * sp_.dt_ms / 1000
                epoch_rows.append({"block": b.block, "state_def": k, "state": s, "epochs": len(st[k][s]),
                                   "seconds": round(dur), "windows": nw["all"]})
        busy = S.busy_mask(n, ev[["on_ms", "off_ms"]].to_numpy())
        hs = I.head_speed(b, "ms_axis", a["imu_require_full"])
        head = I.head_speed_per_ms(*hs, n) if hs is not None else np.full(n, np.nan, np.float32)
        hmax = S.head_window_max(head, ctl.win_ms, ctl.margin_ms)
        for ref in a["references"]:
            xr = x if ref == "raw" else L.common_average(x, a["car_exclude"])
            sdr = sd if ref == "raw" else L.robust_sd(xr, ok)
            for k in keys:
                for s in ("low", "high"):
                    r, nw, mov, hmed = S.window_spectra(xr, st[k][s], sp_.dt_ms, sdr, ctl, sets, busy, hmax, head)
                    for v in sets:
                        psd_ctl[ref][k][s][v].append(r[v])
                    counts[(ref, b.block, k, s)] = {**nw, "head_moving_frac": mov, "head_median_dps": hmed}
            rr, rn = S.head_reference(xr, ok, st["valid"], sp_.dt_ms, sdr, head, hmax, busy, ctl)
            for v in rr:
                ref_head[ref][v].append(rr[v])
            counts[(ref, b.block, "head_ref")] = rn
        log(f"  spectral_states: {b.name}")
        del x

    fm, fc = S.freqs(main.win_ms, main.fs), S.freqs(ctl.win_ms, ctl.fs)
    psd_main = {k: {s: np.stack(v) for s, v in d.items()} for k, d in psd_main.items()}
    ids = [b.block for b in blocks]
    ep = pd.DataFrame(epoch_rows)
    ep.to_csv(run.path("epochs_summary.csv"), index=False)
    bands_rows = []
    for k in keys:
        mins = [ep[(ep.state_def == k) & (ep.state == s)]["seconds"].sum() / 60 for s in ("low", "high")]
        for ch in a["channels"]:
            F.psd_states(psd_main[k]["low"][:, ch - 1], psd_main[k]["high"][:, ch - 1], fm, k, ch,
                         main.bands, mins, run.path(f"psd_{k}_ch{ch}.png"))
            bands_rows += S.band_table(psd_main[k]["high"][:, ch - 1], psd_main[k]["low"][:, ch - 1], fm,
                                       main.bands, ids, {"state": k, "ch": ch})
        r = 10 * np.log10(psd_main[k]["high"] / psd_main[k]["low"])
        F.psd_all_channels([("difference, mean over blocks", r)], fm, k, run.path(f"psd_{k}_all_channels.png"))
    pd.DataFrame(bands_rows).to_csv(run.path("bands.csv"), index=False)

    labels = {"all": "all windows", "clean": f"no saccade within {ctl.margin_ms} ms",
              "still": f"... and head still (< {ctl.still_dps:g}°/s)"}
    cbands = tuple(bd for bd in ctl.bands if bd[1] >= 4)
    out = {"freq_main": fm, "freq_controls": fc}
    for ref in a["references"]:
        d = run.path(f"controls_{ref}")
        d.mkdir()
        P_ = {k: {s: {v: np.stack(vv) for v, vv in sd_.items()} for s, sd_ in kd.items()}
              for k, kd in psd_ctl[ref].items()}
        RH = {v: np.stack(vv) for v, vv in ref_head[ref].items()}
        rows = []
        for k in keys:
            sets_lohi = {v: (P_[k]["low"][v], P_[k]["high"][v]) for v in sets}
            for ch in a["channels"]:
                cnt = {v: tuple(sum(counts[(ref, bb, k, s)][v] for bb in ids) for s in ("low", "high"))
                       for v in sets}
                F.psd_controls(sets_lohi, RH, cnt, k, ch, fc, cbands, labels, d / f"controls_{k}_ch{ch}.png")
                for v in sets:
                    rows += S.band_table(P_[k]["high"][v][:, ch - 1], P_[k]["low"][v][:, ch - 1], fc, cbands, ids,
                                         {"state": k, "ch": ch, "windows": v})
            mats = [(labels[v], 10 * np.log10(P_[k]["high"][v] / P_[k]["low"][v])) for v in ("clean", "still")]
            mats.append(("reference: head moving vs still", 10 * np.log10(RH["moving"] / RH["still"])))
            F.psd_all_channels(mats, fc, k, d / f"controls_{k}_all_channels.png", fmin=4)
            for s in ("low", "high"):
                for v in sets:
                    out[f"{ref}_{k}_{s}_{v}"] = P_[k][s][v]
        for ch in a["channels"]:
            rows += S.band_table(RH["moving"][:, ch - 1], RH["still"][:, ch - 1], fc, cbands, ids,
                                 {"state": "head_ref", "ch": ch, "windows": "moving_vs_still"})
        for v in RH:
            out[f"{ref}_head_{v}"] = RH[v]
        pd.DataFrame(rows).to_csv(d / "bands.csv", index=False)
    for k in keys:
        for s in ("low", "high"):
            out[f"main_{k}_{s}"] = psd_main[k][s]
    np.savez(run.path("spectra.npz"), blocks=np.array(ids), **out)
    cnt_rows = [{"reference": r, "block": bb, "state_def": k, "state": s, **v}
                for (r, bb, k, s), v in ((key, v) for key, v in counts.items() if len(key) == 4)
                if s in ("low", "high")]
    cnt_rows += [{"reference": key[0], "block": key[1], "state_def": "head_reference", **counts[key]}
                 for key in counts if key[2] == "head_ref"]
    pd.DataFrame(cnt_rows).to_csv(run.path("window_counts.csv"), index=False)
    run.count(epochs_seconds={f"{k}_{s}": int(ep[(ep.state_def == k) & (ep.state == s)]["seconds"].sum())
                              for k in keys for s in ("low", "high")})
    return pd.DataFrame(bands_rows)


# ----------------------------------------------------------------------------- bug appearance

def _bug_epochs(cfg, ev, ch, lock, pre, post, nperseg, step, a, cache_dir):
    fs = cfg["lfp_fs"]
    sos = butter(3, a["band"], btype="band", fs=fs, output="sos")
    half = nperseg // 2
    nb = 4000 if pre >= 5000 else 1000
    lfp_, spec, raws, keep, f = [], [], [], [], None
    for bid, g in ev.groupby("block"):
        b = g["_block"].iloc[0]
        x, ok = _lfp(cfg, b, cache_dir)
        raw = x[ch - 1].astype(float)
        filt = sosfiltfilt(sos, raw)
        n = len(raw)
        for i, r in g.iterrows():
            s0, b0 = int(round(r[lock])), int(round(r["bug_ms"]))
            lo, hi = s0 - pre - half, s0 + post + half
            if lo < 0 or hi > n or b0 - a["iti_ms"] - half < 0 or not ok[lo:hi].all():
                continue
            y = filt[s0 - pre:s0 + post]
            y = y - y[:nb].mean()
            f, _, p = spectrogram(raw[lo:hi], fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg - step,
                                  detrend="constant")
            _, _, pb = spectrogram(raw[b0 - a["iti_ms"] - half:b0 + half], fs=fs, window="hann",
                                   nperseg=nperseg, noverlap=nperseg - step, detrend="constant")
            lfp_.append(y)
            raws.append(raw[lo:hi])
            spec.append(10 * (np.log10(p) - np.log10(pb).mean(1, keepdims=True)))
            keep.append(i)
    t_spec = np.arange(len(spec[0][0])) * step / fs - pre / fs
    return np.array(lfp_), np.array(spec), f, t_spec, ev.loc[keep], np.mean(raws, 0)


def bug_saccade_lfp(cfg, blocks, a, run: Run, cache_dir=None, log=print):
    fs = cfg["lfp_fs"]
    rows = []
    for b in blocks:
        s = E.saccade_events(b, a["pair_onset"], a["pair_requires_both"])
        t = E.first_large_saccade_per_trial(b, s, a["top_frac"], cfg["arena_camera"])
        if len(t):
            rows.append(t.assign(_block=[b] * len(t)))
        _inputs(run, b, cfg=cfg, cache_dir=cache_dir)
    ev = pd.concat(rows, ignore_index=True)
    pre, post, nps, stp = a["pre_ms"], a["post_ms"], a["nperseg"], a["step"]
    summary = {}
    for ch in a["channels"]:
        lfp_, spec, f, ts, used, mraw = _bug_epochs(cfg, ev, ch, "sacc_ms", pre, post, nps, stp, a, cache_dir)
        F.bug_lock(used, "sacc_ms", lfp_, spec, f, ts, run.path(f"bug_first_large_saccade_ch{ch}.png"), ch, fs,
                   pre, post, a["fmin"], a["fmax"], f"dB re {a['iti_ms'] / 1000:g} s before bug appeared")
        _, _, pm = spectrogram(mraw, fs=fs, window="hann", nperseg=nps, noverlap=nps - stp, detrend="constant")
        mb = a["mean_spec_baseline_ms"]
        bsel = (ts >= mb[0] / fs) & (ts <= mb[1] / fs)
        lp = np.log10(pm)
        F.bug_lock(used, "sacc_ms", lfp_, (10 * (lp - lp[:, bsel].mean(1, keepdims=True)))[None], f, ts,
                   run.path(f"bug_first_large_saccade_ch{ch}_spectrogram_of_mean.png"), ch, fs, pre, post,
                   a["fmin"], a["fmax"], f"dB re {mb[0] / 1000:g} to {mb[1] / 1000:g} s (spectrogram of the mean LFP)",
                   what=", spectrogram of the mean")
        used.drop(columns="_block").assign(latency_s=(used["sacc_ms"] - used["bug_ms"]) / 1000).to_csv(
            run.path(f"events_used_ch{ch}.csv"), index=False)
        summary[f"ch{ch}_trials"] = len(used)
        summary[f"ch{ch}_trials_available"] = len(ev)
        if a["catch_trials"]:
            hits = ev[ev["hit_ms"].notna()]
            for lock, name, head, p0, p1 in (("sacc_ms", "first_large_saccade", "Catch trials, first large saccade", pre, post),
                                             ("hit_ms", "strike", "Catch trials, locked to the strike", 20000, 5000)):
                l2, s2, f2, t2, u2, _ = _bug_epochs(cfg, hits, ch, lock, p0, p1, nps, stp, a, cache_dir)
                F.bug_lock(u2, lock, l2, s2, f2, t2, run.path(f"catch_trials_{name}_ch{ch}.png"), ch, fs, p0, p1,
                           a["fmin"], a["fmax"], f"dB re {a['iti_ms'] / 1000:g} s before bug appeared", title=head)
                summary[f"ch{ch}_catch_{name}"] = len(u2)
            hits.drop(columns="_block").to_csv(run.path(f"catch_trials_events_ch{ch}.csv"), index=False)
        z = a["zoom"]
        far = ev[(ev["sacc_ms"] - ev["bug_ms"]) > z["min_bug_lead_ms"]]
        for sub, tag, extra in ((ev, "", ""), (far, f"_bug_over_{z['min_bug_lead_ms'] // 1000}s_before",
                                               f", bug > {z['min_bug_lead_ms'] / 1000:g} s before")):
            l3, s3, f3, t3, u3, _ = _bug_epochs(cfg, sub, ch, "sacc_ms", z["pre_ms"], z["post_ms"], z["nperseg"],
                                                z["step"], a, cache_dir)
            F.bug_lock(u3, "sacc_ms", l3, s3, f3, t3, run.path(f"bug_first_large_saccade_ch{ch}_zoom_pre{z['pre_ms'] // 1000}s{tag}.png"),
                       ch, fs, z["pre_ms"], z["post_ms"], a["fmin"], a["fmax"],
                       f"dB re {a['iti_ms'] / 1000:g} s before bug appeared", what=f", zoom{extra}", spec_win=z["nperseg"])
            summary[f"ch{ch}_zoom{tag}"] = len(u3)
        log(f"  bug_saccade_lfp: ch {ch}, {len(used)} of {len(ev)} trials")
    run.path("summary.json").write_text(json.dumps(summary, indent=1))
    run.count(**summary)
    return summary


# ----------------------------------------------------------------------------- event rate

def peri_event_rate(cfg, blocks, a, run: Run, cache_dir=None, log=print):
    w, bw = a["window_ms"], a["bin_ms"]
    locks = {k: [] for k in a["locks"]}
    trials = []
    for b in blocks:
        p = b.analysis / "saccades" / ("saccade_synced.csv" if a["table"] == "synced" else "saccade_events.csv")
        run.input(p, b.sync_csv, b.arena / "trials_data.csv", b.arena / "screen_touches.csv")
        s = pd.read_csv(p)
        s = s[(s["eye"] == a["eye"]) & (~s["bad_detections"].astype(bool))]
        t = s["saccade_on_ms"].to_numpy()
        ev = E.arena_events(b, cfg["arena_camera"])
        if not len(ev):
            continue
        for k in a["locks"]:
            sel = ev[ev["kind"].str.startswith("strike")] if k == "strike" else ev[ev["kind"] == k]
            ms = sel["ms"].to_numpy(float)
            ms = ms[np.isfinite(ms)]
            r, c = P.event_rate_around(t, ms, w, bw)
            locks[k].append(r)
            if k == "trial_start":
                for _, e in sel[np.isfinite(sel["ms"].astype(float))].iterrows():
                    d = t - e["ms"]
                    first = d[(d > 0) & (d < 1500)]
                    trials.append(dict(block=b.block, trial=e["trial"], ms=e["ms"],
                                       first_sacc_ms=first.min() if len(first) else np.nan,
                                       n_pre=int(((d > -1500) & (d < 0)).sum()), n_post=int(((d > 0) & (d < 1500)).sum())))
    names = {"trial_start": ("bugs appear", "#555555"), "strike": ("strike", "#1a9e3a")}
    panels = [(names.get(k, (k,))[0], np.concatenate(v), names.get(k, (k, "k"))[1]) for k, v in locks.items()]
    which = ("binocular saccades (the table holds concurrent pairs only), timed by the "
             f"{'right' if a['eye'] == 'R' else 'left'} eye") if a["table"] == "synced" else f"eye {a['eye']}, all saccades"
    F.event_rate(panels, c, run.path("peri_event_saccade_rate.png"), "saccades / s",
                 f"{cfg['animal']}, {_blocks_line(blocks)}: {which}")
    np.savez(run.path("rates.npz"), centres_s=c, **{k: np.concatenate(v) for k, v in locks.items()})
    pd.DataFrame(trials).to_csv(run.path("trial_onsets.csv"), index=False)
    summary = {k: len(np.concatenate(v)) for k, v in locks.items()}
    run.path("summary.json").write_text(json.dumps(summary, indent=1))
    run.count(**summary)
    return summary


ANALYSES = {"saccade_lfp": saccade_lfp, "saccade_psth": saccade_psth, "spectral_states": spectral_states,
            "bug_saccade_lfp": bug_saccade_lfp, "peri_event_rate": peri_event_rate}
README = {
    "saccade_lfp": "Saccade-triggered LFP: the saccade types on one axis per channel and window, mean ± SEM.",
    "saccade_psth": "Saccade-triggered population spike rate by saccade type, and head moving vs still.",
    "spectral_states": "Eye-defined states (saccade rate, pupil) and the LFP spectrum inside them, with controls "
                       "(no saccade nearby, head still, common-average reference) and the head-movement reference.",
    "bug_saccade_lfp": "LFP and spectrogram around the first large saccade after each bug appears; catch trials; zoom.",
    "peri_event_rate": "Saccade rate around bug appearance and around strikes.",
}


def _build_one(args):
    cfg, b, cache_dir = args
    return str(L.build_cache(b, cfg["n_channels"], cfg["lfp_fs"], cache_dir, log=lambda *_: None))


def build_caches(cfg, blocks, cache_dir=None, log=print):
    todo = [b for b in blocks if not L.cache_path(b, cfg["lfp_fs"], cache_dir).exists()]
    if not todo:
        return
    log(f"building the LFP cache for {len(todo)} block(s), {cfg['workers']} at a time")
    with ProcessPoolExecutor(max_workers=max(1, cfg["workers"])) as ex:
        for p in ex.map(_build_one, [(cfg, b, cache_dir) for b in todo]):
            log(f"  {p}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m eye_tracking_system_tools.ephys_analysis",
                                 description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="+", help="run only these analyses (default: every one in the config)")
    ap.add_argument("--tag", help="run tag (default: the config's)")
    ap.add_argument("--results-root", help="override the config's results_root")
    ap.add_argument("--cache-dir", help="keep LFP caches here instead of in the block folders")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--dry-run", action="store_true", help="check the inputs and say where results go")
    ap.add_argument("--cache-only", action="store_true", help="only build the blocks' LFP caches")
    args = ap.parse_args(argv)
    cfg = C.load(args.config, tag=args.tag, results_root=args.results_root, workers=args.workers)
    blocks = blocks_from_config(cfg)
    names = args.only or list(cfg["analyses"])
    for n in names:
        if n not in cfg["analyses"]:
            raise AnalysisError(f"'{n}' isn't in {args.config}")
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if args.cache_only:
        build_caches(cfg, blocks, cache_dir)
        return 0
    dirs = {n: run_dir(cfg, n, cfg["tag"]) for n in names}
    missing = [str(p) for b in blocks for p in (b.sync_csv, b.saccade_csv) if not p.exists()]
    print(f"{len(blocks)} blocks ({_blocks_line(blocks)}); analyses: {', '.join(names)}")
    for n, d in dirs.items():
        print(f"  {n} -> {d}")
    if missing:
        raise AnalysisError("missing inputs:\n  " + "\n  ".join(missing))
    if args.dry_run:
        return 0
    if any(n != "peri_event_rate" and n != "saccade_psth" for n in names):
        build_caches(cfg, blocks, cache_dir)
    for n in names:
        run = Run(dirs[n], n, cfg, cfg["analyses"][n])
        run.count(blocks=[b.name for b in blocks])
        ANALYSES[n](cfg, blocks, cfg["analyses"][n], run, cache_dir)
        print(f"{n}: {run.finish(README[n] + chr(10) * 2 + 'Blocks: ' + _blocks_line(blocks) + '.')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
