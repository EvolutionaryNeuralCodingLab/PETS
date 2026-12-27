"""Stage 2 on one sample block: both tables, the counts, how much the Kerr reference changes them, and the
share of movements a second method confirms (dark pupil found straight in the video; its pickles come from
development/saccade_count_check/dark_pupil.py on the branch ephys_analysis).

PYTHONPATH=src:tests python development/new_saccade_detector/run_block.py PV_288 [folder with ind_*.pkl]
Tables go to outputs/new_saccade_detector/, which git ignores. The blocks are only read."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import old_detector_fingerprint as old
from eye_tracking_system_tools.analysis import eye_movements as em

animal = sys.argv[1]; pickles = Path(sys.argv[2]) if len(sys.argv) > 2 else None
s = em.load_settings(); r = old.detect(animal); out = old.REPO / "outputs/new_saccade_detector"; out.mkdir(parents=True, exist_ok=True)
m, samples = em.find_block_movements(r.left, r.right, s)
m.to_pickle(out / f"{animal}_movements.pkl"); samples.to_pickle(out / f"{animal}_samples.pkl")
minutes = (r.left.ms_axis.iloc[-1] - r.left.ms_axis.iloc[0]) / 6e4


def counts(x):
    f = x[x.crosses_threshold]; q = x[~x.crosses_threshold]
    return dict(fast=len(f), fast_1deg=(f.size_deg >= 1).sum(), slow=len(q), slow_1deg=(q.size_deg >= 1).sum())


def moved_reference(x, dx, dy):
    """The Kerr angles again, as BlockSync.kerr makes them, with the reference point moved."""
    f = em.pixels_per_radian(x); ok = x.k_phi.notna()
    cx, cy, w = x.center_x.to_numpy(float), x.center_y.to_numpy(float), x.ratio2.to_numpy(float)
    rx = np.nanmedian(cx - f * np.sin(np.radians(x.k_phi)))
    ry = np.nanmedian(cy - f * np.cos(np.radians(x.k_phi)) * np.sin(np.radians(x.k_theta)))
    def angles(ax, ay):
        g = np.isfinite(w); scale = np.nansum(np.sqrt(1 - w[g] ** 2) * np.hypot(cx[g] - ax, cy[g] - ay)) / np.sum(1 - w[g] ** 2)
        with np.errstate(invalid="ignore"):
            p = np.arcsin((cx - ax) / scale); return np.degrees(p), np.degrees(np.arcsin((cy - ay) / (np.cos(p) * scale))), scale
    p0, t0, f0 = angles(rx, ry)
    p, t, f1 = angles(rx + dx, ry + dy)
    return x.assign(k_phi=p, k_theta=t), f0 / f1, np.nanmax(np.abs(p0 - x.k_phi))


print("=====", animal, round(minutes, 1), "minutes")
for eye, x in (("L", r.left), ("R", r.right)):
    a = m[m.eye == eye]; f = a[a.crosses_threshold]; c0 = counts(a)
    print(f"\n{eye}: per minute", {k: round(v / minutes, 1) for k, v in c0.items()})
    print("  of fast: with buildup", f"{(f.buildup_frames > 0).mean():.0%}, with deceleration {(f.deceleration_frames > 0).mean():.0%}; the limit cut the start {f.buildup_limited.mean():.1%}, the end {f.deceleration_limited.mean():.1%}; joined over a slow frame {(f.joined_over > 0).mean():.1%}; one fast frame only {(f.fast_frames == 1).mean():.0%}")
    c = a[a.continues_last]; print(f"  slow movements that carry on from the fast one before, same way: {len(c)} = {len(c) / len(f):.1%} of fast ones, median {c.size_deg.median():.1f} deg")
    e = r.all_saccades[r.all_saccades.eye == eye]
    fast_rows = np.zeros(len(x), int)
    for k, (i, j) in enumerate(zip(f.start_row, f.end_row), 1): fast_rows[i : j + 1] = k
    hit = np.array([fast_rows[i : j + 1].max() > 0 for i, j in zip(e.saccade_start_ind, e.saccade_end_ind)]); got = set()
    for i, j in zip(e.saccade_start_ind, e.saccade_end_ind): got |= set(fast_rows[i : j + 1])
    print(f"  old marks {len(e)}, touching a new fast movement {hit.mean():.1%}; new fast movements with no old mark {1 - len(got - {0}) / len(f):.1%}")
    for d in (10, 20):
        z = [moved_reference(x, d * np.cos(w), d * np.sin(w)) for w in np.arange(8) * np.pi / 4]
        assert z[0][2] < 0.05, z[0][2]  # the unmoved reference gives the saved angles back
        q = pd.DataFrame([counts(em.find_movements(y[0], s)[0]) for y in z]) / minutes
        print(f"  Kerr reference {d} px off: angles x{min(y[1] for y in z):.2f} to x{max(y[1] for y in z):.2f};", "; ".join(f"{k} {q[k].min():.0f} to {q[k].max():.0f}" for k in q))
    if pickles is None: continue
    I = pd.read_pickle(pickles / f"ind_{animal}_{eye}.pkl"); v = x.eye_frame.to_numpy(float); n = len(x)
    V = I[["bx", "by"]].to_numpy(float)[np.clip(np.nan_to_num(v), 0, len(I) - 1).astype(int)]; V[np.isnan(v)] = np.nan
    C = x[["center_x", "center_y"]].to_numpy(float)
    def mean(Z, i, ks):
        with np.errstate(invalid="ignore"): 
            import warnings; warnings.simplefilter("ignore"); return np.nanmean([Z[np.clip(i + k, 0, n - 1)] for k in ks], 0)
    for name, b, back, on in (("fast", f, (0,), (0,)), ("slow", a[~a.crosses_threshold], (-2, -1, 0), (0, 1, 2))):
        t = []
        for lo, hi in ((0, .5), (.5, .75), (.75, 1), (1, 2), (2, 99)):
            k = b[(b.size_deg >= lo) & (b.size_deg < hi)]; i, j = k.before_row.to_numpy(int), k.end_row.to_numpy(int)
            if len(k) < 10: t.append(f"{lo}-{hi}: n {len(k)}"); continue
            u = mean(C, j, on) - mean(C, i, back)
            def share(off):
                w = mean(V, (j + off) % n, on) - mean(V, (i + off) % n, back); g = (w * u).sum(1) / (u**2).sum(1); g = g[np.isfinite(g)]; return ((g > .5) & (g < 1.5)).mean()
            t.append(f"{lo}-{hi}: n {len(k)}, {share(0):.0%} (chance {share(3000):.0%})")
        print(f"  {name}, confirmed by the video, by size in deg |", " | ".join(t))
