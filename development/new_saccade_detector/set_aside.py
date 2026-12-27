"""Stage 3 on one sample block: what is set aside and why, whether broken saccades are bridged rightly,
and whether what stays is confirmed by the video better than what goes.

PYTHONPATH=src:tests python development/new_saccade_detector/set_aside.py PV_288 <folder with ind_*.pkl>"""
import sys, warnings; warnings.simplefilter("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import known_movements as known, old_detector_fingerprint as old
from eye_tracking_system_tools.analysis import eye_movements as em

animal = sys.argv[1]; pickles = Path(sys.argv[2]); s = em.load_settings(); r = old.detect(animal)
m, samples = em.find_block_movements(r.left, r.right, s); out = old.REPO / "outputs/new_saccade_detector"; out.mkdir(parents=True, exist_ok=True)
m.to_pickle(out / f"{animal}_movements.pkl"); samples.to_pickle(out / f"{animal}_samples.pkl")
minutes = (r.left.ms_axis.iloc[-1] - r.left.ms_axis.iloc[0]) / 6e4; eyes = {"L": r.left, "R": r.right}
print("=====", animal)
first = m.reason.str.split(";").str[0].replace("", "good"); fast = np.where(m.crosses_threshold, "fast", "slow")
print((pd.crosstab([m.quality, first], [m.eye, fast], margins=True) / minutes).round(1).to_string())
print("failing each test, any order, per minute per eye:", {k: round(m[k].sum() / minutes / 2, 1) for k in ("near_gap", "no_real_size", "pupil_size_jump", "undone", "undoes_the_last", "below_trust_limit")})
for k, vs in (("near_gap_frames", (1, 2, 3, 5)), ("pupil_change_per_frame", (.05, .08, .12)), ("undone_share", (.3, .5, .7))):
    import dataclasses
    z = [em.set_aside(m, dataclasses.replace(s, **{k: v})) for v in vs]
    print(f"  good per minute per eye, if {k} is", {v: f"fast {(q.counted & q.crosses_threshold).sum() / minutes / 2:.0f}, slow {(q.counted & ~q.crosses_threshold).sum() / minutes / 2:.0f}" for v, q in zip(vs, z)})

# known saccades broken on purpose: one of their frames is lost
R = np.random.default_rng(5)
for eye, x in eyes.items():
    spots, _ = known.quiet_spots(x, s); spots = spots[R.permutation(len(spots))[:200]]
    y, truth = known.inject(x, spots, known.shapes()["saccade 2-15 deg, smooth"]); lose = []
    for _, a, b, _ in truth: lose.append(R.integers(a, b + 1))
    y.loc[lose, ["k_phi", "k_theta", "center_x", "center_y"]] = np.nan
    f = em.set_aside(em.find_movements(y, s)[0], s); z = []
    for (_, a, b, size), l in zip(truth, lose):
        h = f[(f.end_row >= a) & (f.start_row <= b)]; ok = h[h.bridged]
        z.append((abs(size), len(ok) > 0, len(ok) and ok.size_deg.iloc[0] / abs(size), len(h), len(ok) and ok.counted.iloc[0], "end" if l in (a, b) else "inside"))
    z = pd.DataFrame(z, columns="size bridged share n counted where".split()); g = z[z.bridged]
    # and a still eye that loses a frame: nothing may be bridged
    q = x.copy(); q.loc[spots, ["k_phi", "k_theta", "center_x", "center_y"]] = np.nan; false = em.find_movements(q, s)[0]
    before = em.find_movements(x, s)[0].bridged.sum()
    print(f"{eye}: known saccades with one frame lost: {len(z)}, bridged {z.bridged.mean():.0%} (frame lost inside {z[z['where'] == 'inside'].bridged.mean():.0%}, first or last frame {z[z['where'] == 'end'].bridged.mean():.0%}), size {g.share.astype(float).median():.2f} ({g.share.astype(float).quantile(.1):.2f} to {g.share.astype(float).quantile(.9):.2f}), counted {g.counted.astype(bool).mean():.0%} | frame lost from a still eye {len(spots)}, bridged {false.bridged.sum() - before}")

for eye, x in eyes.items():
    I = pd.read_pickle(pickles / f"ind_{animal}_{eye}.pkl"); v = x.eye_frame.to_numpy(float)
    V = I[["bx", "by"]].to_numpy(float)[np.clip(np.nan_to_num(v), 0, len(I) - 1).astype(int)]; V[np.isnan(v)] = np.nan
    def share(b):
        i, j = b.before_row.to_numpy(int), b.end_row.to_numpy(int); u = b[["d_x_px", "d_y_px"]].to_numpy(float)
        g = ((V[j] - V[i]) * u).sum(1) / (u**2).sum(1); k = np.isfinite(g); return g, (f"{((g[k] > .5) & (g[k] < 1.5)).mean():.0%} of {k.sum()}" if k.sum() else "none")
    a = m[(m.eye == eye) & m.crosses_threshold & (m.size_deg >= 1)]
    print(f"{eye}: fast ones of 1 deg or more confirmed by the video |", " | ".join(f"{n}: {share(b)[1]}" for n, b in (("good", a[a.counted]), ("beside a gap", a[a.near_gap]), ("pupil size jumps", a[a.pupil_size_jump & ~a.near_gap]), ("undone or undoing", a[(a.undone | a.undoes_the_last) & ~a.near_gap & ~a.pupil_size_jump]), ("bridged", a[a.bridged]))))
    a = m[(m.eye == eye) & m.bridged]; g, _ = share(a)
    print("   bridged:", ", ".join(f"{q.size_deg:.1f} deg {q.quality} video x{w:.2f}" for q, w in zip(a.itertuples(), g)))
