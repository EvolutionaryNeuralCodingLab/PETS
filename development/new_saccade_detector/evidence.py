"""Stage 5 on one sample block, on the traces with the camera's motion taken out (run clean_traces.py and check_cleaning.py first): sizes, speeds, phases, the old marks
sorted, what each limit does, and what cleaning and filling changed. Writes <animal>_evidence.json.
PYTHONPATH=src:tests python development/new_saccade_detector/evidence.py PV_288"""
import dataclasses, json, multiprocessing, sys, warnings; warnings.simplefilter("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import old_detector_fingerprint as old
from clean_traces import camera, clean, turn_to_trace
from eye_tracking_system_tools.analysis import eye_movement_kinds as kinds, eye_movements as em
from eye_tracking_system_tools.analysis.camera_motion import with_stored_correction
from eye_tracking_system_tools.analysis.head_turn import load_head

animal = sys.argv[1]; s = em.load_settings(); r = old.detect(animal); head = load_head(old.block_path(animal)); stored = {"L": r.left, "R": r.right}; eyes = clean(animal)
OUT = old.REPO / "outputs/new_saccade_detector"; minutes = (r.left.ms_axis.iloc[-1] - r.left.ms_axis.iloc[0]) / 6e4; J = {"animal": animal, "minutes": minutes}
def run(job): k = dict(job); t = stored if k.pop("stored", False) else eyes; return kinds.find_and_name(t["L"], t["R"], head, dataclasses.replace(s, **k))[0]
before = dict(fill_lost_frames=0, near_gap_frames=3, trust_limit_fast_deg=1.0)  # the limits of the page before this one
FAST = (.4, .6, .8, 1., 1.25, 1.6); ENDING = {"3 x noise": {}, "18 deg/s": dict(least_speed_deg_s=18.), "22 deg/s": dict(least_speed_deg_s=22.), "2 frames": dict(max_deceleration_frames=2)}
jobs = [dict(fast_deg_per_60hz_frame=v) for v in FAST] + list(ENDING.values()) + [dict(stored=True, **before), before, dict(stored=True)]
with multiprocessing.get_context("fork").Pool(4) as pool: runs = pool.map(run, jobs, chunksize=1)
fast_runs, ending_runs, (was, cleaned_only, stored_now) = runs[:6], runs[6:10], runs[10:]
m, samples = kinds.find_and_name(eyes["L"], eyes["R"], head, s); m.to_pickle(OUT / f"{animal}_movements.pkl"); samples.to_pickle(OUT / f"{animal}_samples.pkl")
rate = lambda x: {k: round(v / minutes / 2, 1) for k, v in x[x.quality == "good"].kind.value_counts().items()}
patches = {e: pd.read_pickle(OUT / f"{animal}_{e}_patches.pkl").set_index(["before_row", "end_row"]) for e in "LR"}; turn = {e: turn_to_trace(animal, e, x) for e, x in eyes.items()}
def confirmed(q):
    """Does the pupil's own picture, found again in the last frame, less the skin's (check_cleaning.py), move the same way, 0.5 to 1.5 times as
    far? Neither is what the trace was made with. nan: cannot be judged."""
    out = np.full(len(q), np.nan)
    for e in "LR":
        i = (q.eye == e).to_numpy(); z = q[i]; k = patches[e].reindex(pd.MultiIndex.from_arrays([z.before_row.astype(int), z.end_row.astype(int)])); seen = (k[["pupil_right", "pupil_down"]].to_numpy(float) - k[["right", "down"]].to_numpy(float)) @ turn[e]; u = z[["d_x_px", "d_y_px"]].to_numpy(float)
        g = (seen * u).sum(1) / (u**2).sum(1); out[i] = np.where(np.isfinite(g), (g > .5) & (g < 1.5), np.nan)
    return out
def share(x): x = x[np.isfinite(x)]; return [round(float(x.mean()), 3), len(x)] if len(x) else [None, 0]
m["ok"] = confirmed(m); good = m[m.quality == "good"]; big = m[~m.quality.isin(["artifact", "suspect"])]

J["kinds"] = {k: dict(rate=round(len(q) / minutes / 2, 1), size=q.size_deg.quantile([.1, .25, .5, .75, .9]).round(1).tolist(), speed=q.top_speed_deg_s.quantile([.1, .25, .5, .75, .9]).round(0).tolist(), ms=q.duration_ms.quantile([.1, .5, .9]).round(0).tolist()) for k, q in good.groupby("kind")}
J["points"] = [[q.kind, round(q.size_deg, 2), round(q.top_speed_deg_s, 1), q.quality == "small"] for q in big.itertuples()]
f = good[good.crosses_threshold]
J["phases"] = {k: dict(n=len(q), frames=[round(q[f"{p}_frames"].mean(), 2) for p in em.PHASES], size=[round((q[f"{p}_size_deg"] / q.size_deg).mean(), 3) for p in em.PHASES], has=[round((q[f"{p}_frames"] > 0).mean(), 2) for p in em.PHASES]) for k, q in f.groupby("kind")}

# the old marks: the new movement each shares the most frames with. One old mark can cover several new ones: all of them count as marked
sort, hit = [], set()
for e, x in eyes.items():
    owner = np.full(len(x), -1); q = m[m.eye == e]
    for i, a, b in zip(q.index, q.start_row, q.end_row): owner[a : b + 1] = i
    for o in r.all_saccades[r.all_saccades.eye == e].itertuples():
        w = owner[o.saccade_start_ind : o.saccade_end_ind + 1]; w = w[w >= 0]
        hit |= set(owner[max(o.saccade_start_ind - 1, 0) : o.saccade_end_ind + 2]) - {-1}
        sort.append((e, bool(np.isnan(o.net_angular_disp)), m.loc[np.bincount(w).argmax(), "kind"] if len(w) else "in no movement", m.loc[np.bincount(w).argmax(), "quality"] if len(w) else "", np.bincount(w).argmax() if len(w) else -1))
o = pd.DataFrame(sort, columns="eye nosize kind quality movement".split()); o["label"] = np.where(o.quality == "small", "below 1 deg", o.kind)
J["old"] = {k: round(v / minutes / 2, 1) for k, v in o.label.value_counts().items()}; J["old_n"] = len(o)
J["unmarked"] = {k: [round(float((~q.index.isin(hit)).mean()), 3), len(q)] for k, q in good.groupby("kind")}
miss = good[(good.kind == "saccade") & ~good.index.isin(hit)]; J["unmarked_saccades"] = dict(size=round(miss.size_deg.median(), 1), one_frame=round((miss.fast_frames == 1).mean(), 2), ok=share(miss.ok))

# the limits
J["fast"] = {str(int(v * 60)): rate(w) for v, w in zip(FAST, fast_runs)}
J["within"] = {}
known = big[big.size_deg >= 1]
for lo, hi in ((-1, 17), (17, 50), (50, 100), (100, 150), (150, 250), (250, 500), (500, 1000), (1000, 5000)):
    q = known[(known.since_fast_ms > lo) & (known.since_fast_ms <= hi)]; b = (q.turn_from_fast_deg > 90) & (q.speed_over_fast < 1); J["within"][f"{max(lo, 0)}-{hi}"] = [round(float(b.mean()), 3), len(q)]
J["trust"] = {f"{lo}-{hi}": {k: share(q[(q.size_deg >= lo) & (q.size_deg < hi)].ok) for k, q in (("fast", big[big.crosses_threshold]), ("slow", big[~big.crosses_threshold]))} for lo, hi in ((.5, .75), (.75, 1), (1, 1.5), (1.5, 2), (2, 4), (4, 99))}
d = m[["frames_from_gap_before", "frames_from_gap_after"]].min(axis=1); q = m[m.crosses_threshold & (m.size_deg >= 1.5) & ~m.interpolated & ~m.pupil_size_jump & ~m.undone & ~m.undoes_the_last]; dq = d[q.index].fillna(999)
J["gap"] = {n: dict(ok=share(q[c].ok), size=round(q[c].size_deg.median(), 1), rate=round(c.sum() / minutes / 2, 1), big=int((q[c].size_deg >= 20).sum())) for n, c in (("1", dq == 1), ("2", dq == 2), ("3", dq == 3), ("4-6", dq.between(4, 6)), ("7+", dq >= 7))}
J["gap_rate"] = {str(v): rate(kinds.decide(em.set_aside(m, dataclasses.replace(s, near_gap_frames=v)), s)) for v in (0, 1, 2, 3)}
J["ending"] = {}
for name, w in zip(ENDING, ending_runs):
    g = w[(w.kind == "saccade") & (w.quality == "good")]; J["ending"][name] = dict(rate=rate(w), eyes={e: dict(size=round(z.size_deg.median(), 2), frames=round(z.deceleration_frames.mean(), 2), long=round((z.deceleration_frames > 2).mean(), 3), tail=round(w[(w.eye == e)].continues_last.sum() / minutes, 1)) for e, z in g.groupby("eye")})
# the page before this one: stored traces and the first limits; then each change by itself
J["steps"] = {"as shown before": rate(was), "camera motion out": rate(cleaned_only), "and the new limits": rate(m)}
# single lost frames
i = m[m.interpolated]; ig = i[i.quality == "good"]; J["filled"] = dict(rate=round(len(ig) / minutes / 2, 1), n=len(ig), of_good=round(len(ig) / len(good), 3), ok=share(ig[ig.crosses_threshold].ok), rest=share(good[good.crosses_threshold & ~good.interpolated].ok), kinds=ig.kind.value_counts().to_dict())
# hide one frame of a real, whole saccade and run everything again
rng = np.random.default_rng(1); z = []
for e, x in eyes.items():
    q = good[(good.eye == e) & (good.kind == "saccade") & ~good.interpolated & (good[["frames_from_gap_before", "frames_from_gap_after"]].min(axis=1).fillna(99) > 3)]; q = q.iloc[rng.permutation(len(q))[:200]].sort_values("start_row"); q = q[q.start_row - q.end_row.shift(fill_value=-99) > 12]; y = x.copy(); lose = rng.integers(q.before_row.astype(int), q.end_row.astype(int) + 1)
    y.loc[lose, ["k_phi", "k_theta", "center_x", "center_y"]] = np.nan; w = em.set_aside(em.find_movements(y, s)[0], s)
    for o, l in zip(q.itertuples(), lose):
        h = w[(w.end_row >= o.before_row) & (w.start_row <= o.end_row) & w.crosses_threshold]; b = h.loc[h.size_deg.idxmax()] if len(h) else None; z.append([l in (o.before_row, o.end_row), b is not None and b.counted and b.interpolated, np.nan if b is None else b.size_deg / o.size_deg, np.nan if b is None else b.top_speed_deg_s / o.top_speed_deg_s])
z = pd.DataFrame(z, columns="edge kept size speed".split()); near = lambda c: round(float((abs(c - 1) < .1).mean()), 2); J["hidden"] = {n: dict(n=len(q), kept=round(float(q.kept.mean()), 2), size=near(q["size"]), speed=near(q.speed), size_median=round(float(q["size"].median()), 2)) for n, q in (("all", z), ("inside", z[~z.edge]), ("first or last frame", z[z.edge]))}
# what became of the good saccades of the stored traces
A = stored_now; A.to_pickle(OUT / f"{animal}_movements_stored.pkl"); A = A[(A.quality == "good") & (A.kind == "saccade")]; fate = []
for q in A.itertuples():
    h = m[(m.eye == q.eye) & (m.start_row <= q.end_row) & (m.end_row >= q.start_row)]
    if not len(h): fate.append("not a movement any more"); continue
    y = h.loc[(np.minimum(h.end_row, q.end_row) - np.maximum(h.start_row, q.start_row)).idxmax()]; fate.append("still a saccade" if y.quality == "good" and y.kind == "saccade" else "too small to trust" if y.quality == "small" else "set aside" if y.quality != "good" else "now " + y.kind)
J["fate"] = dict(n=len(A), share={k: round(v, 3) for k, v in pd.Series(fate).value_counts(normalize=True).items()}, now=int(((m.quality == "good") & (m.kind == "saccade")).sum()))
# camera motion left in, px, by the patches: in every movement checked, and in those during which the camera moved over 3 px
J["left"] = {}
for e, x in stored.items():
    q = patches[e].dropna(subset=["right"]).reset_index(); t = pd.read_csv(old.block_path(animal) / "analysis" / f"{e.lower()}e_df.csv"); f = f"{e}_eye_frame"; F = x.eye_frame.to_numpy(float); t = t if "center_x_corrected" in t else with_stored_correction(t, f, pd.read_pickle(old.block_path(animal) / "analysis/jitter_report_dict.pkl")["left_eye" if e == "L" else "right_eye"])
    t = t.dropna(subset=[f]).drop_duplicates(f).set_index(f).reindex(F); taken = t[["center_x", "center_y"]].to_numpy(float) - t[["center_x_corrected", "center_y_corrected"]].to_numpy(float); true = q[["right", "down"]].to_numpy(float); b, n = q.before_row.to_numpy(int), q.end_row.to_numpy(int); big = np.hypot(*true.T) > 3
    left = {"stored trace": np.hypot(*(true - (taken[n] - taken[b])).T), "cleaned trace": np.hypot(*(true - (camera(animal, e, n, x) - camera(animal, e, b, x))).T)}; J["left"][e] = dict(n=len(q), moved=int(big.sum()), **{k: dict(all=round(float(np.nanmedian(z)), 1), moved=[round(float(v), 1) for v in np.nanpercentile(z[big], [50, 90])] if np.isfinite(z[big]).sum() >= 10 else None) for k, z in left.items()})
json.dump(J, open(OUT / f"{animal}_evidence.json", "w")); J.pop("points")
for k, v in J.items(): print(k, v if not isinstance(v, dict) else ""); [print("   ", a, b) for a, b in v.items()] if isinstance(v, dict) else None
