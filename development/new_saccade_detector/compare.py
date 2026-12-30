"""Old and new detector on one block, event by event, each checked in the video. Four steps from one to the other, so that every difference has a name:
the old one at 48 deg/s on the stored trace; what the new one calls each of its marks; what only the new one finds; and the size each gives to the same movement.
Run clean_traces.py and check_cleaning.py first. Writes <animal>_compare.json and _compare_events.pkl.
PYTHONPATH=src:tests python development/new_saccade_detector/compare.py PV_210"""
import json, sys, warnings; warnings.simplefilter("ignore")
import numpy as np, pandas as pd
import old_detector_fingerprint as old
from clean_traces import OUT, clean, turn_to_trace
from eye_tracking_system_tools.analysis import eye_movement_kinds as kinds, eye_movements as em
from eye_tracking_system_tools.analysis.head_turn import load_head

a = sys.argv[1]; r = old.detect(a); stored = {"L": r.left, "R": r.right}; eyes = clean(a); head = load_head(old.block_path(a)); s = em.load_settings(); minutes = (r.left.ms_axis.iloc[-1] - r.left.ms_axis.iloc[0]) / 6e4
m, _ = kinds.find_and_name(eyes["L"], eyes["R"], head, s); on_stored, _ = kinds.find_and_name(stored["L"], stored["R"], head, s)
o = r.all_saccades.reset_index(drop=True).copy(); o["before_row"], o["end_row"] = np.maximum(o.saccade_start_ind.astype(int) - 1, 0), o.saccade_end_ind.astype(int)
def label(q): return {"small": "too small to trust", "suspect": "suspect", "artifact": "artifact"}.get(q.quality, q.kind)
def best(q, n):
    """The movement of n that shares most frames with q's steps."""
    h = n[(n.eye == q.eye) & (n.start_row <= q.end_row) & (n.end_row > q.before_row)]
    return None if not len(h) else h.loc[(np.minimum(h.end_row, q.end_row) - np.maximum(h.before_row, q.before_row)).idxmax()]
def video(q):
    """What the video shows between the two frames, px in the trace's direction: the pupil's own picture less the skin's."""
    out = np.full((len(q), 2), np.nan)
    for e in "LR":
        i = (q.eye == e).to_numpy(); k = pd.read_pickle(OUT / f"{a}_{e}_patches.pkl").set_index(["before_row", "end_row"]).reindex(pd.MultiIndex.from_arrays([q[i].before_row.astype(int), q[i].end_row.astype(int)])); out[i] = (k[["pupil_right", "pupil_down"]].to_numpy(float) - k[["right", "down"]].to_numpy(float)) @ turn_to_trace(a, e, stored[e])
    return out
def moved(q, T, seen):
    """Share of what the trace says that the video shows, along the trace's own direction; and the trace's size in px."""
    d = np.full((len(q), 2), np.nan)
    for e in "LR": i = (q.eye == e).to_numpy(); P = T[e][["center_x", "center_y"]].to_numpy(float); d[i] = P[q[i].end_row.astype(int)] - P[q[i].before_row.astype(int)]
    return (seen * d).sum(1) / (d**2).sum(1), np.hypot(*d.T)
ok = lambda g: np.where(np.isfinite(g), (g > .5) & (g < 1.5), np.nan); share = lambda x: [round(float(np.nanmean(x)), 2), int(np.isfinite(x).sum())] if np.isfinite(x).any() else [None, 0]
seen = video(o); g, px = moved(o, stored, seen); o["ok"], o["seen_px"], o["trace_px"] = ok(g), np.hypot(*seen.T), px
b = [best(q, m) for q in o.itertuples()]; o["now"] = ["no movement" if q is None else label(q) for q in b]; o["why"] = ["" if q is None else (q.reason or q.why) for q in b]; o["movement"] = [-1 if q is None else q.name for q in b]; o["new_size"] = [np.nan if q is None else q.size_deg for q in b]
f = [best(q, on_stored) for q in o.itertuples()]; o["on_stored"] = ["no movement" if q is None else label(q) for q in f]
good = m[m.quality == "good"].copy(); seen = video(good); g, px = moved(good, eyes, seen); good["ok"], good["seen_px"], good["trace_px"] = ok(g), np.hypot(*seen.T), px; good["marked"] = [best(q, o.assign(start_row=o.before_row + 1, quality="", kind="")) is not None for q in good.itertuples()]
J = dict(animal=a, minutes=round(minutes, 1), old=len(o), old_rate=round(len(o) / minutes / 2, 1), old_ok=share(o.ok))
J["now"] = {k: dict(n=len(q), share=round(len(q) / len(o), 3), ok=share(q.ok), size=round(float(q.net_angular_disp.median()), 1)) for k, q in sorted(o.groupby("now"), key=lambda z: -len(z[1]))}
J["on_stored"] = o.on_stored.value_counts().to_dict(); J["new"] = {k: dict(n=len(q), rate=round(len(q) / minutes / 2, 1), ok=share(q.ok), unmarked=int((~q.marked).sum()), unmarked_ok=share(q[~q.marked].ok), size=round(float(q.size_deg.median()), 1)) for k, q in good.groupby("kind")}
J["by_eye"] = {e: dict(old=int((o.eye == e).sum()), new_saccades=int(((good.eye == e) & (good.kind == "saccade")).sum()), new_all=int((good.eye == e).sum()), old_ok=share(o[o.eye == e].ok), new_ok=share(good[(good.eye == e) & (good.kind == "saccade")].ok)) for e in "LR"}
# the same movement, both sizes: old mark and new good saccade, one to one
z = o[(o.now == "saccade") & ~o.movement.duplicated(keep=False)].merge(good[["seen_px", "trace_px", "size_deg", "before_row", "end_row", "start_row"]], left_on="movement", right_index=True, suffixes=("", "_new")); z = z[np.isfinite(z.net_angular_disp) & np.isfinite(z.seen_px_new) & (z.seen_px_new > 0)]; deg = z.size_deg / z.trace_px_new; truth = z.seen_px_new * deg  # the video's px, in degrees by the new trace's own scale there
J["size"] = dict(n=len(z), old_over_video=[round(float(v), 2) for v in (z.net_angular_disp / truth).quantile([.25, .5, .75])], new_over_video=[round(float(v), 2) for v in (z.size_deg / truth).quantile([.25, .5, .75])], old=round(float(z.net_angular_disp.median()), 1), new=round(float(z.size_deg.median()), 1), start_earlier=round(float((z.start_row < z.saccade_start_ind).mean()), 2), points=[[round(float(v), 1) for v in w] for w in zip(truth, z.net_angular_disp, z.size_deg)][:700])
saved = old.block_path(a) / "analysis/saccades/saccade_events.csv"
if saved.exists():
    w = pd.read_csv(saved); J["saved"] = dict(n=len(w), rate=round(len(w) / minutes / 2, 1), threshold=100); w = w.assign(before_row=w.saccade_start_ind - 1, end_row=w.saccade_end_ind); u = good[good.kind == "saccade"]; J["saved"]["new_missing_there"] = int(sum(best(q, w.assign(start_row=w.saccade_start_ind, quality="", kind="")) is None for q in u.itertuples())); J["saved"]["new_saccades"] = len(u)
json.dump(J, open(OUT / f"{a}_compare.json", "w")); o.to_pickle(OUT / f"{a}_compare_old.pkl"); good.to_pickle(OUT / f"{a}_compare_new.pkl")
J["size"].pop("points"); [print(k, v if not isinstance(v, dict) else "") or ([print("   ", x, y) for x, y in v.items()] if isinstance(v, dict) else None) for k, v in J.items()]
