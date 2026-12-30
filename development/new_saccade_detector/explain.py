"""The real pieces the review page explains the algorithm with. Writes <animal>_explain.json. Run evidence.py and compare.py first, and lids.py for every eye.
PYTHONPATH=src:tests python development/new_saccade_detector/explain.py PV_210"""
import base64, json, sys, warnings; warnings.simplefilter("ignore")
import cv2, numpy as np, pandas as pd
import old_detector_fingerprint as old
from clean_traces import OUT, clean, video
from eye_tracking_system_tools.analysis import camera_motion as cm, eye_movements as em

a = sys.argv[1]; r = old.detect(a); stored = {"L": r.left, "R": r.right}; T = clean(a); s = em.load_settings(); m = pd.read_pickle(OUT / f"{a}_movements.pkl"); S = pd.read_pickle(OUT / f"{a}_samples.pkl"); steps = {e: em._Steps(T[e], s) for e in "LR"}; J = {}
num = lambda v, k=2: [None if not np.isfinite(z) else round(float(z), k) for z in v]
# 1. a frame with the skin that is followed and the part left out
e = "R"; x = T[e]; f = x.eye_frame.to_numpy(float); k = int(np.nanpercentile(f, 50)); v = cv2.VideoCapture(str(video(a, e))); v.set(cv2.CAP_PROP_POS_FRAMES, k); im = v.read()[1][..., 0]; t = pd.read_csv(old.block_path(a) / "analysis" / f"{e.lower()}e_df.csv"); c = t[["center_x", "center_y"]].median().to_numpy(); mask = np.zeros(im.shape, np.uint8); mask[12:-12, 12:-12] = 255; near = cv2.circle(np.zeros_like(mask), tuple(int(z) for z in c), int(cm.KEEP_OUT_PX), 255, -1)
pts = lambda w, n: cv2.goodFeaturesToTrack(im, n, .01, 18, mask=w).reshape(-1, 2).round().astype(int).tolist(); J["picture"] = dict(eye=e, img=base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode(), centre=c.round().tolist(), radius=cm.KEEP_OUT_PX, used=pts(cv2.bitwise_and(mask, 255 - near), 160), out=pts(cv2.bitwise_and(mask, near), 90))
J["lids"] = {p.name[:8]: json.loads(p.read_text()) for p in sorted(OUT.glob("PV_*_lids.json"))}
# 2. three seconds in which the eye stood still and the stored trace flickered: of all such stretches, the one with most false jumps
best = None
for e in "LR":
    w = em.find_movements(stored[e], s)[0]; w = w[w.crosses_threshold]; at = w.before_row.to_numpy(int); busy = m[m.eye == e]; n = len(T[e])
    for i in range(300, n - 480, 60):
        if ((busy.end_row >= i) & (busy.before_row <= i + 180)).any() or T[e].k_phi.iloc[i : i + 180].isna().any(): continue
        h = int(((at >= i) & (at < i + 180)).sum()); best = (h, e, i) if best is None or h > best[0] else best
h, e, i = best; q = slice(i, i + 180); ax = "k_phi" if stored[e].k_phi.iloc[q].std() > stored[e].k_theta.iloc[q].std() else "k_theta"; J["flicker"] = dict(eye=e, n=h, s=round(float(T[e].ms_axis.iloc[i]) / 1000, 1), t=num((T[e].ms_axis.iloc[q] - T[e].ms_axis.iloc[i]) / 1000, 3), old=num(stored[e][ax].iloc[q] - stored[e][ax].iloc[q].median()), new=num(T[e][ax].iloc[q] - T[e][ax].iloc[q].median()))
small = lambda tr: round(float(np.mean([((z := em.find_movements(tr[e], s)[0]).crosses_threshold & (z.size_deg < s.trust_limit_fast_deg)).sum() for e in "LR"]) / ((T["L"].ms_axis.iloc[-1] - T["L"].ms_axis.iloc[0]) / 6e4)), 1); J["small_fast"] = dict(stored=small(stored), clean=small(T))
# 3. the parts of a movement; two that are cut apart
def view(q, before=7, after=12, more=()):
    t = steps[q.eye]; b, n = (int(np.flatnonzero(t.row == z)[0]) for z in (q.before_row, q.end_row)); w = np.arange(max(b - before, 0), min(n + after, t.n)); u = np.array([q.d_phi_deg, q.d_theta_deg]) / q.size_deg; role = {}
    for z in (q, *more): g = S[(S.eye == z.eye) & (S.movement == z.movement)]; role.update({int(i): (o, int(z.movement)) for i, o in zip(g.row, g.role) if o != "before" or int(i) not in role})
    return dict(eye=q.eye, s=round(q.before_ms / 1000, 2), size=round(q.size_deg, 1), t=num(t.ms[w] - t.ms[b], 1), y=num((t.pos[w] - t.pos[b]) @ u), v=num(t.speed[w], 0), limit=num(3 * t.step_noise[w] / (t.frame_ms / 1000), 1), role=[role.get(int(z), ("", -1))[0] for z in t.row[w]], number=[role.get(int(z), ("", -1))[1] for z in t.row[w]], first=int(q.movement))
clear = (m.quality == "good") & ~m.interpolated & (m[["frames_from_gap_before", "frames_from_gap_after"]].min(axis=1).fillna(99) > 12); g = m[clear & (m.kind == "saccade") & (m.buildup_frames >= 1) & (m.deceleration_frames >= 1) & (m.size_deg > 4)].sort_values("size_deg"); J["parts"] = dict(view(g.iloc[len(g) // 2]), of=len(g))
nxt = m.groupby("eye").shift(-1); two = m[clear & m.cut_end.astype(bool) & (nxt.quality == "good") & (nxt.before_row == m.end_row) & (m.size_deg > 4) & (nxt.size_deg > 2)].sort_values("size_deg"); q = two.iloc[len(two) // 2]; J["cut"] = dict(view(q, more=[m.loc[q.name + 1]]), of=len(two), second=dict(size=round(m.loc[q.name + 1].size_deg, 1), kind=m.loc[q.name + 1].kind), kind=q.kind)
# 4. the table itself: eight movements in a row, and every frame of one of them
C = ["eye", "movement", "start_ms", "end_ms", "duration_ms", "size_deg", "direction_deg", "top_speed_deg_s", "crosses_threshold", "buildup_frames", "fast_frames", "deceleration_frames", "interpolated", "top_speed_measured", "head_turn_deg", "head", "other_eye", "one_eye_only", "quality", "kind", "why"]
w = m[m.eye == "R"].reset_index(drop=True); score = [w.iloc[i : i + 8].kind.nunique() for i in range(len(w) - 8)]; i = int(np.argmax(score)); g = w.iloc[i : i + 8]; tidy = lambda z: None if z is None or z is pd.NA or (isinstance(z, float) and not np.isfinite(z)) else bool(z) if isinstance(z, (bool, np.bool_)) else round(float(z), 2) if isinstance(z, (float, np.floating)) else int(z) if isinstance(z, (int, np.integer)) else str(z)
J["table"] = dict(columns=C, rows=[[tidy(z) for z in row] for row in g[C].itertuples(index=False)], all=list(m.columns), n=len(m)); q = g[g.quality == "good"].sort_values("size_deg").iloc[-1]; F = ["eye", "movement", "video_frame", "ms", "role", "filled", "speed_deg_s", "crosses_up", "crosses_down", "phi_deg", "theta_deg", "x_px", "y_px"]; z = S[(S.eye == q.eye) & (S.movement == q.movement)]; J["frames"] = dict(columns=F, rows=[[tidy(v) for v in row] for row in z[F].head(14).itertuples(index=False)], n=len(S), movement=int(q.movement))
json.dump(J, open(OUT / f"{a}_explain.json", "w")); print(a, "flicker", J["flicker"]["n"], J["flicker"]["eye"], J["flicker"]["s"], "small fast", J["small_fast"], "parts of", J["parts"]["of"], J["parts"]["size"], "cut of", J["cut"]["of"], J["cut"]["size"], J["cut"]["second"], "kinds in table", max(score))
