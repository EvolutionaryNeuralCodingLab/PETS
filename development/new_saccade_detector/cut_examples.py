"""Real movements with both eye videos, held steady on the skin, the arena from above, and what each detector marked. Writes <animal>_examples.json.
Run evidence.py and compare.py first. Chosen by rule: of all that fit, those a quarter, a half and three quarters up in size.
PYTHONPATH=src:tests python development/new_saccade_detector/cut_examples.py PV_210"""
import base64, json, sys, warnings; warnings.simplefilter("ignore")
import cv2, numpy as np, pandas as pd
import old_detector_fingerprint as old
from clean_traces import OUT, camera, clean, video
from eye_tracking_system_tools.analysis import eye_movements as em
from eye_tracking_system_tools.analysis.head_turn import Link, load_head

a = sys.argv[1]; r = old.detect(a); B = old.block_path(a); stored = {"L": r.left, "R": r.right}; eyes = clean(a); head = load_head(B); cv2.setNumThreads(2)
m = pd.read_pickle(OUT / f"{a}_movements.pkl"); S = pd.read_pickle(OUT / f"{a}_samples.pkl"); O = pd.read_pickle(OUT / f"{a}_compare_old.pkl"); N = pd.read_pickle(OUT / f"{a}_compare_new.pkl"); arena = pd.read_csv(B / "analysis/final_sync_df.csv", usecols=["Arena_frame"]).Arena_frame.to_numpy(float)
steps = {e: em._Steps(eyes[e], em.load_settings()) for e in "LR"}; speed = {}
path = {}
for e, t in steps.items(): speed[e] = np.full(len(eyes[e]), np.nan); speed[e][t.row] = t.speed; path[e] = eyes[e][["k_phi", "k_theta"]].to_numpy(float); path[e][t.row] = t.pos  # with single lost frames filled
raw = {}
for e in "LR":  # the tracked pupil in the video's own pixels, and how far the picture has moved
    f = eyes[e].eye_frame.to_numpy(float); t = pd.read_csv(B / "analysis" / f"{e.lower()}e_df.csv").dropna(subset=[f"{e}_eye_frame"]).drop_duplicates(f"{e}_eye_frame").set_index(f"{e}_eye_frame"); flip = pd.read_pickle(OUT / f"{a}_{e}_steps.pkl").attrs["mirrored"]
    p = t[["center_x", "center_y"]].reindex(f).to_numpy(float); c = camera(a, e, np.arange(len(f)), eyes[e]); p[stored[e].k_phi.isna().to_numpy()] = np.nan
    if flip: p[:, 0] = 639 - p[:, 0]; c = c * [-1, 1]
    raw[e] = p, c
O["size_deg"] = O.net_angular_disp; o = lambda *k: O[O.now.isin(k) & O.size_deg.notna()]; good = m.quality == "good"; back = "return, head unknown"
jobs = [("Both find it", o("saccade")), ("Old saccade, now compensation" if head is not None else "Old saccade, now a return", o("compensation", back)), ("Old saccade, now unclear", o("unclear")), ("Old saccade, now set aside", o("suspect", "artifact")), ("Old saccade, now too small or no movement", o("too small to trust", "no movement")),
        ("Only the new one: saccade", N[(N.kind == "saccade") & ~N.marked]), ("Only the new one: compensation" if head is not None else "Only the new one: return", N[N.kind.isin(["compensation", back]) & ~N.marked]), ("Only the new one: slow drift", N[(N.kind == "slow drift") & ~N.marked]), ("One lost frame, filled", m[good & m.interpolated & m.crosses_threshold])]
cap = {e: cv2.VideoCapture(str(video(a, e))) for e in "LR"}; top = cv2.VideoCapture(str(next(p for p in (B / "arena_videos/videos").glob("top*.mp4"))))
def frames(v, want):
    got, w = {}, [int(f) for f in want if np.isfinite(f)]
    if not w: return got
    v.set(cv2.CAP_PROP_POS_FRAMES, min(w))
    for f in range(min(w), max(w) + 1):
        ok, im = v.read()
        if ok and f in w: got[f] = im[..., 0]
    return got
def sheet(ims, q): ok, j = cv2.imencode(".jpg", np.hstack(ims), [cv2.IMWRITE_JPEG_QUALITY, q]); return base64.b64encode(j).decode()
num = lambda v: [None if not np.isfinite(z) else round(float(z), 2) for z in v]; W, h = 200, 150; blank = np.full((h, W), 70, np.uint8); links, out = {}, []
def one(name, of, e):
    """One example. e: a row of the new table, or an old mark; the new movement at its place, if there is one, says the direction."""
    is_old = "saccade_start_ind" in e.index; q = m.loc[e.movement] if is_old and e.movement >= 0 else e if not is_old else None; x = eyes[e.eye]; t = x.ms_axis.to_numpy(); P, Q = path[e.eye], stored[e.eye][["k_phi", "k_theta"]].to_numpy(float)
    b, n = int(e.before_row), int(e.end_row); b0, n0 = (min(b, int(q.before_row)), max(n, int(q.end_row))) if q is not None else (b, n); rows = np.arange(max(b0 - 9, 0), min(max(n0 + 10, b0 + 20), b0 + 38, len(x) - 1))
    u = np.array([q.d_phi_deg, q.d_theta_deg]) if q is not None else Q[n] - Q[b]; u = u / np.hypot(*u); d = dict(group=name, of=of, animal=a, eye=e.eye, s=round(t[b0] / 1000, 2), t=np.round(t[rows] - t[b0], 1).tolist())
    zero = lambda K: K[b0] if np.isfinite(K[b0]).all() else next((K[z] for z in range(b0, min(b0 + 9, len(K))) if np.isfinite(K[z]).all()), K[b0]); along = lambda K: num((K[rows] - zero(K)) @ u); d["y"], d["old"], d["v"] = along(P), along(Q), num(speed[e.eye][rows])
    if q is not None:
        g = S[(S.eye == e.eye) & (S.movement == q.movement)].set_index("row"); d.update(kind=q.kind, why=q.why, size=round(q.size_deg, 1), top=round(q.top_speed_deg_s) if q.top_speed_measured else None, ms=round(q.duration_ms), head=q["head"], turn=None if not np.isfinite(q.head_turn_deg) else round(q.head_turn_deg, 1), quality=q.quality, role=[g.role.get(z, "") for z in rows], filled=[int(z - rows[0]) for z in g.index[g.filled.astype(bool)]])
        if head is not None:
            if e.eye not in links: links[e.eye] = Link(x, m[m.eye == e.eye], head)
            L = links[e.eye]; F = L.maps[np.digitize((q.before_ms + q.end_ms) / 2, L.edges)]; d["up"] = num(head.between(np.full(len(rows), t[b0]), t[rows]) @ F @ u) if F is not None else None
    lo, hi = rows[0], rows[-1]; w = O[(O.eye == e.eye) & (O.end_row >= lo) & (O.before_row <= hi)]; d["marks_old"] = [[int(max(z.before_row + 1, lo) - lo), int(min(z.end_row, hi) - lo), None if not np.isfinite(z.size_deg) else round(z.size_deg, 1)] for z in w.itertuples()]
    w = m[(m.eye == e.eye) & (m.end_row >= lo) & (m.before_row <= hi)]; d["marks_new"] = [[int(max(z.before_row, lo) - lo), int(min(z.end_row, hi) - lo), round(z.size_deg, 1), z.kind if z.quality != "small" else "too small"] for z in w.itertuples()]
    d["seen"] = None if is_old and not np.isfinite(e.get("ok", np.nan)) or "ok" not in e.index or not np.isfinite(e.ok) else bool(e.ok)
    for E, X in eyes.items():
        f = X.eye_frame.to_numpy(float)[rows]; got = frames(cap[E], f); C, K = (z[rows] for z in raw[E]); wide = slice(max(rows[0] - 300, 0), rows[-1] + 300); k0 = K[b0 - rows[0]]; K = pd.DataFrame(K - (k0 if np.isfinite(k0).all() else np.nanmedian(K, 0))).ffill().bfill().to_numpy(); steady = C - K; mid = np.nanmedian(steady if np.isfinite(steady).any() else raw[E][0][wide], 0)
        s = 2 * float(np.clip(np.nan_to_num(stored[E].major_ax.iloc[wide].median(), nan=45) * 3.4, 120, 230)); z = W / (s * 4 / 3); Ms = [np.float32([[z, 0, W / 2 - z * (mid[0] + k[0])], [0, z, h / 2 - z * (mid[1] + k[1])]]) for k in K]
        ims = [cv2.warpAffine(got[int(g)], M, (W, h), flags=cv2.INTER_AREA) if np.isfinite(g) and int(g) in got else blank for g, M in zip(f, Ms)]; lit = np.concatenate([i.ravel() for i in ims if i is not blank] or [blank.ravel()]); lo_, hi_ = np.percentile(lit, [.5, 98]); ims = [i if i is blank else np.clip((i.astype(float) - lo_) / max(hi_ - lo_, 1) * 255, 0, 255).astype(np.uint8) for i in ims]
        d["v" + E] = sheet(ims, 60); d["c" + E] = [None if not np.isfinite(c[0]) else [round(float(v), 1) for v in M @ np.r_[c, 1]] for c, M in zip(C, Ms)]
    f = arena[rows]; f = np.where(f >= 0, f, np.nan); got = frames(top, f); d["vT"] = sheet([cv2.resize(got[int(f[g])], (240, 180), interpolation=cv2.INTER_AREA) if np.isfinite(f[g]) and int(f[g]) in got else np.full((180, 240), 70, np.uint8) for g in range(0, len(rows), 2)], 50); return d
if __name__ == "__main__":
    for name, q in jobs:
        q = q.sort_values("size_deg")
        for i in sorted({len(q) // 4, len(q) // 2, 3 * len(q) // 4}) if len(q) else []: out.append(one(name, len(q), q.iloc[i]))
        print(name, len(q), flush=True)
    json.dump(out, open(OUT / f"{a}_examples.json", "w")); print(a, len(out), "examples", round((OUT / f"{a}_examples.json").stat().st_size / 1e6, 1), "MB")
