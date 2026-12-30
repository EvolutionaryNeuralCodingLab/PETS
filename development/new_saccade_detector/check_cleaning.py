"""How much camera shake is left in the stored and in the cleaned trace, measured a second way: patches of skin found again by matching
between the first and last frame of a movement. Not the method the cleaning uses. Movements come from both traces and from the old detector's marks, so none is favoured.
The pupil's own motion in the picture is measured the same way (pupil_right, pupil_down): its patch, found again in the last frame. Works in a hazy eye too.
Writes <animal>_<eye>_patches.pkl, which evidence.py uses to check each movement with a camera motion the cleaning did not see.
PYTHONPATH=src:tests python development/new_saccade_detector/check_cleaning.py PV_288 L"""
import json, sys
import cv2, numpy as np, pandas as pd
import old_detector_fingerprint as old
from clean_traces import OUT, camera, clean, turn_to_trace, video
from eye_tracking_system_tools.analysis import eye_movements as em
from eye_tracking_system_tools.analysis.camera_motion import with_stored_correction

a, e = sys.argv[1:3]; cv2.setNumThreads(1); r = old.detect(a); x = r.left if e == "L" else r.right; c = clean(a)[e]; F = x.eye_frame.to_numpy(float); steps = pd.read_pickle(OUT / f"{a}_{e}_steps.pkl"); side = -1.0 if steps.attrs["mirrored"] else 1.0
A, C = (em.find_movements(t)[0][["before_row", "end_row", "size_deg"]].astype({"before_row": int, "end_row": int}) for t in (x, c)); K = ["before_row", "end_row"]; A = A[A.size_deg >= 1].sample(frac=1, random_state=0)[:600].assign(of="stored"); C = C[C.size_deg >= .75].sample(frac=1, random_state=0)[:1700].assign(of="cleaned"); O = r.all_saccades[r.all_saccades.eye == e]; O = pd.DataFrame({"before_row": np.maximum(O.saccade_start_ind.to_numpy(int) - 1, 0), "end_row": O.saccade_end_ind.to_numpy(int), "size_deg": O.net_angular_disp.to_numpy(float), "of": "old"}); q = pd.concat([A, C, O]).drop_duplicates(K); q = q[np.isfinite(F[q.before_row]) & np.isfinite(F[q.end_row])].reset_index(drop=True); q = q[F[q.end_row] > F[q.before_row]].reset_index(drop=True); fb, fe = F[q.before_row].astype(int), F[q.end_row].astype(int)
t = pd.read_csv(old.block_path(a) / "analysis" / f"{e.lower()}e_df.csv"); ex, ey = t.center_x.median(), t.center_y.median(); ex = 639 - ex if side < 0 else ex
B, H, SR = 52, 22, 28; mask = np.full((480, 640), 255, np.uint8); cv2.circle(mask, (int(ex), int(ey)), 200, 0, -1); mask[:B] = mask[-B:] = 0; mask[:, :B] = mask[:, -B:] = 0
def match(A, Z):
    p = cv2.goodFeaturesToTrack(cv2.GaussianBlur(A, (0, 0), 2), 14, .02, 45, mask=mask); out, at = [], []
    f = lambda l, m, r_: (l - r_) / (2 * (l - 2 * m + r_)) if l - 2 * m + r_ else 0
    for px, py in ([] if p is None else p.reshape(-1, 2).astype(int)):
        g = cv2.matchTemplate(Z[py - H - SR : py + H + SR + 1, px - H - SR : px + H + SR + 1], A[py - H : py + H + 1, px - H : px + H + 1], cv2.TM_CCOEFF_NORMED); _, v, _, (mx, my) = cv2.minMaxLoc(g)
        if v > .6 and 0 < mx < 2 * SR and 0 < my < 2 * SR: at.append((py - ey) / 240); out.append((mx - SR + f(g[my, mx - 1], v, g[my, mx + 1]), my - SR + f(g[my - 1, mx], v, g[my + 1, mx])))
    if min(np.sum(np.array(at) < -.1), np.sum(np.array(at) > .1)) < 2:  # skin on one side only: the shift at the eye's height is known only if every patch moved alike
        if len(out) < 5: return np.nan, np.nan, np.nan
        m = np.median(out, 0); d = np.hypot(*(np.array(out) - m).T); return (*m, np.median(d)) if np.median(d) < .4 and np.quantile(d, .8) < 1 else (np.nan,) * 3
    o, X, w = np.array(out), np.c_[np.ones(len(at)), at], np.ones(len(at))  # a jolt bends the picture: the shift may change with height; read it at the eye's
    for _ in range(20): fit_ = np.linalg.lstsq(X * w[:, None], o * w[:, None], rcond=None)[0]; d = np.hypot(*(o - X @ fit_).T); w = 1 / np.sqrt(1 + (d / .5) ** 2)
    return *fit_[0], np.median(d)
D = t.dropna(subset=[f"{e}_eye_frame"]).drop_duplicates(f"{e}_eye_frame").set_index(f"{e}_eye_frame"); at_start = D[["center_x", "center_y"]].reindex(F[q.before_row]).to_numpy(float); radius = float(np.nanmedian(D[["width", "height"]].max(axis=1))); at_start[:, 0] = 639 - at_start[:, 0] if side < 0 else at_start[:, 0]
def pupil(A, Z, c, R=int(1.35 * radius), far=75):
    if not np.isfinite(c).all(): return np.nan, np.nan
    x, y = (int(round(v)) for v in c)
    if x < R or y < R or x >= 640 - R or y >= 480 - R: return np.nan, np.nan
    def dull(im): m = np.percentile(im[max(y - R, 0) : y + R, max(x - R, 0) : x + R], 90); return np.minimum(cv2.GaussianBlur(im, (0, 0), 1.5), m).astype(np.uint8)  # the lamps' reflections stand still: take them out
    A, Z = dull(A), dull(Z); x0, y0 = max(x - R - far, 0), max(y - R - far, 0); T = A[y - R : y + R + 1, x - R : x + R + 1]; yy, xx = np.mgrid[-R : R + 1, -R : R + 1]; m = (np.hypot(xx, yy) < R).astype(np.uint8); g = cv2.matchTemplate(Z[y0 : y + R + far, x0 : x + R + far], T, cv2.TM_CCOEFF_NORMED, mask=m); g[~np.isfinite(g)] = -1; _, v, _, (mx, my) = cv2.minMaxLoc(g)
    if v < .8 or not (0 < mx < g.shape[1] - 1 and 0 < my < g.shape[0] - 1): return np.nan, np.nan
    f = lambda l, m, r_: (l - r_) / (2 * (l - 2 * m + r_)) if l - 2 * m + r_ else 0
    return x0 + mx + f(g[my, mx - 1], v, g[my, mx + 1]) + R - x, y0 + my + f(g[my - 1, mx], v, g[my + 1, mx]) + R - y
moved = np.full((len(q), 2), np.nan)
starts, ends, keep, res = {}, {}, {}, np.full((len(q), 3), np.nan)
for i, (s, n) in enumerate(zip(fb, fe)): starts.setdefault(s, []).append(i); ends.setdefault(n, []).append(i)
v = cv2.VideoCapture(str(video(a, e)))
for k in range(fe.max() + 1):
    if not v.grab(): break
    if k not in starts and k not in ends: continue
    im = v.retrieve()[1][..., 0].copy()
    for i in starts.get(k, []): keep[i] = im
    for i in ends.get(k, []): A_ = keep.pop(i); res[i] = match(A_, im); moved[i] = pupil(A_, im, at_start[i])
true = res[:, :2] * [side, 1]; ok = np.isfinite(true[:, 0]) & (res[:, 2] < 1.5); n_unknown = np.r_[0, np.cumsum(~steps.measured.to_numpy())]; whole = n_unknown[fe + 1] == n_unknown[fb + 1]; dropped = float((ok & ~whole).sum() / ok.sum()); ok &= whole; big = ok & (np.hypot(*true.T) > 3)
d = t.dropna(subset=[f"{e}_eye_frame"]).drop_duplicates(f"{e}_eye_frame").set_index(f"{e}_eye_frame"); q.assign(right=np.where(ok, true[:, 0], np.nan), down=np.where(ok, true[:, 1], np.nan), pupil_right=moved[:, 0] * side, pupil_down=moved[:, 1]).to_pickle(OUT / f"{a}_{e}_patches.pkl"); low = steps.agree.to_numpy(); low = np.array([np.nanmin(low[s + 1 : n + 1]) if n > s and np.isfinite(low[s + 1 : n + 1]).any() else np.nan for s, n in zip(fb, fe)]); d = d if "center_x_corrected" in d else with_stored_correction(d.reset_index(), f"{e}_eye_frame", pd.read_pickle(old.block_path(a) / "analysis/jitter_report_dict.pkl")["left_eye" if e == "L" else "right_eye"]).set_index(f"{e}_eye_frame"); taken = (d[["center_x", "center_y"]] - d[["center_x_corrected", "center_y_corrected"]].to_numpy()).reindex(F).to_numpy(float)
left = {"nothing taken out": true, "stored trace": true - (taken[q.end_row] - taken[q.before_row]), "cleaned trace": true - (camera(a, e, q.end_row, x) - camera(a, e, q.before_row, x))}
print(a, e, "judged", ok.sum(), f"({dropped:.1%} more hold a frame whose camera step is unknown)", "| camera moved over 3 px in", big.sum(), "| px left in, median (90%), when it did:", "; ".join(f"{n} {np.nanmedian(np.hypot(*z[big].T)):.1f} ({np.nanpercentile(np.hypot(*z[big].T), 90):.1f})" for n, z in left.items()), "| all:", "; ".join(f"{n} {np.nanmedian(np.hypot(*z[ok].T)):.1f}" for n, z in left.items()))
# do the lids, which move with the eye, still pass for camera motion? In saccades during which the shake report stands still:
j = pd.read_pickle(old.block_path(a) / "analysis/jitter_report_dict.pkl")["left_eye" if e == "L" else "right_eye"]; Rp = np.c_[j["y_displacement"], j["x_displacement"]].astype(float); g_ = lambda f: Rp[np.clip(f.astype(int) - 1, 0, len(Rp) - 1)]
w = em.find_movements(x)[0]; w = w[w.crosses_threshold & (w.size_deg > 4)]; i, k = w.before_row.to_numpy(int), w.end_row.to_numpy(int); calm = (g_(F[k]) == g_(F[i])).all(1); u = w[["d_x_px", "d_y_px"]].to_numpy(float)[calm]; leak = (((camera(a, e, k, x) - camera(a, e, i, x))[calm] @ turn_to_trace(a, e, x)) * u).sum(1) / (u ** 2).sum(1); leak = [round(float(v), 3) for v in np.nanquantile(leak, [.5, .1, .9])]; print("   lids taken for the camera, share of the saccade (median, 10%, 90%):", leak)
(OUT / f"{a}_{e}_lid_leak.json").write_text(json.dumps(leak)); z = np.hypot(*left["cleaned trace"].T); print("   cleaned, by how many skin points agreed in its worst frame:", {n: (round(float(np.median(z[w])), 2), int(w.sum())) for n, w in (("under 0.2", ok & (low < .2)), ("0.2-0.4", ok & (low >= .2) & (low < .4)), ("0.4-0.8", ok & (low >= .4) & (low < .8)), ("over 0.8", ok & (low >= .8))) if w.sum()})
