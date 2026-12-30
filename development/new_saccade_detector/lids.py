"""How far from the pupil does the skin still move with the eye? Each skin point's own motion during saccades over 4 deg, as a share of the eye's, by distance;
only saccades during which the block's shake report stands still. Writes <animal>_<eye>_lids.json. PYTHONPATH=src:tests python development/new_saccade_detector/lids.py PV_210 L"""
import json, sys
import cv2, numpy as np, pandas as pd
import old_detector_fingerprint as old
from clean_traces import OUT, turn_to_trace, video
from eye_tracking_system_tools.analysis import camera_motion as cm, eye_movements as em

a, e = sys.argv[1:3]; cv2.setNumThreads(1); r = old.detect(a); x = r.left if e == "L" else r.right; F = x.eye_frame.to_numpy(float); side = -1 if pd.read_pickle(OUT / f"{a}_{e}_steps.pkl").attrs["mirrored"] else 1; back = np.linalg.inv(turn_to_trace(a, e, x))
j = pd.read_pickle(old.block_path(a) / "analysis/jitter_report_dict.pkl")["left_eye" if e == "L" else "right_eye"]; R = np.c_[j["y_displacement"], j["x_displacement"]].astype(float); at = lambda f: R[np.clip(f.astype(int) - 1, 0, len(R) - 1)]
m = em.find_movements(x)[0]; m = m[m.crosses_threshold & (m.size_deg > 4) & (m.duration_ms < 120)]; m = m[(at(F[m.end_row.astype(int)]) == at(F[m.before_row.astype(int)])).all(1)]; m = m.sample(min(len(m), 90), random_state=0).sort_values("before_row")
t = pd.read_csv(old.block_path(a) / "analysis" / f"{e.lower()}e_df.csv"); ex, ey = t.center_x.median(), t.center_y.median(); ex = 639 - ex if side < 0 else ex; mask = np.zeros((480, 640), np.uint8); mask[12:-12, 12:-12] = 255; cv2.circle(mask, (int(ex), int(ey)), 60, 0, -1); v = cv2.VideoCapture(str(video(a, e))); G = []
for q in m.itertuples():
    im = []
    for k in (q.before_row, q.end_row): v.set(cv2.CAP_PROP_POS_FRAMES, int(F[int(k)])); im.append(v.read()[1][..., 0])
    p = cv2.goodFeaturesToTrack(im[0], 500, .005, 11, mask=mask); P, Q = cm._follow(*im, p, np.float32([ex, ey]), 25, .7); u = np.array([q.d_x_px, q.d_y_px]) @ back * [side, 1]; G += [(np.hypot(*c), d @ u / (u @ u)) for c, d in zip(P, Q - P)]
G = np.array(G); lo = np.arange(70, 360, 20); J = dict(n=len(m), at=[int(k + 10) for k in lo], share=[None if ((w := (G[:, 0] >= k) & (G[:, 0] < k + 20)).sum() < 40) else round(float(np.median(G[w, 1])), 3) for k in lo]); json.dump(J, open(OUT / f"{a}_{e}_lids.json", "w")); print(a, e, J)
