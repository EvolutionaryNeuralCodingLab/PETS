"""A second way to find the pupil, without DeepLabCut: the largest dark blob near its usual place, in every video frame. Writes ind_<animal>_<eye>.pkl
in outputs/ (bx, by in the video's own pixels), as evidence.py wants it. Same rule as development/saccade_count_check on the branch ephys_analysis.
PYTHONPATH=src:tests python development/new_saccade_detector/dark_pupil.py PV_210 L 6"""
import sys
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd
import old_detector_fingerprint as old
from clean_traces import OUT, video

def part(job):
    path, lo, hi, (x0, x1, y0, y1) = job; cv2.setNumThreads(1); v = cv2.VideoCapture(path); v.set(cv2.CAP_PROP_POS_FRAMES, lo); out = np.full((hi - lo, 2), np.nan)
    for i in range(hi - lo):
        ok, im = v.read()
        if not ok: break
        roi = cv2.medianBlur(im[y0:y1, x0:x1, 0], 5); a, b = np.percentile(roi[::4, ::4], [1, 50]); n, _, st, ce = cv2.connectedComponentsWithStats((roi < a + .28 * (b - a)).astype(np.uint8))
        if n > 1: out[i] = ce[1 + np.argmax(st[1:, 4])] + [x0, y0]
    return out
if __name__ == "__main__":
    a, e, w = sys.argv[1], sys.argv[2], int(sys.argv[3]); p = str(video(a, e)); t = pd.read_csv(old.block_path(a) / "analysis" / f"{e.lower()}e_df.csv"); mx, my = t.center_x.median(), t.center_y.median(); flip = pd.read_pickle(OUT / f"{a}_{e}_steps.pkl").attrs["mirrored"]; mx = 639 - mx if flip else mx; h = max(110, 1.9 * 2 * t[["width", "height"]].max(axis=1).median())
    box = tuple(int(v) for v in (max(0, mx - h), min(640, mx + h), max(0, my - .8 * h), min(480, my + .8 * h))); n = int(cv2.VideoCapture(p).get(cv2.CAP_PROP_FRAME_COUNT)); c = np.linspace(0, n, 4 * w + 1).astype(int)
    with Pool(w) as pool: o = np.vstack(pool.map(part, [(p, i, j, box) for i, j in zip(c[:-1], c[1:])], chunksize=1))
    pd.DataFrame(o, columns=["bx", "by"]).to_pickle(OUT / f"ind_{a}_{e}.pkl"); print(a, e, n, "frames, box", box, "found", np.isfinite(o[:, 0]).mean().round(3))
