"""One eye's trace with the camera's motion taken out (analysis/camera_motion.py). Reads the block, writes <animal>_<eye>_clean.pkl and _steps.pkl in outputs/.
PYTHONPATH=src:tests python development/new_saccade_detector/clean_traces.py PV_288 L 4 [again: measure the video again]"""
import json, sys, time
import numpy as np, pandas as pd
import old_detector_fingerprint as old
from eye_tracking_system_tools.analysis import camera_motion as cm

OUT = old.REPO / "outputs/new_saccade_detector"
if (OUT / "extra_blocks.json").exists(): old.BLOCKS.update({k: tuple(v) for k, v in json.loads((OUT / "extra_blocks.json").read_text()).items()})  # {"animal": [block folder, block number]}, kept out of git
def turn_to_trace(a, e, x):
    """The turn (or mirror) that takes the block's table to the trace: each axis kept or reversed."""
    d = pd.read_csv(old.block_path(a) / "analysis" / f"{e.lower()}e_df.csv").dropna(subset=[f"{e}_eye_frame"]).drop_duplicates(f"{e}_eye_frame").set_index(f"{e}_eye_frame")[["center_x", "center_y"]].reindex(x.eye_frame.to_numpy(float)).to_numpy(float); p = x[["center_x", "center_y"]].to_numpy(float); A, P = d[3:] - d[:-3], p[3:] - p[:-3]; g = np.isfinite(A).all(1) & np.isfinite(P).all(1) & (np.hypot(*P.T) > 8); u, _, v = np.linalg.svd(A[g].T @ P[g]); M = np.round(u @ v); assert np.abs(u @ v - M).max() < .05, u @ v; return M
def video(a, e): return next(p for p in sorted((old.block_path(a) / "eye_videos" / f"{e}E").rglob("*.mp4")) if "DLC" not in p.name)
def clean(a):
    """Both eyes' cleaned traces, as made by this script."""
    return {e: pd.read_pickle(OUT / f"{a}_{e}_clean.pkl") for e in "LR"}
def camera(a, e, rows, x):
    """Where the picture stands on these rows of trace x, in the table's direction (px)."""
    s = pd.read_pickle(OUT / f"{a}_{e}_steps.pkl")[["x", "y"]].to_numpy(float); f = x.eye_frame.to_numpy(float)[rows]; out = s[np.clip(np.nan_to_num(f), 0, len(s) - 1).astype(int)]; out[~np.isfinite(f)] = np.nan; return out
if __name__ == "__main__":
    a, e, t0 = sys.argv[1], sys.argv[2], time.time(); r = old.detect(a); x = r.left if e == "L" else r.right; B = old.block_path(a) / "analysis"
    c, s = cm.clean_trace(x, pd.read_csv(B / f"{e.lower()}e_df.csv"), f"{e}_eye_frame", video(a, e), pd.read_pickle(B / "jitter_report_dict.pkl")["left_eye" if e == "L" else "right_eye"], int(sys.argv[3]), pd.read_pickle(OUT / f"{a}_{e}_steps.pkl") if "again" not in sys.argv and (OUT / f"{a}_{e}_steps.pkl").exists() else None)
    c.to_pickle(OUT / f"{a}_{e}_clean.pkl"); s.to_pickle(OUT / f"{a}_{e}_steps.pkl")
    g = s.measured & (s.within > 1); print(a, e, "mirrored" if s.attrs["mirrored"] else "same way as the video", f"| measured {s.measured.mean():.4f}, on a second look {g.mean():.4f}, tracked frames lost {(c.k_phi.isna() & x.k_phi.notna()).sum()} of {x.k_phi.notna().sum()} | {time.time() - t0:.0f} s")
