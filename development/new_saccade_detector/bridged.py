"""Bridged saccades with their video frames: two frames before the lost one, the lost one, two after. Needs set_aside.py first.
Chosen by rule: of all counted ones, the smallest, the median and the largest on PV_288, and the only one on PV_143.
PYTHONPATH=src:tests python development/new_saccade_detector/bridged.py <folder with ind_*.pkl>"""
import sys; from pathlib import Path
import cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
import old_detector_fingerprint as old

OUT = old.REPO / "outputs/new_saccade_detector"; INK, MUTED = "#191919", "#666666"; cases = []
for a in ("PV_288", "PV_143"):
    m = pd.read_pickle(OUT / f"{a}_movements.pkl"); c = m[m.bridged & m.counted].sort_values("size_deg"); print(a, "counted bridged", len(c), "of", m.bridged.sum())
    cases += [(a, c.iloc[i]) for i in sorted({0, len(c) // 2, len(c) - 1})]
data = {a: old.detect(a) for a in old.BLOCKS}
plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "text.color": INK})
fig, ax = plt.subplots(len(cases), 5, figsize=(11, 1.75 * len(cases) + .7), gridspec_kw=dict(wspace=.03, hspace=.22, left=.17, right=.99, top=1 - .85 / (1.75 * len(cases) + .7), bottom=.02))
for k, (a, q) in enumerate(cases):
    x = data[a].left if q.eye == "L" else data[a].right
    s = pd.read_pickle(OUT / f"{a}_samples.pkl"); lost = int(s[(s.eye == q.eye) & (s.movement == q.movement) & (s.role == "missing")].row.iloc[0])
    I = pd.read_pickle(Path(sys.argv[1]) / f"ind_{a}_{q.eye}.pkl")
    v = next(p for p in sorted((old.block_path(a) / "eye_videos" / f"{q.eye}E").rglob("*.mp4")) if "DLC" not in p.name)
    rows = np.arange(lost - 2, lost + 3); c = x.loc[rows, ["center_x", "center_y"]]; mx, my = c.mean(); h = max(np.ptp(c.center_x.dropna()), np.ptp(c.center_y.dropna())) / 2 + x.major_ax.median() * 1.3
    cap = cv2.VideoCapture(str(v)); f0 = x.eye_frame.to_numpy(float)
    for z, i in zip(ax[k], rows):
        f = int(f0[i]) if np.isfinite(f0[i]) else int(f0[i - 1]) + 1; cap.set(cv2.CAP_PROP_POS_FRAMES, f); im = cap.read()[1][..., 0]
        x0, x1, y0, y1 = int(max(mx - h * 1.25, 0)), int(min(mx + h * 1.25, 640)), int(max(my - h, 0)), int(min(my + h, 480))
        cut = im[y0:y1, x0:x1]; z.imshow(im, cmap="gray", vmin=np.percentile(cut, 1), vmax=np.percentile(cut, 97)); z.set_xlim(x0, x1); z.set_ylim(y1, y0); z.set_xticks([]); z.set_yticks([])
        gone = i == lost; [sp.set(color="#ee7fac" if gone else "none", lw=2.5) for sp in z.spines.values()]
        if not gone and np.isfinite(x.center_x[i]): z.plot(x.center_x[i], x.center_y[i], "+", color="#f47230", ms=13, mew=2.2)
        z.plot(I.bx[f], I.by[f], "o", mfc="none", mec="#338ced", ms=17, mew=1.6)
        role = s[(s.eye == q.eye) & (s.movement == q.movement) & (s.row == i)].role
        z.set_title(("label lost" if gone else role.iloc[0] if len(role) else "still") + f", {(i - lost) * 16.65:+.0f} ms", fontsize=9, color=INK if gone else MUTED, fontweight="bold" if gone else "normal", pad=4)
    p = ax[k, 0].get_position(); fig.text(.012, (p.y0 + p.y1) / 2, f"{a} {'left' if q.eye == 'L' else 'right'} eye\n{q.start_ms / 1000:.2f} s\n{q.size_deg:.1f}° in all", va="center", linespacing=1.5)
H = [plt.Line2D([], [], ls="", marker="+", color="#f47230", ms=11, mew=2.2, label="tracked pupil centre"), plt.Line2D([], [], ls="", marker="o", mfc="none", mec="#338ced", ms=11, mew=1.6, label="pupil found straight in the video")]
fig.suptitle("Saccades broken by one lost label, now kept whole", x=.012, y=.985, ha="left", fontsize=12, fontweight="bold"); fig.legend(handles=H, loc="upper right", bbox_to_anchor=(.995, .995), ncol=2, frameon=False)
fig.savefig(OUT / "bridged.png", dpi=130)
