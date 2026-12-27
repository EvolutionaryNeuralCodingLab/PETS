"""Two real movements of each kind: the eye's path, and the path that would make up for the head. Needs name_kinds.py on both blocks.
Chosen by rule: of all good ones that stand 60 ms clear of a gap, those a third and two thirds up in size."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
import old_detector_fingerprint as old
from eye_tracking_system_tools.analysis.head_turn import Link, load_head

OUT = old.REPO / "outputs/new_saccade_detector"; INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"; EYE, HEAD = "#f47230", "#257de0"
cols = [("PV_288", "saccade", "Saccade", "with the head"), ("PV_288", "compensation", "Compensation", "against the head"), ("PV_143", "return, head unknown", "Return, head unknown", "no head data"), ("PV_288", "slow drift", "Slow drift", "never fast, not explained by the head"), ("PV_288", "unclear", "Unclear", "goes back, the head does not explain it")]
D = {a: (old.detect(a), pd.read_pickle(OUT / f"{a}_movements.pkl"), load_head(old.block_path(a))) for a in old.BLOCKS}; links = {}
plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(2, 5, figsize=(14, 6.1), sharex=True, gridspec_kw=dict(left=.045, right=.99, top=.8, bottom=.085, wspace=.2, hspace=.24))
for c, (a, kind, title, sub) in enumerate(cols):
    r, m, head = D[a]; q = m[(m.kind == kind) & (m.quality == "good") & (m.frames_from_gap_before.fillna(99) > 12) & (m.frames_from_gap_after.fillna(99) > 12)].sort_values("size_deg")
    if kind == "saccade": q = q[q["head"] == "with"]
    for z, k in zip(ax[:, c], (len(q) // 3, 2 * len(q) // 3)):
        e = q.iloc[k]; x = r.left if e.eye == "L" else r.right; b, n = int(e.before_row), int(e.end_row); t = (x.ms_axis - x.ms_axis[b]).to_numpy()
        rows = np.flatnonzero((t >= -120) & (t <= 260)); u = np.array([e.d_phi_deg, e.d_theta_deg]) / e.size_deg; P = x[["k_phi", "k_theta"]].to_numpy(float); y = (P - P[b]) @ u
        z.axvspan(0, t[n], color="#f6f1ea", zorder=0); z.plot(t[rows], y[rows], color="#c4c4c4", lw=1.6, zorder=2); z.plot(t[b : n + 1], y[b : n + 1], "-o", color=EYE, lw=2, ms=5, mec="white", mew=.8, zorder=4)
        if head is not None:
            if (a, e.eye) not in links: links[a, e.eye] = Link(x, m[m.eye == e.eye], head)
            L = links[a, e.eye]; f = L.maps[np.digitize((e.before_ms + e.end_ms) / 2, L.edges)]; z.plot(t[rows], head.between(np.full(len(rows), x.ms_axis[b]), x.ms_axis.to_numpy()[rows]) @ f @ u, color=HEAD, lw=2, ls=(0, (4, 2)), zorder=3)
        z.grid(axis="y", color=GRID, lw=.6); z.set_axisbelow(True); z.tick_params(length=0); [z.spines[s].set_visible(False) for s in ("top", "right", "left")]
        extra = f", head turned {e.head_turn_deg:.1f}°" if head is not None else ""
        z.text(0, 1.03, f"{a} {'left' if e.eye == 'L' else 'right'}, {e.start_ms / 1000:.2f} s, {e.size_deg:.1f}°{extra}", transform=z.transAxes, color=MUTED, fontsize=8)
        print(kind, "of", len(q), e.eye, round(e.start_ms / 1000, 2), round(e.size_deg, 1), e["head"], e.why)
    p = ax[0, c].get_position(); fig.text(p.x0, .878, title, fontweight="bold", fontsize=11); fig.text(p.x0, .85, sub, color=MUTED, fontsize=9); ax[1, c].set_xlabel("ms from the 'before' frame")
for z in ax[:, 0]: z.set_ylabel("degrees along the movement")
h = [plt.Line2D([], [], color=EYE, marker="o", ms=5, lw=2, label="the eye, during the movement"), plt.Line2D([], [], color="#c4c4c4", lw=1.6, label="the eye, before and after"), plt.Line2D([], [], color=HEAD, lw=2, ls=(0, (4, 2)), label="where the eye would go to make up for the head")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(.037, 1), ncol=3, frameon=False); fig.savefig(OUT / "kinds.png", dpi=140)
