"""Three real movements with every frame's role drawn on the trace. Needs run_block.py on both blocks first.
Each is the one of median size among all that fit its rule (isolated, far from lost frames), so not picked by eye."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
import old_detector_fingerprint as old

OUT = old.REPO / "outputs/new_saccade_detector"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LOOK = {"before": ("#ffffff", "o", "before: size is measured from here"), "buildup": ("#257de0", "^", "buildup"), "fast": ("#f47230", "o", "fast"),
        "deceleration": ("#00b894", "v", "deceleration"), "slow": ("#f2a600", "s", "slow, never crosses the threshold")}
data = {a: (old.detect(a), pd.read_pickle(OUT / f"{a}_movements.pkl"), pd.read_pickle(OUT / f"{a}_samples.pkl")) for a in old.BLOCKS}


def pick(animal, rule):
    r, m, _ = data[animal]; g = m.groupby("eye")
    m = m.assign(next_ms=g.since_last_ms.shift(-1), next_fast=g.crosses_threshold.shift(-1), next_dir=g.direction_deg.shift(-1), next_size=g.size_deg.shift(-1), after_ms=g.since_last_ms.shift(-2))
    marks = {e: np.zeros(len(r.left), bool) for e in "LR"}
    for q in r.all_saccades.itertuples(): marks[q.eye][q.saccade_start_ind : q.saccade_end_ind + 1] = True
    m["old"] = [marks[e][a : b + 1].any() for e, a, b in zip(m.eye, m.start_row, m.end_row)]
    far = (m.since_last_ms > 150) & (m.frames_from_gap_before.fillna(99) > 15) & (m.frames_from_gap_after.fillna(99) > 25)
    c = m[far & rule(m)].sort_values("size_deg"); q = c.iloc[len(c) // 2]
    print(animal, "candidates", len(c), "chosen", q.eye, q.movement, f"{q.size_deg:.1f} deg at {q.start_ms / 1000:.2f} s"); return animal, q


back = lambda m: np.abs((m.next_dir - m.direction_deg + 180) % 360 - 180) > 135
cases = [("Every phase", *pick("PV_143", lambda m: m.crosses_threshold & (m.buildup_frames > 0) & (m.deceleration_frames > 0) & (m.next_ms > 100) & (m.size_deg > 2))),
         ("A one-frame jump the old detector lost", *pick("PV_288", lambda m: m.crosses_threshold & ~m.old & (m.fast_frames == 1) & (m.next_ms > 100) & (m.size_deg > 1))),
         ("Out fast, back slowly: two movements", *pick("PV_288", lambda m: m.crosses_threshold & (m.next_ms <= 0) & (m.next_fast == False) & back(m) & (m.next_size > 2) & (m.size_deg > 3) & (m.after_ms > 60)))]

plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(2, 3, figsize=(12.5, 6.6), sharex="col", gridspec_kw=dict(height_ratios=[1.35, 1], hspace=.12, wspace=.2, top=.83, bottom=.09, left=.055, right=.985))
used = set()
for k, (title, animal, q) in enumerate(cases):
    r, m, s = data[animal]; x = r.left if q.eye == "L" else r.right; b, e = int(q.before_row), int(q.end_row)
    lo, hi = b - 7, e + (17 if k == 2 else 9); t0 = x.ms_axis[b]; w = np.array([q.d_phi_deg, q.d_theta_deg]) / q.size_deg
    y = (x[["k_phi", "k_theta"]].to_numpy(float) - x.loc[b, ["k_phi", "k_theta"]].to_numpy(float)) @ w; t = (x.ms_axis - t0).to_numpy()
    P = x[["k_phi", "k_theta"]].to_numpy(float); f = np.diff(x.eye_frame.to_numpy(float), prepend=np.nan); ms = m.attrs.get("video_frame_ms", 16.005)
    v = np.r_[np.nan, np.hypot(*np.diff(P, axis=0).T)] / np.where(f > 0, f, np.nan) / ms * 1000
    p, d = ax[:, k]; rows = np.arange(lo, hi + 1)
    for z, val in ((p, y), (d, v)):
        z.plot(t[rows], val[rows], color="#c4c4c4", lw=1.5, zorder=1); z.scatter(t[rows], val[rows], s=13, color="#c4c4c4", zorder=2)
        z.grid(axis="y", color=GRID, lw=.6); z.set_axisbelow(True); [z.spines[i].set_visible(False) for i in ("top", "right", "left")]; z.tick_params(length=0)
    near = s[(s.eye == q.eye) & s.row.between(lo, hi)].sort_values("role", key=lambda c: c != "before")
    for i in near.itertuples():
        c, mk, _ = LOOK[i.role]; used.add(i.role)
        for z, val in ((p, y), (d, v)):
            if i.role == "before" and z is d: continue
            z.scatter(t[i.row], val[i.row], s=95 if i.role == "before" else 52, color=c, marker=mk, edgecolor=MUTED if i.role == "before" else "white", linewidth=1.3 if i.role == "before" else 1, zorder=3 if i.role == "before" else 4)
        if i.crosses_up or i.crosses_down:
            d.annotate({(1, 0): "up", (0, 1): "down", (1, 1): "up and down"}[(int(i.crosses_up), int(i.crosses_down))], (t[i.row], v[i.row]), xytext=(-8, 0) if i.crosses_up and not i.crosses_down else (8, 2), textcoords="offset points", ha="right" if i.crosses_up and not i.crosses_down else "left", va="center", color=INK, fontsize=8, zorder=6)
    d.axhline(48, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    d.set_ylim(0, np.nanmax(v[rows]) * 1.18); p.margins(y=.14)
    old_marks = r.all_saccades[(r.all_saccades.eye == q.eye) & (r.all_saccades.saccade_end_ind >= lo) & (r.all_saccades.saccade_start_ind <= hi)]
    y0 = p.get_ylim()[0]; step = np.ptp(p.get_ylim()) * .045; p.set_ylim(y0 - step * (1.5 + max(1, len(old_marks))), None)
    for n, o in enumerate(old_marks.itertuples()): p.plot([t[o.saccade_start_ind], t[o.saccade_end_ind]], [y0 - step * n] * 2, color=INK, lw=3, solid_capstyle="butt")
    p.text(t[int(old_marks.saccade_end_ind.max())] + 8 if len(old_marks) else 0, y0 - step * (len(old_marks) - 1) / 2 if len(old_marks) else y0, "old detector:" + (f" {len(old_marks)} mark{'s' * (len(old_marks) > 1)}" if len(old_marks) else " no mark"), va="center", color=MUTED, fontsize=8)
    p.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=20); p.text(0, 1.03, f"{animal} {'left' if q.eye == 'L' else 'right'} eye, {q.start_ms / 1000:.2f} s into the block, {q.size_deg:.1f}°", transform=p.transAxes, color=MUTED, fontsize=9)
    d.set_xlabel("ms from the 'before' frame")
    print(title, near[["row", "role", "speed_deg_s", "crosses_up", "crosses_down"]].sort_values("row").round(1).to_string(index=False), "| old marks", len(old_marks))
ax[0, 0].set_ylabel("eye position along the movement (°)"); ax[1, 0].set_ylabel("speed (°/s)"); ax[1, 0].text(.995, 48, "48°/s ", transform=ax[1, 0].get_yaxis_transform(), ha="right", va="bottom", color=INK, fontsize=8)
h = [plt.Line2D([], [], ls="", marker=LOOK[r][1], mfc=LOOK[r][0], mec=MUTED if r == "before" else "white", ms=8, label=LOOK[r][2]) for r in LOOK if r in used] + [plt.Line2D([], [], color="#c4c4c4", marker="o", ms=4, label="in no movement")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(.045, .985), ncol=6, frameon=False, fontsize=9, handletextpad=.3)
fig.savefig(OUT / "examples.png", dpi=150); print(OUT / "examples.png")
