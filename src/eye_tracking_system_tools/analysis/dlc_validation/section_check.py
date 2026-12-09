"""One-section check of DLC pupil keypoints: is a bad eye a cutoff problem or a model problem?

For one block and one time window (seconds into the checked eye's video) this compares the
two eyes frame by frame:

- how many pupil keypoints pass each likelihood cutoff;
- the ellipse refit at each cutoff (same 6-point gate as ``BlockSync.eye_tracking_analysis``),
  its yield, residuals and frame-to-frame centre jumps;
- where the low-likelihood keypoints sit: their distance to a reference ellipse fitted only
  from points at or above ``reference_cutoff``, normalised by its diameter, per likelihood band.

If low-likelihood points sit on the reference ellipse as closely as high-likelihood ones do,
the model found the pupil but is unsure (a lower cutoff helps). If they sit far off it, the
model is putting points in wrong places (a lower cutoff lets errors in; retrain).

Run from a config (nothing points at one block in the code)::

    python -m eye_tracking_system_tools.analysis.dlc_validation.section_check configs/left_eye_haze_section_PV_210.yaml

Outputs go to ``<experiments>/<animal>/_analysis/<analysis>/<date>_<tag>/`` (``analysis`` from the
config, default ``dlc_section_check``) with
``run_manifest.json``. The block's own files are only read.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eye_tracking_system_tools.analysis.dlc_validation.geometry import (
    fit_ellipse,
    point_to_ellipse_distances,
)
from eye_tracking_system_tools.preprocessing.dlc_csv_io import resolve_dlc_csv

MIN_POINTS = 6  # the pipeline fits only with more than 5 points
BANDS = ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.95), (0.95, 1.01))


# ----------------------------------------------------------------------------- reading
def read_pupil_keypoints(csv_path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return x, y, likelihood arrays (frames x pupil points) from a DLC csv; row i = video frame i."""
    d = pd.read_csv(csv_path, header=[1, 2], index_col=0, low_memory=False)
    names = [c for c in dict.fromkeys(d.columns.get_level_values(0)) if str(c).startswith("Pupil")]
    get = lambda k: d.loc[:, [(n, k) for n in names]].to_numpy(float)  # noqa: E731
    return get("x"), get("y"), get("likelihood"), names


# ----------------------------------------------------------------------------- pure parts
def count_above(L: np.ndarray, cutoffs) -> pd.DataFrame:
    """Per frame, number of keypoints with likelihood strictly above each cutoff (as the pipeline masks)."""
    return pd.DataFrame({f"n_above_{c}": (np.nan_to_num(L, nan=-1) > c).sum(1) for c in cutoffs})


def fit_per_cutoff(X, Y, L, cutoffs) -> pd.DataFrame:
    """Ellipse per frame per cutoff: centre, axes, used points, residual RMSE (px and % of diameter)."""
    rows = []
    for i in range(len(L)):
        for c in cutoffs:
            m = np.isfinite(X[i]) & np.isfinite(Y[i]) & (np.nan_to_num(L[i], nan=-1) > c)
            r = {"frame_in_window": i, "cutoff": c, "n_used": int(m.sum()), "fit": False}
            ell = fit_ellipse(X[i][m], Y[i][m], min_points=MIN_POINTS) if m.sum() >= MIN_POINTS else None
            if ell is not None:
                d = point_to_ellipse_distances(X[i][m], Y[i][m], ell)
                rmse = float(np.sqrt(np.mean(d ** 2)))
                r.update(fit=True, center_x=ell["center_x"], center_y=ell["center_y"],
                         major_ax=ell["major_ax"], minor_ax=ell["minor_ax"], phi=ell["phi"],
                         diameter=ell["diameter"], residual_rmse=rmse,
                         residual_pct=100 * rmse / ell["diameter"] if ell["diameter"] > 0 else np.nan)
            rows.append(r)
    return pd.DataFrame(rows)


def band_offsets(X, Y, L, reference_cutoff: float) -> pd.DataFrame:
    """Distance of every keypoint to the frame's reference ellipse (points > reference_cutoff only),
    as % of that ellipse's diameter, with the point's likelihood. Frames without a reference fit
    are skipped. Points above the cutoff were in the fit, so their distances are in-sample."""
    rows = []
    for i in range(len(L)):
        ok = np.isfinite(X[i]) & np.isfinite(Y[i])
        ref = ok & (np.nan_to_num(L[i], nan=-1) > reference_cutoff)
        if ref.sum() < MIN_POINTS:
            continue
        ell = fit_ellipse(X[i][ref], Y[i][ref], min_points=MIN_POINTS)
        if ell is None or not ell["diameter"] > 0:
            continue
        d = point_to_ellipse_distances(X[i][ok], Y[i][ok], ell)
        for k, (dist, lk) in enumerate(zip(d, L[i][ok])):
            rows.append({"frame_in_window": i, "likelihood": float(lk),
                         "offset_pct": 100 * float(dist) / ell["diameter"],
                         "in_reference_fit": bool(lk > reference_cutoff)})
    return pd.DataFrame(rows, columns=["frame_in_window", "likelihood", "offset_pct", "in_reference_fit"])


def band_table(offsets: pd.DataFrame, bands=BANDS) -> pd.DataFrame:
    out = []
    for lo, hi in bands:
        s = offsets[(offsets.likelihood >= lo) & (offsets.likelihood < hi)].offset_pct
        out.append({"band": f"{lo:.2f}-{min(hi, 1):.2f}", "n_points": int(s.size),
                    "median_offset_pct": float(s.median()) if s.size else np.nan,
                    "p90_offset_pct": float(s.quantile(0.9)) if s.size else np.nan,
                    "frac_off_gt10pct": float((s > 10).mean()) if s.size else np.nan})
    return pd.DataFrame(out)


def cutoff_summary(fits: pd.DataFrame, n_frames: int) -> pd.DataFrame:
    """Per cutoff: yield, residual, and how much the centre jumps frame to frame (px)."""
    out = []
    for c, g in fits.groupby("cutoff", sort=False):
        g = g.set_index("frame_in_window").reindex(range(n_frames))
        cx, cy = g.center_x.to_numpy(float), g.center_y.to_numpy(float)
        jump = np.hypot(np.diff(cx), np.diff(cy))
        jump = jump[np.isfinite(jump)]
        out.append({"cutoff": c, "yield_pct": 100 * float(g.fit.fillna(False).astype(bool).mean()),
                    "median_n_used": float(g.n_used.median()),
                    "median_residual_pct": float(g.residual_pct.median()),
                    "jump_median_px": float(np.median(jump)) if jump.size else np.nan,
                    "jump_p95_px": float(np.percentile(jump, 95)) if jump.size else np.nan,
                    "jumps_gt5px_per_min": float((jump > 5).sum() / max(n_frames, 1) * 3600)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- sync
def right_frames_for_left(final_sync: pd.DataFrame, left_frames: np.ndarray, src="L_eye_frame",
                          dst="R_eye_frame") -> np.ndarray:
    """The other eye's frame shown at the same Arena tick as each checked-eye frame (nearest tick)."""
    s = final_sync[[src, dst]].dropna().astype(float)
    s = s.groupby(src)[dst].median()
    idx = np.searchsorted(s.index.to_numpy(), left_frames)
    idx = np.clip(idx, 0, len(s) - 1)
    return np.round(s.to_numpy()[idx]).astype(int)


# ----------------------------------------------------------------------------- rendering
def _colour(lk: float):
    import cv2
    v = np.uint8([[int(np.clip(lk, 0, 1) * 255)]])
    b, g, r = cv2.applyColorMap(v, cv2.COLORMAP_PLASMA)[0, 0]
    return int(b), int(g), int(r)


def draw_panel(frame, xs, ys, ls, cutoff, label, scale=0.5):
    import cv2
    img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    m = np.isfinite(xs) & np.isfinite(ys) & (np.nan_to_num(ls, nan=-1) > cutoff)
    ell = fit_ellipse(xs[m], ys[m], min_points=MIN_POINTS) if m.sum() >= MIN_POINTS else None
    if ell is not None:
        cv2.ellipse(img, (int(ell["center_x"] * scale), int(ell["center_y"] * scale)),
                    (int(ell["width"] * scale), int(ell["height"] * scale)),
                    float(np.degrees(ell["phi"])), 0, 360, (80, 255, 80), 1, cv2.LINE_AA)
    for x, y, lk, used in zip(xs, ys, ls, m):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        p = (int(x * scale), int(y * scale))
        cv2.circle(img, p, 3, _colour(lk), -1 if used else 1, cv2.LINE_AA)
    txt = f"{label}  p>{cutoff}  n={int(m.sum())}" + ("" if ell is not None else "  NO FIT")
    cv2.rectangle(img, (0, 0), (img.shape[1], 16), (0, 0, 0), -1)
    cv2.putText(img, txt, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (255, 255, 255) if ell is not None else (80, 80, 255), 1, cv2.LINE_AA)
    return img


def render_clip(out_mp4: Path, videos: dict, kps: dict, frames: dict, cutoffs, fps: float,
                time0_s: float, scale=0.5):
    """Rows = eyes, columns = cutoffs. ``frames[eye]`` are video frame numbers, aligned row by row."""
    import cv2
    caps = {e: cv2.VideoCapture(str(v)) for e, v in videos.items()}
    for e, cap in caps.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[e][0]))
    cur = {e: int(frames[e][0]) - 1 for e in caps}
    img = {e: None for e in caps}
    tmp = out_mp4.with_suffix(".raw.avi")
    writer = None
    n = len(next(iter(frames.values())))
    for i in range(n):
        rows = []
        for e, cap in caps.items():
            want = int(frames[e][i])
            while cur[e] < want:
                ok, f = cap.read()
                cur[e] += 1
                if ok:
                    img[e] = f
            X, Y, L = kps[e]
            rows.append(np.hstack([draw_panel(img[e], X[i], Y[i], L[i], c, e, scale) for c in cutoffs]))
        canvas = np.vstack(rows)
        bar = np.zeros((18, canvas.shape[1], 3), np.uint8)
        t = time0_s + i / fps
        cv2.putText(bar, f"t={int(t // 60)}:{t % 60:05.2f}  frame {i}  points: filled=used, ring=below cutoff, "
                         f"colour=likelihood (dark 0 -> yellow 1)", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
        canvas = np.vstack([bar, canvas])
        if writer is None:
            h, w = canvas.shape[:2]
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        writer.write(canvas)
    writer.release()
    for cap in caps.values():
        cap.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4)], check=True)
        tmp.unlink()
        return out_mp4
    return tmp


# ----------------------------------------------------------------------------- figure
def summary_figure(path: Path, counts: dict, summaries: dict, bands: dict, fits: dict, cutoffs, fps, t0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eyes = list(counts)
    col = {eyes[0]: "#c0392b", eyes[1]: "#2471a3"} if len(eyes) == 2 else {}
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    # A: keypoints above each cutoff over time (1 s mean)
    a = ax[0, 0]
    ls = {0.95: "-", 0.7: "--", 0.5: "-.", 0.3: ":"}
    for e in eyes:
        for c in cutoffs:
            s = counts[e][f"n_above_{c}"].rolling(int(fps), center=True, min_periods=1).mean()
            a.plot(t0 + np.arange(len(s)) / fps, s, ls.get(c, "-"), color=col.get(e), lw=1,
                   label=f"{e} >{c}")
    a.axhline(MIN_POINTS, color="k", lw=0.6)
    a.set(xlabel="time in video (s)", ylabel="pupil points above cutoff (1 s mean)",
          title="A. Points that pass each cutoff (line at 6 = fit gate)")
    a.legend(fontsize=7, ncol=2)
    # B: yield and jumps per cutoff
    b = ax[0, 1]
    w = 0.38
    xs = np.arange(len(cutoffs))
    for k, e in enumerate(eyes):
        s = summaries[e].set_index("cutoff").loc[list(cutoffs)]
        b.bar(xs + (k - 0.5) * w, s.yield_pct, w, color=col.get(e), alpha=0.85, label=f"{e} yield %")
    b.set_xticks(xs, [str(c) for c in cutoffs])
    b.set(xlabel="cutoff", ylabel="frames with an ellipse (%)", ylim=(0, 105),
          title="B. Yield (bars) and centre jumps >5 px per minute (dots)")
    b2 = b.twinx()
    for e in eyes:
        s = summaries[e].set_index("cutoff").loc[list(cutoffs)]
        b2.plot(xs, s.jumps_gt5px_per_min, "o-", color=col.get(e), mec="k", label=f"{e} jumps/min")
    b2.set_ylabel("centre jumps >5 px per minute")
    b.legend(loc="lower left", fontsize=8)
    b2.legend(loc="lower right", fontsize=8)
    # C: offset from reference ellipse by likelihood band
    c_ = ax[1, 0]
    labels = list(bands[eyes[0]].band)
    for k, e in enumerate(eyes):
        t = bands[e]
        c_.bar(np.arange(len(t)) + (k - 0.5) * w, t.median_offset_pct, w, color=col.get(e), alpha=0.85,
               label=f"{e} median")
        c_.errorbar(np.arange(len(t)) + (k - 0.5) * w, t.median_offset_pct,
                    yerr=[np.zeros(len(t)), (t.p90_offset_pct - t.median_offset_pct).clip(lower=0)],
                    fmt="none", ecolor="k", lw=0.8, capsize=2)
    c_.set_xticks(np.arange(len(labels)), labels)
    c_.set(xlabel="keypoint likelihood band", ylabel="distance to reference ellipse (% diameter)",
           title="C. Where low-likelihood points sit (bar median, whisker 90th pct)")
    c_.legend(fontsize=8)
    # D: centre x over time per cutoff, checked eye
    d = ax[1, 1]
    e = eyes[0]
    for cc in cutoffs:
        g = fits[e][fits[e].cutoff == cc].set_index("frame_in_window")
        d.plot(t0 + g.index / fps, g.center_x, lw=0.7, label=f"{e} p>{cc}")
    d.set(xlabel="time in video (s)", ylabel="ellipse centre x (px)",
          title=f"D. {e} ellipse centre per cutoff")
    d.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- run
def run(cfg: dict) -> Path:
    from eye_tracking_system_tools.ephys_analysis.manifest import Run

    root = Path(cfg["experiments"]) / cfg["animal"]
    day = str(cfg["day"])  # quote it in YAML: unquoted 2026_12_03 reads as an int
    block = root / day / f"block_{str(cfg['block']).zfill(3)}"
    cutoffs = [float(c) for c in cfg.get("cutoffs", (0.95, 0.7, 0.5, 0.3))]
    ref_c = float(cfg.get("reference_cutoff", 0.7))
    fps = float(cfg.get("fps", 60))
    t0, t1 = float(cfg["window_s"][0]), float(cfg["window_s"][1])
    checked, other = cfg.get("checked_eye", "LE"), cfg.get("other_eye", "RE")
    date = cfg.get("date") or time.strftime("%Y-%m-%d")
    out = (Path(cfg["out_dir"]) if cfg.get("out_dir")
           else root / "_analysis" / cfg.get("analysis", "dlc_section_check")) / f"{date}_{cfg['tag']}"
    run_ = Run(out, "dlc_section_check", cfg,
               {"cutoffs": cutoffs, "reference_cutoff": ref_c, "min_points": MIN_POINTS})

    eye_dirs = {checked: block / "eye_videos" / checked, other: block / "eye_videos" / other}
    csvs = {e: resolve_dlc_csv(next(p for p in d.iterdir() if p.is_dir()), cfg.get(f"dlc_csv_{e}"))
            for e, d in eye_dirs.items()}
    videos = {e: Path(cfg["videos"][e]) if cfg.get("videos", {}).get(e) else None for e in eye_dirs}
    render = cfg.get("render_clip", True)
    for e, d in eye_dirs.items():
        if videos[e] is None and render:
            sub = next(p for p in d.iterdir() if p.is_dir())
            mp4 = sorted(p for p in sub.glob("*.mp4") if "DLC" not in p.name)
            if not mp4:
                raise FileNotFoundError(f"no eye video (.mp4) in {sub}; set videos.{e} in the config")
            videos[e] = mp4[0]
    sync_path = block / "analysis" / "final_sync_df.csv"
    report = block / "analysis" / "autosync_report.json"
    run_.input(*csvs.values(), *(v for v in videos.values() if v), sync_path, report)
    thr_used = {}
    if report.exists():
        dl = json.loads(report.read_text()).get("dlc", {})
        thr_used = {k: v.get("uncertainty_thr") for k, v in dl.items()}
    run_.count(block_threshold_used=thr_used)

    kp = {e: read_pupil_keypoints(p) for e, p in csvs.items()}
    a, b = int(round(t0 * fps)), int(round(t1 * fps))
    frames = {checked: np.arange(a, b)}
    sync = pd.read_csv(sync_path)
    frames[other] = right_frames_for_left(sync, frames[checked],
                                          src=f"{checked[0]}_eye_frame", dst=f"{other[0]}_eye_frame")
    win = {e: tuple(arr[frames[e]] for arr in kp[e][:3]) for e in kp}

    counts, fits, summ, offs, bands = {}, {}, {}, {}, {}
    for e, (X, Y, L) in win.items():
        counts[e] = count_above(L, cutoffs)
        counts[e].insert(0, "video_frame", frames[e])
        counts[e].to_csv(run_.path(f"keypoint_counts_{e}.csv"), index=False)
        fits[e] = fit_per_cutoff(X, Y, L, cutoffs)
        fits[e].insert(1, "video_frame", frames[e][fits[e].frame_in_window])
        fits[e].to_csv(run_.path(f"ellipses_per_cutoff_{e}.csv"), index=False)
        summ[e] = cutoff_summary(fits[e], len(L))
        summ[e].insert(0, "eye", e)
        offs[e] = band_offsets(X, Y, L, ref_c)
        bands[e] = band_table(offs[e])
        bands[e].insert(0, "eye", e)
    pd.concat(summ.values()).to_csv(run_.path("summary_per_cutoff.csv"), index=False)
    pd.concat(bands.values()).to_csv(run_.path("offset_by_likelihood_band.csv"), index=False)
    run_.count(n_frames=int(b - a),
               **{f"{e}_{k}": v for e in summ for k, v in
                  summ[e].set_index("cutoff").yield_pct.rename(lambda c: f"yield_pct_{c}").items()})

    summary_figure(run_.path("summary.png"), counts, summ, bands, fits, cutoffs, fps, t0)
    if render:
        clip = render_clip(run_.path("section_clip.mp4"), videos, win, frames, cutoffs, fps, t0,
                           scale=float(cfg.get("clip_scale", 0.5)))
        run_.note(f"clip: {clip.name}")
    readme = (f"# DLC one-section check\n\n"
              f"{cfg['animal']} block_{cfg['block']}, {checked} video {t0:.0f}-{t1:.0f} s "
              f"({b - a} frames), {other} at the same Arena ticks.\n"
              f"Cutoffs {cutoffs}; reference ellipse from points > {ref_c}.\n"
              f"The block itself got DLC threshold {thr_used} in its sync run.\n\n"
              f"- `section_clip.mp4`: rows = eyes, columns = cutoffs; filled = used, ring = below cutoff.\n"
              f"- `summary.png`, `summary_per_cutoff.csv`, `offset_by_likelihood_band.csv`.\n"
              f"- `keypoint_counts_<eye>.csv`, `ellipses_per_cutoff_<eye>.csv`: per frame.\n")
    return run_.finish(readme)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--no-clip", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.no_clip:
        cfg["render_clip"] = False
    print(run(cfg))


if __name__ == "__main__":
    main()
