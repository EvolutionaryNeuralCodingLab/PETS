"""Re-run one eye of one block from its DLC csv, with nothing lost.

    python -m eye_tracking_system_tools.preprocessing.batch rerun_from_dlc <config.yaml> [--dry-run]

Use it when an eye's DLC labels or cutoff change (a new cutoff, a retrained model's csv beside
the old one). The sync does not change, so frame numbers stay. For the chosen eye:

1. Refit the ellipses from the chosen DLC csv at the chosen cutoff (``BlockSync.fit_eye_from_dlc``);
   the other eye's ``le_df``/``re_df`` are loaded from disk as they are.
2. Re-apply what the batch applies (``batch autosync`` step 5): jitter correction from the block's
   jitter report, LED-blink frames (catalogued in the noise epochs), jitter outlier removal.
3. Eye position QC (``eye_position_qc``): spike-and-return frames backed by weak keypoints are
   reported, and catalogued as noise epochs of category ``position_qc``. Each flagged segment gets a
   proposed correction (every ellipse parameter bridged on a straight line between the frames
   around it) for review in the Block Annotator's Position QC panel. Report-only by default;
   ``position_qc: {decisions: <position_qc_<eye>_decisions.csv>}`` applies the reviewed choices
   (original / corrected / remove), and ``apply_nan: true`` sets every flagged frame to NaN.
4. Optionally re-apply noise-epoch categories named in the config (manual ones from Verify).
5. Rebuild the eye data (``create_eye_data``).

As a check, the other eye's rebuilt eye data is compared with its file on disk (it must match).

Writing (skipped with ``--dry-run``): the chosen eye's current files from ``le_df``/``re_df`` down
are moved into ``analysis/_superseded_<time>_<why>/`` (``noise_epochs_<eye>.csv`` and
``ellipse_geometry_meta.json`` are copied there), then the new ``le_df``/``re_df`` and
``<eye>_eye_data.csv`` are written, and ``analysis/needs_redo.json`` says Verify, Kerr angles,
saccades and the ephys analyses need a redo for that eye. The other eye's files are not touched.
The run record (``run_manifest.json``, the position QC table, review strips) goes to
``analysis/rerun_from_dlc/<time>_<eye>_<why>/``; a dry run puts it under
``<animal>/_analysis/rerun_from_dlc/<date>_<block>_<eye>_<why>_dry/`` and writes nothing in the block.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DEFAULTS = {
    "dlc_csv": None,               # None: the eye folder's DLC csv as resolve_dlc_csv picks it
    "jitter": {"max_distance": 50, "diff_threshold": 5, "gap": 24},  # as batch autosync
    "position_qc": {"apply_nan": False},  # plus any PositionQcParams field
    "apply_noise_categories": [],  # e.g. ["manual"]: NaN these catalogued epochs again
    "review_strips": 12,           # flagged events per review image (on / off a detected saccade)
}

EYE = {
    "left": {"df": "le_df", "csv": "le_df.csv", "frame": "L_eye_frame", "data": "left_eye_data",
             "folder": "LE", "letter": "L"},
    "right": {"df": "re_df", "csv": "re_df.csv", "frame": "R_eye_frame", "data": "right_eye_data",
              "folder": "RE", "letter": "R"},
}
REDO = ["verify", "kerr_angles", "saccades", "ephys_analysis"]


def stale_files(analysis: Path, eye: str) -> dict[str, list[Path]]:
    """What a re-run of ``eye`` replaces (moved aside) and what it changes in place (copied first)."""
    e = EYE[eye]
    move = [e["csv"], f"{e['data']}.csv", f"{e['data']}_raw.csv", f"{e['data']}_raw_verified.csv",
            f"{eye}_kerr_angle_raw.csv"]
    copy = [f"noise_epochs_{eye}.csv", "ellipse_geometry_meta.json"]
    return {"move": [analysis / m for m in move if (analysis / m).exists()],
            "copy": [analysis / c for c in copy if (analysis / c).exists()]}


def set_aside(analysis: Path, eye: str, why: str, stamp: str) -> Path:
    """Move/copy the eye's current outputs into ``_superseded_<stamp>_<why>/``; returns that folder."""
    files = stale_files(analysis, eye)
    sup = analysis / f"_superseded_{stamp}_{why}"
    sup.mkdir(exist_ok=False)
    for p in files["copy"]:
        shutil.copy2(p, sup / p.name)
    for p in files["move"]:
        shutil.move(str(p), str(sup / p.name))
    (sup / "README.txt").write_text(
        f"Set aside by rerun_from_dlc ({eye} eye, why: {why}) on {stamp}.\n"
        f"Moved: {[p.name for p in files['move']]}\nCopied (changed in place after): "
        f"{[p.name for p in files['copy']]}\n")
    return sup


def mark_needs_redo(analysis: Path, eye: str, why: str, stamp: str, run_dir: str) -> Path:
    p = analysis / "needs_redo.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d[eye] = {"since": stamp, "why": why, "redo": REDO, "run": run_dir}
    p.write_text(json.dumps(d, indent=1))
    return p


def saccade_spans(analysis: Path, eye_df: pd.DataFrame, eye: str) -> list[tuple[int, int]]:
    """Detected saccades of this eye as eye-frame spans (from the block's current saccade table)."""
    p = analysis / "saccades" / "saccade_events.csv"
    if not p.exists():
        return []
    s = pd.read_csv(p)
    s = s[s["eye"] == EYE[eye]["letter"]]
    m = eye_df[["Arena_TTL", EYE[eye]["frame"]]].dropna().sort_values("Arena_TTL")
    t, f = m["Arena_TTL"].to_numpy(float), m[EYE[eye]["frame"]].to_numpy(float)
    if not len(t):
        return []
    idx = lambda v: int(f[min(np.searchsorted(t, v), len(t) - 1)])  # noqa: E731
    return [(idx(a), idx(b)) for a, b in zip(s["saccade_start_timestamp"], s["saccade_end_timestamp"])]


def label_saccade_overlap(events: pd.DataFrame, spans) -> pd.DataFrame:
    ev = events.copy()
    ev["on_detected_saccade"] = [any(a <= y + 1 and b >= x - 1 for x, y in spans)
                                 for a, b in zip(ev["start_frame"], ev["end_frame"])]
    return ev


def render_review_strips(out_png: Path, video: Path, events: pd.DataFrame, X, Y, L, cutoff,
                         cx, cy, n_per_group=12, pad=2, crop=200, zoom=1.2, seed=0) -> int:
    """One row per flagged event: frames base-pad..return+pad cropped around the pupil, keypoints
    coloured by likelihood (filled = above the cutoff), centre as a cross; flagged frames framed red.
    Up to ``n_per_group`` events on a detected saccade, then as many off one."""
    import cv2

    fl = events[events["action"] == "flagged"]
    groups = []
    for on in (True, False):
        g = fl[fl.get("on_detected_saccade", False) == on] if "on_detected_saccade" in fl else fl
        groups.append(g.sample(min(n_per_group, len(g)), random_state=seed).sort_values("start_frame"))
        if "on_detected_saccade" not in fl:
            break
    rows_ev = pd.concat(groups) if groups else fl.iloc[:0]
    if rows_ev.empty:
        return 0
    cap = cv2.VideoCapture(str(video))
    width = 2 * pad + int(rows_ev["n_frames"].max()) + 1
    rows = []
    for r in rows_ev.itertuples():
        f0, f1 = r.start_frame - 1 - pad + 1, r.end_frame + 1 + pad
        base = r.start_frame - 1
        bx, by = cx[base], cy[base]
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        tiles = []
        for f in range(f0, f1 + 1):
            ok, img = cap.read()
            if not ok:
                img = np.zeros((480, 640, 3), np.uint8)
            h = crop // 2
            x0, y0 = int(np.clip(bx - h, 0, img.shape[1] - crop)), int(np.clip(by - h, 0, img.shape[0] - crop))
            t = img[y0:y0 + crop, x0:x0 + crop].copy()
            t = cv2.resize(t, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
            for x, y, lk in zip(X[f], Y[f], L[f]):
                if np.isfinite(x) and np.isfinite(y):
                    v = np.uint8([[int(np.clip(lk, 0, 1) * 255)]])
                    col = tuple(int(c) for c in cv2.applyColorMap(v, cv2.COLORMAP_PLASMA)[0, 0])
                    cv2.circle(t, (int((x - x0) * zoom), int((y - y0) * zoom)), 3, col, -1 if lk > cutoff else 1)
            if np.isfinite(cx[f]):
                cv2.drawMarker(t, (int((cx[f] - x0) * zoom), int((cy[f] - y0) * zoom)), (80, 255, 80),
                               cv2.MARKER_CROSS, 10, 1)
            if r.start_frame <= f <= r.end_frame:
                cv2.rectangle(t, (0, 0), (t.shape[1] - 1, t.shape[0] - 1), (0, 0, 255), 3)
            cv2.putText(t, str(f), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            tiles.append(t)
        while len(tiles) < width:
            tiles.append(np.zeros_like(tiles[0]))
        row = np.hstack(tiles[:width])
        lab = np.zeros((16, row.shape[1], 3), np.uint8)
        tag = "on detected saccade" if getattr(r, "on_detected_saccade", False) else "off saccades"
        cv2.putText(lab, f"frames {r.start_frame}-{r.end_frame}  jump {r.jump_px:.1f}px  {r.reasons}  "
                         f"min pts {r.min_points:.0f}  gap {r.max_gap_deg:.0f}deg  [{tag}]",
                    (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        rows += [lab, row]
    cap.release()
    cv2.imwrite(str(out_png), np.vstack(rows))
    return len(rows_ev)


def load_block(cfg: dict):
    from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync
    from eye_tracking_system_tools.preprocessing.block_sync_core import drop_pandas_index_artifact_columns
    from eye_tracking_system_tools.preprocessing.notebook_helpers import load_final_sync_df

    root = str(cfg["experiments"])
    bp = Path(root) / cfg["animal"] / str(cfg["day"]) / f"block_{str(cfg['block']).zfill(3)}"
    side = next((bp / "oe_files").glob("*/ttl_manual_mapping.json"))
    line_map = json.loads(side.read_text())["manual_line_map"]
    bs = BlockSync(cfg["animal"], str(cfg["day"]), str(cfg["block"]).zfill(3), root,
                   channeldict={int(v): k for k, v in line_map.items()})
    bs.handle_eye_videos()
    bs.parse_open_ephys_events(overwrite=False, interactive_on_fail=False)
    bs.oe_events = drop_pandas_index_artifact_columns(bs.oe_events)
    bs.get_eye_brightness_vectors(create_if_missing=False, export=False)
    load_final_sync_df(bs, verbose=False)
    return bs, bp


def compute(bs, cfg: dict, eye: str) -> dict:
    """Everything in memory; nothing is written in the block. Returns the new tables and the counts."""
    from eye_tracking_system_tools.preprocessing import eye_position_qc as qc
    from eye_tracking_system_tools.preprocessing.notebook_helpers import find_jittery_frames
    from eye_tracking_system_tools.preprocessing.noise_epochs import mask_eye_df_by_epochs, read_noise_epochs

    e, other = EYE[eye], EYE["right" if eye == "left" else "left"]
    analysis = Path(bs.analysis_path)
    for f in (e["csv"], other["csv"]):
        if not (analysis / f).exists():
            raise FileNotFoundError(f"{analysis / f} missing: run the batch (autosync) on this block first")
    bs.read_dlc_data(overwrite=False)  # both eyes as they are on disk
    old_raw = getattr(bs, e["df"]).copy()
    thr = float(cfg["threshold"])
    new_raw, fit_report, dlc_path = bs.fit_eye_from_dlc(eye, cfg.get("dlc_csv"), thr)
    setattr(bs, e["df"], new_raw.copy())
    out = {"dlc_csv": str(dlc_path), "fit_report": fit_report, "raw": new_raw}

    bs.get_jitter_reports(export=False, overwrite=False, remove_led_blinks=False, sort_on_loading=True)
    bs.correct_jitter()
    bs.find_led_blink_frames(plot=False)
    led = getattr(bs, "led_blink_frames_l" if eye == "left" else "led_blink_frames_r", None)
    led = np.asarray([] if led is None else led, dtype=int)
    led_other = getattr(bs, "led_blink_frames_r" if eye == "left" else "led_blink_frames_l", None)
    out["led_frames"] = led
    jc = cfg["jitter"]
    vids = {}
    for ey in ("left", "right"):  # both, so the other eye can be checked against its file
        _, vid = find_jittery_frames(bs, ey, jc["max_distance"], jc["diff_threshold"], gap_to_bridge=jc["gap"])
        vids[ey] = np.asarray(vid, dtype=int)
        bs.remove_eye_datapoints_based_on_video_frames(ey, indices_to_nan=vids[ey])
    out["jitter_frames"] = vids[eye]

    sp = dict(cfg.get("position_qc") or {})
    apply_nan = bool(sp.pop("apply_nan", False))
    decisions_path = sp.pop("decisions", None)
    review_pad = int(sp.pop("review_pad", 10))
    if apply_nan and decisions_path:
        raise ValueError("position_qc: give either apply_nan or decisions, not both")
    params = qc.PositionQcParams.from_dict(sp)
    df = getattr(bs, e["df"])
    frames, x, y = qc.per_frame_trace(df, e["frame"], "center_x_corrected", "center_y_corrected")
    _, rx, ry = qc.per_frame_trace(df, e["frame"], "center_x", "center_y")
    X, Y, L = qc.read_pupil_likelihoods(dlc_path)
    n = len(L)
    cx, cy = np.full(n, np.nan), np.full(n, np.nan)
    keep = (frames >= 0) & (frames < n)
    cx[frames[keep]], cy[frames[keep]] = rx[keep], ry[keep]
    evid = qc.keypoint_evidence(X, Y, L, thr, cx, cy)
    events, flagged, info = qc.find_spike_events(frames, x, y, evid, params, skip_frames=led)
    events = label_saccade_overlap(events, saccade_spans(analysis, old_raw, eye))
    info["apply_nan"] = apply_nan
    # the proposed correction per flagged segment (raw video coordinates), for review
    segments = qc.segment_table(events)
    fit = qc.per_frame_params(df, e["frame"])          # the new-cutoff fit, every frame, before QC
    corrections = qc.bridge_segments(events, fit, pad=review_pad)
    if apply_nan and len(flagged):
        bs.remove_eye_datapoints_based_on_video_frames(eye, indices_to_nan=flagged)
    if decisions_path:
        decisions = qc.read_decisions(decisions_path, segments)
        new_df, counts = qc.apply_decisions(getattr(bs, e["df"]), e["frame"], corrections, decisions)
        setattr(bs, e["df"], new_df)
        info["decisions"] = {"file": str(decisions_path), **counts}
        out["decisions"] = decisions
    out.update(events=events, qc_info=info, flagged=flagged, segments=segments, corrections=corrections,
               fit=fit.dropna(how="all").reset_index(),
               keypoints=(X, Y, L), raw_centre=(cx, cy))

    cats = list(cfg.get("apply_noise_categories") or [])
    present = read_noise_epochs(bs.block_path if hasattr(bs, "block_path") else analysis.parent, eye)
    out["noise_categories_present"] = sorted(set(present["category"])) if len(present) else []
    if cats and len(present):
        masked, n_hit = mask_eye_df_by_epochs(getattr(bs, e["df"]), present, frame_col=e["frame"], categories=cats)
        setattr(bs, e["df"], masked)
        out["noise_frames_reapplied"] = int(n_hit)

    # create_eye_data also writes ellipse_geometry_meta.json into the block: keep compute write-free;
    # run() writes the sidecar after the old one is set aside.
    from unittest import mock
    with mock.patch("eye_tracking_system_tools.preprocessing.ellipse_geometry_meta.write_ellipse_geometry_meta",
                    lambda *a, **k: None):
        bs.create_eye_data()
    out["eye_data"] = getattr(bs, e["data"])
    # control: the other eye, rebuilt by the same chain, must match its file on disk
    on_disk = analysis / f"{other['data']}.csv"
    if on_disk.exists():
        a = pd.read_csv(on_disk, index_col=0)
        b = getattr(bs, other["data"])
        cols = ["center_x", "center_y", "width", "height"]
        m = min(len(a), len(b))
        diff = (a[cols].iloc[:m].to_numpy(float) - b[cols].iloc[:m].to_numpy(float))
        both = np.isfinite(diff)
        out["other_eye_check"] = {
            "rows_file": int(len(a)), "rows_rebuilt": int(len(b)),
            "max_abs_diff": float(np.nanmax(np.abs(diff))) if both.any() else None,
            "nan_mismatch_rows": int((np.isnan(a[cols].iloc[:m].to_numpy(float)).any(1)
                                      != np.isnan(b[cols].iloc[:m].to_numpy(float)).any(1)).sum()),
            "led_frames_other": int(0 if led_other is None else len(led_other))}
    return out


def run(cfg: dict, dry_run: bool = False) -> Path:
    from eye_tracking_system_tools.ephys_analysis.manifest import Run
    from eye_tracking_system_tools.preprocessing.eye_position_qc import CATEGORY_POSITION_QC
    from eye_tracking_system_tools.preprocessing.noise_epochs import CATEGORY_LED_BLINK, append_epochs

    cfg = {**DEFAULTS, **cfg, "jitter": {**DEFAULTS["jitter"], **(cfg.get("jitter") or {})}}
    eye = cfg["eye"]
    if eye not in EYE:
        raise ValueError("eye must be left or right")
    why = str(cfg["why"]).replace(" ", "_")
    stamp = time.strftime("%Y%m%d_%H%M")
    bs, bp = load_block(cfg)
    analysis = Path(bs.analysis_path)
    if dry_run:
        out_dir = (Path(cfg["experiments"]) / cfg["animal"] / "_analysis" / "rerun_from_dlc"
                   / f"{time.strftime('%Y-%m-%d')}_{bp.name}_{eye}_{why}_dry")
    else:
        out_dir = analysis / "rerun_from_dlc" / f"{stamp}_{eye}_{why}"
    r = Run(out_dir, "rerun_from_dlc", cfg, {"dry_run": dry_run, "eye": eye})
    res = compute(bs, cfg, eye)
    r.input(res["dlc_csv"], analysis / "final_sync_df.csv", analysis / "jitter_report_dict.pkl")

    ev = res["events"]
    ev.to_csv(r.path(f"position_qc_{eye}.csv"), index=False)
    res["segments"].to_csv(r.path(f"position_qc_{eye}_segments.csv"), index=False)
    res["corrections"].to_csv(r.path(f"position_qc_{eye}_corrections.csv"), index=False)
    res["fit"].to_csv(r.path(f"position_qc_{eye}_fit.csv"), index=False, float_format="%.4f")
    if "decisions" in res:
        res["decisions"].to_csv(r.path(f"position_qc_{eye}_decisions_applied.csv"), index=False)
    vid_dir = Path(getattr(bs, "l_e_path" if eye == "left" else "r_e_path"))
    eye_videos = sorted(p for p in vid_dir.glob("*.mp4") if "DLC" not in p.name)
    (r.path(f"position_qc_{eye}_review.json")).write_text(json.dumps({
        "block_path": str(bp), "eye": eye, "frame_col": EYE[eye]["frame"],
        "video": str(eye_videos[0]) if eye_videos else None,
        "segments": f"position_qc_{eye}_segments.csv", "corrections": f"position_qc_{eye}_corrections.csv",
        "fit": f"position_qc_{eye}_fit.csv",
        "decisions": f"position_qc_{eye}_decisions.csv",
        "dlc_csv": str(res["dlc_csv"]), "threshold": float(cfg["threshold"]),
        "correction": "straight-line bridge of every ellipse parameter between the last good frame "
                      "before and the first good frame after the segment",
        "dry_run": dry_run}, indent=1))
    X, Y, L = res["keypoints"]
    cx, cy = res["raw_centre"]
    n_strip = 0
    if cfg.get("review_strips"):
        vids = eye_videos
        if vids:
            n_strip = render_review_strips(r.path(f"position_qc_{eye}_review.png"), vids[0], ev, X, Y, L,
                                           float(cfg["threshold"]), cx, cy, int(cfg["review_strips"]))
    fr = res["fit_report"]
    r.count(threshold=float(cfg["threshold"]), dlc_csv=res["dlc_csv"],
            fit_yield_pct=fr.get("yield_pct"), n_fitted=fr.get("n_fitted"), n_video_frames=fr.get("n_frames"),
            led_blink_frames=int(len(res["led_frames"])), jitter_frames_removed=int(len(res["jitter_frames"])),
            position_qc=res["qc_info"],
            position_qc_on_detected_saccade=int(ev.loc[ev.action == "flagged", "on_detected_saccade"].sum())
            if len(ev) else 0,
            review_events_drawn=n_strip,
            eye_data_rows=int(len(res["eye_data"])),
            eye_data_rows_with_centre=int(res["eye_data"]["center_x"].notna().sum()),
            noise_categories_present=res["noise_categories_present"],
            noise_frames_reapplied=res.get("noise_frames_reapplied", 0),
            other_eye_check=res.get("other_eye_check"))

    if not dry_run:
        sup = set_aside(analysis, eye, why, stamp)
        res["raw"].to_csv(analysis / EYE[eye]["csv"])
        res["eye_data"].to_csv(analysis / f"{EYE[eye]['data']}.csv")
        from eye_tracking_system_tools.preprocessing.ellipse_geometry_meta import write_ellipse_geometry_meta
        write_ellipse_geometry_meta(analysis, extra={"source": "rerun_from_dlc", "eye": eye,
                                                     "block_num": getattr(bs, "block_num", None),
                                                     "animal_call": getattr(bs, "animal_call", None)})
        append_epochs(bp, eye, category=CATEGORY_LED_BLINK, frames=res["led_frames"], replace_category=True)
        append_epochs(bp, eye, category=CATEGORY_POSITION_QC, frames=res["flagged"], replace_category=True)
        mark_needs_redo(analysis, eye, why, stamp, str(out_dir.relative_to(analysis)))
        r.count(superseded=str(sup.relative_to(analysis)), needs_redo=REDO)
        r.note(f"wrote {EYE[eye]['csv']}, {EYE[eye]['data']}.csv, noise_epochs_{eye}.csv "
               f"(led_blink, position_qc), needs_redo.json")
    else:
        r.note("dry run: nothing written in the block")

    info = res["qc_info"]
    readme = (f"# Re-run from DLC: {bp.name}, {eye} eye ({'dry run' if dry_run else 'written'})\n\n"
              f"Why: {why}. DLC csv: `{Path(res['dlc_csv']).name}`, cutoff {cfg['threshold']}: "
              f"ellipse yield {fr.get('yield_pct', float('nan')):.2f}%.\n"
              f"Eye position QC (spike-and-return): jump > {info['jump_px']:.2f} px, return within "
              f"{info['return_px']:.2f} px, <= {info['params']['max_frames']} frames; "
              f"{info['n_flagged_events']} events ({info['n_frames_flagged']} frames) flagged and "
              f"{'set to NaN' if info['apply_nan'] else 'catalogued only (report-only)'}, "
              f"{info['n_kept_no_evidence']} without keypoint evidence, {info['n_steps_left_alone']} steps left alone.\n"
              f"`position_qc_{eye}.csv`: every event; `position_qc_{eye}_review.png`: sample strips "
              f"(red frame = flagged).\n")
    return r.finish(readme)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    print(run(cfg, dry_run=a.dry_run))
    return 0


if __name__ == "__main__":
    main()
