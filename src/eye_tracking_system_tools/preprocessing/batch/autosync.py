"""Automatic eye sync + DLC + jitter for PETS blocks: the Sync tab's steps 2-5 without a person.

Usage (on the server, with PETS installed or on PYTHONPATH):
    python -m eye_tracking_system_tools.preprocessing.batch autosync --animal PV_210 --date 2026_12_03 --blocks 012 ... \
        [--dlc-threshold 0.7] [--dlc-threshold-left 0.5] [--dlc-threshold-right 0.7] [--max-distance 50] [--diff-threshold 5] [--gap 24] \
        [--workers 8] [--dry-run] [--arena-check /path/to/arena_sync_check.py]

Per block:
 1. Back up: every existing analysis/*.csv and *.json is COPIED to
    analysis/_superseded_<YYYYmmdd_HHMM>_autosync/ before anything is written. Nothing is deleted.
 2. Load the block as the GUI does (eye videos, parsed OE events, eye brightness pkl) and build
    the simple sync (eye frame 0 at the first eye TTL, later frames by the camera's own clock).
 3. Shift, by cross-correlation around each LED blink: the OE gives each blink's OFF->ON window
    (found by interval, so either wiring works). For every blink, the eye's brightness drop
    (1 - value / local median, +-30 rows) is cross-correlated with a box that is 1 on rows whose
    OE time falls inside OFF->ON, over lags -15..+15 rows. Each eye gets ONE shift: the median
    lag. The block is FLAGGED and left unwritten when fewer than 90% of the blinks are within
    +-1 row of that median, when the lag drifts by >= 1 row across the block, or when fewer than
    5 blinks were found.
 4. GUI steps 3-4: build_final_sync_df_merge_nearest (60 fps, tol 0.9), verify_final_df_against_sources,
    export_final_sync_df (final_sync_df.csv + blocksync_df.csv). Residual lags are re-measured.
 5. Read DLC + ellipses (threshold --dlc-threshold, or per eye --dlc-threshold-left/-right; overwrite), Correct jitter (existing jitter
    report) + catalogue LED blinks into the noise epochs, jitter outlier removal
    (find_jittery_frames with --max-distance/--diff-threshold/--gap), then create_eye_data +
    export_eye_data_2d (left/right_eye_data.csv): the state the GUI's Verify step starts from.
 6. Optional arena check (arena_sync_check.py on the new final_sync_df).
Writes analysis/autosync_report.json per block and prints one line per block.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = "/media/sil1/Data/Nimrod/experiments"
HALF, MAXLAG = 30, 15


def blink_lags(df, off, on):
    """Per-blink lag (rows) that best moves this eye's brightness drop onto the OE OFF->ON window."""
    d = df.sort_values("oe_sample") if "oe_sample" in df.columns else df.sort_index()
    t = (d["oe_sample"] if "oe_sample" in d.columns else d.index.to_series()).to_numpy(dtype=np.int64)
    b = d["brightness"].to_numpy(dtype=float)
    lags, used = [], []
    for k, (s_off, s_on) in enumerate(zip(off, on)):
        c = int(np.searchsorted(t, s_off))
        lo, hi = c - HALF, c + HALF + 1
        if lo - MAXLAG < 0 or hi + MAXLAG > len(t):
            continue
        w = b[lo:hi]
        if np.sum(np.isfinite(w)) < HALF:
            continue
        drop = 1.0 - w / np.nanmedian(w)
        drop = np.nan_to_num(drop, nan=0.0)
        if drop.max() < 0.5:          # no clear dark frame near this blink
            continue
        box = ((t >= s_off) & (t < s_on)).astype(float)
        scores = [float(np.dot(drop, box[lo + L: hi + L])) for L in range(-MAXLAG, MAXLAG + 1)]
        if max(scores) <= 0:
            continue
        lags.append(int(np.argmax(scores)) - MAXLAG)
        used.append(k)
    return np.array(lags, int), np.array(used, int)


def judge(lags, used, min_blinks=5, max_drift=1.0):
    if len(lags) < min_blinks:
        return None, f"only {len(lags)} blinks with a visible drop"
    m = int(np.median(lags))
    within = float(np.mean(np.abs(lags - m) <= 1))
    slope = np.polyfit(used, lags, 1)[0] if len(set(used)) > 1 else 0.0
    drift = float(abs(slope) * (used.max() - used.min()))
    if within < 0.9:
        return None, f"lags too spread ({within:.0%} within +-1 of median {m})"
    if drift >= max_drift:
        return None, f"lag drifts by {drift:.1f} rows across the block"
    return m, f"median {m}, {within:.0%} within +-1, drift {drift:.2f} rows"


def run_block(animal, date, block, a):
    from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync
    from eye_tracking_system_tools.preprocessing.block_sync_core import (
        drop_pandas_index_artifact_columns, led_blink_windows_from_oe_events)
    from eye_tracking_system_tools.preprocessing.notebook_helpers import (
        build_final_sync_df_merge_nearest, export_eye_data_2d, export_final_sync_df, find_jittery_frames,
        load_final_sync_df, shift_eye_df_by_index, simple_sync_build, verify_final_df_against_sources)
    from eye_tracking_system_tools.preprocessing.noise_epochs import CATEGORY_LED_BLINK, append_epochs

    t0 = time.time()
    rep = {"block": block, "dry_run": a.dry_run}
    try:
        bp = Path(ROOT) / animal / date / f"block_{block}"
        side = next((bp / "oe_files").glob("*/ttl_manual_mapping.json"))
        line_map = json.loads(side.read_text())["manual_line_map"]
        bs = BlockSync(animal, date, block, ROOT, channeldict={int(v): k for k, v in line_map.items()})
        ap = Path(bs.analysis_path)

        if not a.dry_run:
            backup = ap / f"_superseded_{time.strftime('%Y%m%d_%H%M')}_autosync"
            olds = [p for p in ap.iterdir() if p.is_file() and p.suffix in (".csv", ".json")]
            if olds:
                backup.mkdir()
                for p in olds:
                    shutil.copyfile(p, backup / p.name)
                rep["backup"] = f"{backup.name} ({len(olds)} files copied)"

        bs.handle_eye_videos()
        bs.parse_open_ephys_events(overwrite=False, interactive_on_fail=False)
        bs.oe_events = drop_pandas_index_artifact_columns(bs.oe_events)
        bs.get_eye_brightness_vectors(create_if_missing=False, export=False)
        df_l, df_r = simple_sync_build(bs, export=not a.dry_run)

        off, on = led_blink_windows_from_oe_events(bs.oe_events, float(bs.sample_rate))
        rep["oe_blinks"] = int(len(off))
        shifts = {}
        for eye, df in (("left", df_l), ("right", df_r)):
            lags, used = blink_lags(df, off, on)
            m, why = judge(lags, used, a.min_blinks, a.max_drift)
            rep[f"{eye}_lags"] = {int(k): int(v) for k, v in zip(used, lags)}
            rep[f"{eye}_judgement"] = why
            shifts[eye] = m
        rep["shift_left"], rep["shift_right"] = shifts["left"], shifts["right"]
        if shifts["left"] is None or shifts["right"] is None:
            rep["status"] = "FLAGGED (nothing written past the backup and simple sync)"
            return rep
        df_l2 = shift_eye_df_by_index(df_l, shifts["left"])
        df_r2 = shift_eye_df_by_index(df_r, shifts["right"])
        for eye, df in (("left", df_l2), ("right", df_r2)):
            lags, _ = blink_lags(df, off, on)
            rep[f"{eye}_residual"] = {str(k): int(v) for k, v in zip(*np.unique(lags, return_counts=True))}
        if a.dry_run:
            rep["status"] = "DRY (shifts measured, nothing written)"
            return rep

        final_df = build_final_sync_df_merge_nearest(bs, df_l2, df_r2, target_fps=60.0, tol_frac=0.9,
                                                     export_csv=False)
        ver = verify_final_df_against_sources(bs, final_df, df_l2, df_r2, target_fps=60.0, tol_frac=0.9)
        rep["verify"] = {str(k): (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                         for k, v in ver.items()}
        export_final_sync_df(bs, final_df, overwrite=True)

        load_final_sync_df(bs, verbose=False)
        bs.read_dlc_data(threshold_to_use=a.dlc_threshold, export=True, overwrite=True,
                         threshold_left=getattr(a, "dlc_threshold_left", None),
                         threshold_right=getattr(a, "dlc_threshold_right", None))
        rep["dlc"] = {k: {kk: (vv if isinstance(vv, (int, float, str)) else str(vv)) for kk, vv in v.items()}
                      for k, v in (bs.dlc_ellipse_fit_report or {}).items() if isinstance(v, dict)}
        bs.get_jitter_reports(export=False, overwrite=False, remove_led_blinks=False, sort_on_loading=True)
        bs.correct_jitter()
        bs.find_led_blink_frames(plot=False)
        for eye, attr in (("left", "led_blink_frames_l"), ("right", "led_blink_frames_r")):
            _, n_frames, n_epochs = append_epochs(bp, eye, category=CATEGORY_LED_BLINK,
                                                  frames=[] if getattr(bs, attr, None) is None else getattr(bs, attr),
                                                  replace_category=True)
            rep[f"{eye}_led_blink_epochs"] = int(n_epochs)
        for eye in ("left", "right"):
            _, vid = find_jittery_frames(bs, eye, a.max_distance, a.diff_threshold, gap_to_bridge=a.gap)
            vid = np.asarray(vid, dtype=int)
            bs.remove_eye_datapoints_based_on_video_frames(eye, indices_to_nan=vid)
            rep[f"{eye}_jitter_frames_removed"] = int(len(vid))
        bs.create_eye_data()
        export_eye_data_2d(bs)

        if a.arena_check:
            out = subprocess.run([sys.executable, a.arena_check, str(bp)], capture_output=True, text=True)
            rep["arena_check"] = "ok" if out.returncode == 0 else out.stderr[-800:]
        rep["status"] = "OK"
    except Exception:
        rep["status"] = "FAIL"
        rep["error"] = traceback.format_exc(limit=5)
    finally:
        rep["minutes"] = round((time.time() - t0) / 60, 1)
        try:
            if not a.dry_run:
                (Path(ROOT) / animal / date / f"block_{block}" / "analysis" / "autosync_report.json").write_text(
                    json.dumps(rep, indent=2, default=str))
        except Exception:
            pass
    return rep


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--animal", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--blocks", nargs="+", required=True)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--dlc-threshold", type=float, default=0.7)
    ap.add_argument("--dlc-threshold-left", type=float, default=None,
                    help="left-eye DLC cutoff; defaults to --dlc-threshold")
    ap.add_argument("--dlc-threshold-right", type=float, default=None,
                    help="right-eye DLC cutoff; defaults to --dlc-threshold")
    ap.add_argument("--max-distance", type=int, default=50)
    ap.add_argument("--diff-threshold", type=int, default=5)
    ap.add_argument("--gap", type=int, default=24)
    ap.add_argument("--min-blinks", type=int, default=5)
    ap.add_argument("--max-drift", type=float, default=1.0, help="flag when the lag drifts by this many rows or more")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--arena-check", default=None, help="path to arena_sync_check.py")
    a = ap.parse_args()
    ROOT = a.root
    print(f"start {time.strftime('%F %T')} {a.animal}/{a.date} {a.blocks} dry_run={a.dry_run}", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_set_root, initargs=(ROOT,)) as ex:
        reps = list(ex.map(run_block, [a.animal] * len(a.blocks), [a.date] * len(a.blocks), a.blocks,
                           [a] * len(a.blocks)))
    for r in reps:
        lj, rj = r.get("left_judgement", ""), r.get("right_judgement", "")
        print(f"{r['status'].split()[0]:7s} block_{r['block']}: shift L={r.get('shift_left')} R={r.get('shift_right')} "
              f"| L {lj} | R {rj} | residual L {r.get('left_residual')} R {r.get('right_residual')} "
              f"| {r['minutes']} min", flush=True)
        if r.get("error"):
            print(r["error"], flush=True)
    print(json.dumps(reps, default=str), file=open(f"autosync_{a.animal}_{a.date}.json", "w"))
    print(f"done {time.strftime('%F %T')}", flush=True)


def _set_root(root):
    global ROOT
    ROOT = root


if __name__ == "__main__":
    main()
