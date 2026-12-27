"""Headless jitter report (the Sync tab's "Compute jitter report") for many blocks, in parallel.

Usage (on the server, with PETS installed or on PYTHONPATH):
    python -m eye_tracking_system_tools.preprocessing.batch jitter --animal PV_210 --date 2026_12_03 --blocks 012 013 ... [--workers 16]

Needs analysis/jitter_rois.json in each block (from pick_jitter_rois.py). Each eye of each
block is one task, run with PETS's own compute_cross_correlation_standalone (correlation with
the first frame, as the GUI does). When both eyes of a block are done, it writes
analysis/jitter_report_dict.pkl in the same form the GUI writes ({"left_eye": ..., "right_eye": ...},
raw, LED blinks not removed). The GUI then loads it instead of asking for ROIs, and
"Correct jitter" uses it after the sync steps. A block that already has the pkl is left as it
is. Nothing is deleted.
"""
import argparse
import multiprocessing as mp
import queue as queue_mod
import json
import os
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tqdm import tqdm

ROOT = "/media/sil1/Data/Nimrod/experiments"


def run_eye(block_path: str, eye_key: str, video_rel: str, roi, task_id=None, queue=None):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from eye_tracking_system_tools.preprocessing.block_sync_core import compute_cross_correlation_standalone

    t0 = time.time()
    try:
        cb = None
        if queue is not None:
            def cb(cur, total):
                queue.put((task_id, cur, total))
        d = compute_cross_correlation_standalone(str(Path(block_path) / video_rel), roi, show_progress=False,
                                                 progress_callback=cb)
        return eye_key, d, round((time.time() - t0) / 60, 1), None
    except Exception:
        return eye_key, None, round((time.time() - t0) / 60, 1), traceback.format_exc(limit=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animal", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--blocks", nargs="+", required=True)
    ap.add_argument("--root", default=ROOT, help="experiments root (default: the lab drive on the server)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--log", default=None, help="plain log file (results only)")
    ap.add_argument("--progress", default=None, help="progress table, rewritten every 15 s")
    a = ap.parse_args()

    def log(msg):
        print(msg, flush=True) if a.log is None else None
        if a.log:
            with open(a.log, "a") as fh:
                fh.write(msg + "\n")

    log(f"start {time.strftime('%F %T')}  {a.animal}/{a.date} blocks={a.blocks} workers={a.workers}")

    jobs, pending = [], {}
    for block in a.blocks:
        bp = Path(a.root) / a.animal / a.date / f"block_{block}"
        pkl, rois = bp / "analysis" / "jitter_report_dict.pkl", bp / "analysis" / "jitter_rois.json"
        if pkl.is_file():
            log(f"SKIP block_{block}: jitter_report_dict.pkl already there")
            continue
        if not rois.is_file():
            log(f"SKIP block_{block}: no jitter_rois.json")
            continue
        r = json.loads(rois.read_text())
        pending[block] = {}
        for eye_key, side in (("left_eye", "left"), ("right_eye", "right")):
            jobs.append((block, str(bp), eye_key, r[f"{side}_video"], r[f"{side}_roi"]))

    ok = True
    prog_path = Path(a.progress) if a.progress else None
    names = [f"block_{b} {ek.split('_')[0][0].upper()}E" for b, _, ek, _, _ in jobs]
    state = {i: [0, 0, None, None] for i in range(len(jobs))}  # cur, total, t_start, t_end
    bars = {i: tqdm(total=1, desc=names[i], position=i, unit="fr", dynamic_ncols=True, leave=True)
            for i in range(len(jobs))}

    def write_progress():
        if prog_path is None:
            return
        now = time.time()
        lines = [f"jitter progress {time.strftime('%F %T')}  ({sum(1 for s in state.values() if s[3])}/{len(jobs)} videos done)"]
        for i, (cur, tot, t0, t1) in state.items():
            pct = 100 * cur / tot if tot else 0
            if t1:
                eta = f"done in {(t1 - t0) / 60:.1f} min"
            elif t0 and cur:
                rate = cur / (now - t0)
                eta = f"{rate:5.0f} fr/s, ~{(tot - cur) / rate / 60:.1f} min left"
            else:
                eta = "waiting"
            lines.append(f"{names[i]:16s} [{'#' * int(pct // 5):20s}] {pct:5.1f}%  {cur:>7}/{tot:<7} {eta}")
        prog_path.write_text("\n".join(lines) + "\n")

    with mp.Manager() as mgr, ProcessPoolExecutor(max_workers=a.workers) as ex:
        q = mgr.Queue()
        futs = {ex.submit(run_eye, bp, ek, vid, roi, i, q): (i, block, bp)
                for i, (block, bp, ek, vid, roi) in enumerate(jobs)}
        left, last_write = set(futs), 0.0
        while left:
            try:
                drain_until = time.time() + 1.0
                while time.time() < drain_until:
                    i, cur, tot = q.get(timeout=1.0)
                    st = state[i]
                    if st[2] is None:
                        st[2] = time.time()
                    st[0], st[1] = cur, tot
                    bars[i].total = tot
                    bars[i].n = cur
                    bars[i].refresh()
            except queue_mod.Empty:
                pass
            for f in [f for f in left if f.done()]:
                left.discard(f)
                i, block, bp = futs[f]
                eye_key, d, minutes, err = f.result()
                state[i][3] = time.time()
                if state[i][2] is None:
                    state[i][2] = state[i][3] - minutes * 60
                if err:
                    ok = False
                    tqdm.write(f"FAIL block_{block} {eye_key} ({minutes} min): {err}")
                    log(f"FAIL block_{block} {eye_key} ({minutes} min): {err}")
                    pending[block][eye_key] = None
                    continue
                pending[block][eye_key] = d
                dist = d["top_correlation_dist"]
                msg = (f"eye  block_{block} {eye_key}: {len(dist)} frames in {minutes} min, "
                       f"median corr {sorted(d['top_correlation_values'])[len(dist) // 2]:.3f}, "
                       f"max dist {max(dist):.1f}px")
                tqdm.write(msg)
                log(msg)
                if len(pending[block]) == 2 and all(v is not None for v in pending[block].values()):
                    out = Path(bp) / "analysis" / "jitter_report_dict.pkl"
                    with open(out, "wb") as fh:
                        pickle.dump({"left_eye": pending[block]["left_eye"],
                                     "right_eye": pending[block]["right_eye"]}, fh)
                    tqdm.write(f"OK   block_{block}: wrote {out}")
                    log(f"OK   block_{block}: wrote {out}")
            if time.time() - last_write > 15 or not left:
                write_progress()
                last_write = time.time()
    for b in bars.values():
        b.close()
    log(f"done {time.strftime('%F %T')}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
