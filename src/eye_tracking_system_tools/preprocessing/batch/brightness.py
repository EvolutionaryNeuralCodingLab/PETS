"""Headless eye-brightness extraction for PETS blocks (same steps as the GUI's Sync-tab batch).

Usage (on the server, with PETS installed or on PYTHONPATH):
    python -m eye_tracking_system_tools.preprocessing.batch brightness --animal PV_210 --date 2026_12_03 --blocks 012 [013 ...] [--workers N]

Per block it: prepares the eye videos (no conversion when every .mp4 exists; stamps LE videos
with _LE, as PETS always does), then writes analysis/eye_brightness_values_dict.pkl with the
automatic ROI. A block that already has the pkl is left as it is. Nothing is deleted.
"""
import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

ROOT = "/media/sil1/Data/Nimrod/experiments"


def run_block(animal, date, block):
    from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync

    t0 = time.time()
    try:
        bs = BlockSync(animal, date, block, ROOT)
        pkl = bs.analysis_path / "eye_brightness_values_dict.pkl"
        if pkl.is_file():
            return block, True, "pkl already there, left as it is"
        bs.handle_eye_videos()
        if not bs.le_videos or not bs.re_videos:
            return block, False, f"eye videos missing (LE={bs.le_videos}, RE={bs.re_videos})"
        bs.get_eye_brightness_vectors(use_auto_roi=True, create_if_missing=True, export=True)
        ok = pkl.is_file()
        return block, ok, f"{'written' if ok else 'NOT written'} in {(time.time() - t0) / 60:.1f} min"
    except Exception:
        return block, False, traceback.format_exc(limit=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animal", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--blocks", nargs="+", required=True)
    ap.add_argument("--root", default=ROOT, help="experiments root (default: the lab drive on the server)")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    print(f"start {time.strftime('%F %T')}  {a.animal}/{a.date} blocks={a.blocks} workers={a.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_set_root, initargs=(a.root,)) as ex:
        futs = [ex.submit(run_block, a.animal, a.date, b) for b in a.blocks]
        results = [f.result() for f in futs]
    for block, ok, detail in results:
        print(f"{'OK  ' if ok else 'FAIL'} block_{block}: {detail}", flush=True)
    print(f"done {time.strftime('%F %T')}", flush=True)
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


def _set_root(root):
    global ROOT
    ROOT = root


if __name__ == "__main__":
    main()
