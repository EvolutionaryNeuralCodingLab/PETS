"""Headless Open Ephys event parsing for PETS blocks, with one verified TTL line map for all blocks.

Usage (on the server, with PETS installed or on PYTHONPATH):
    python -m eye_tracking_system_tools.preprocessing.batch oe_parse --animal PV_210 --date 2026_12_03 --blocks 013 014 ... \
        --line-map /path/to/ttl_manual_mapping.json [--workers N] [--dry-run]

The line map is the "manual_line_map" of a sidecar saved by the GUI's Manual TTL dialog
(e.g. PV_210 block_012: Arena_TTL 2, L_eye_TTL 8, R_eye_TTL 7, LED_driver 1, Arena_IR 4).

Per block:
1. writes oe_files/<rec>/events.csv if it is not there (raw OE files untouched);
2. checks the map against this block: rising edges on the L/R eye lines vs the LE/RE frame
   counts (from *_timestamps.csv). A mismatch over --tol, or eyes that fit better swapped,
   marks the block CHECK and nothing more is written for it;
3. finds the arena window on the Arena line with the GUI's automatic rule (gaps > 1 s;
   the longest stretch between gaps). No gap -> CHECK;
4. parses with the map and that window -> parsed_events.csv, and writes this block's own
   ttl_manual_mapping.json (the same format the GUI reads), marked with where the map came from.

A block that already has parsed_events.csv or ttl_manual_mapping.json is left as it is.
Nothing is deleted. --dry-run does steps 1-3 only (events.csv is still written).
"""
import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = "/media/sil1/Data/Nimrod/experiments"


def _frames(block_path: Path, eye: str):
    ts = list((block_path / "eye_videos" / eye).rglob("*_timestamps.csv"))
    return sum(len(pd.read_csv(p)) for p in ts) if ts else None


def _arena_window_auto(samples: np.ndarray, sample_rate: float, gap_ms: float):
    """Same rule as manual_ttl_dialog.compute_arena_window(mode='a'), without Qt."""
    gaps = np.where(np.diff(samples) / (sample_rate / 1000.0) > gap_ms)[0]
    if len(gaps) == 0:
        return None, 0
    if len(gaps) == 1:
        return {"arena_start_timestamp": int(samples[0]), "arena_end_timestamp": int(samples[-1]),
                "arena_start_index": 0}, 1
    if len(gaps) == 2:
        s, e = gaps[0], gaps[1]
    else:
        i = int(np.argmax(np.diff(gaps)))
        s, e = gaps[i], gaps[i + 1]
    return {"arena_start_timestamp": int(samples[s + 1]), "arena_end_timestamp": int(samples[e]),
            "arena_start_index": int(s) + 1}, len(gaps)


def run_block(animal, date, block, line_map, map_source, tol, gap_ms, dry_run):
    from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync

    t0 = time.time()
    try:
        channeldict = {int(v): str(k) for k, v in line_map.items()}
        bs = BlockSync(animal, date, block, ROOT, channeldict=channeldict)
        oe_dir = bs.block_path / "oe_files" / bs.oe_dirname
        parsed, sidecar, ev_csv = oe_dir / "parsed_events.csv", oe_dir / "ttl_manual_mapping.json", oe_dir / "events.csv"
        if parsed.is_file() or sidecar.is_file():
            return block, "SKIP", "parsed_events.csv or ttl_manual_mapping.json already there, left as it is"

        bs.oe_events_to_csv(align_to_zero=True)
        on = pd.read_csv(ev_csv)
        on = on[on["state"] == 1]
        counts = {int(k): int(v) for k, v in on.groupby("line").size().items()}
        le, re = _frames(bs.block_path, "LE"), _frames(bs.block_path, "RE")
        n_l, n_r = counts.get(line_map["L_eye_TTL"], 0), counts.get(line_map["R_eye_TTL"], 0)
        info = {"edges_per_line": counts, "LE_frames": le, "RE_frames": re,
                "L_line_edges": n_l, "R_line_edges": n_r}

        problems = []
        if not le or not re:
            problems.append("eye frame counts missing")
        else:
            rel = max(abs(n_l - le) / le, abs(n_r - re) / re)
            info["eye_mismatch_pct"] = round(100 * rel, 2)
            if rel > tol:
                problems.append(f"eye edges differ from frames by {100 * rel:.1f}%")
            if abs(n_l - re) + abs(n_r - le) < abs(n_l - le) + abs(n_r - re):
                problems.append("L/R eye lines fit better swapped")
        if counts.get(line_map.get("LED_driver", -1), 0) == 0:
            problems.append("no LED_driver edges")

        arena = np.sort(on[on["line"] == line_map["Arena_TTL"]]["sample_number"].to_numpy(dtype=np.int64))
        window, n_gaps = _arena_window_auto(arena, float(bs.sample_rate), gap_ms) if len(arena) > 1 else (None, 0)
        info.update({"arena_edges": int(len(arena)), "arena_gaps": n_gaps, "arena_window": window})
        if window is None:
            problems.append("no arena window found automatically")
        else:
            info["arena_window_edges"] = int(np.sum((arena >= window["arena_start_timestamp"])
                                                    & (arena <= window["arena_end_timestamp"])))
            info["arena_window_s"] = round((window["arena_end_timestamp"] - window["arena_start_timestamp"])
                                           / float(bs.sample_rate), 1)
            top = list((bs.block_path / "arena_videos" / "videos" / "frames_timestamps").glob("top_*.csv"))
            if top:
                info["arena_video_frames"] = sum(len(pd.read_csv(p)) for p in top)
                d = info["arena_window_edges"] - info["arena_video_frames"]
                if abs(d) > 2:
                    problems.append(f"arena window has {d:+d} edges vs the top camera's frames")
            else:
                problems.append("no top-camera frames_timestamps to check the arena window")
        if problems:
            info["problems"] = problems
            return block, "CHECK", info
        if dry_run:
            return block, "DRY", info

        bs.oe_events, bs.arena_vid_first_t, bs.arena_vid_last_t = bs.oe_events_parser(
            ev_csv, bs.channeldict, arena_channel_name="Arena_TTL", export_path=parsed,
            auto_break_selection=False, manual_line_map=line_map, arena_window=window,
            gap_threshold_ms=gap_ms,
        )
        sidecar.write_text(json.dumps({
            "block_path": str(bs.block_path), "events_csv": str(ev_csv),
            "sample_rate": float(bs.sample_rate), "manual_line_map": line_map,
            "arena_window": window, "led_driver_missing": False,
            "line_map_from": map_source, "arena_window_from": f"automatic (gaps > {gap_ms:g} ms)",
            "written_by": "PETS preprocessing/batch/oe_parse.py", "written_at": time.strftime("%F %T"),
        }, indent=2))
        ev = bs.oe_events
        info["parsed_non_null"] = {str(c): int(ev[c].notna().sum()) for c in ev.columns}
        info["minutes"] = round((time.time() - t0) / 60, 1)
        return block, "OK", info
    except Exception:
        return block, "FAIL", traceback.format_exc(limit=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animal", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--blocks", nargs="+", required=True)
    ap.add_argument("--root", default=ROOT, help="experiments root (default: the lab drive on the server)")
    ap.add_argument("--line-map", required=True, help="a GUI ttl_manual_mapping.json")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tol", type=float, default=0.01, help="largest eye edges/frames mismatch (fraction)")
    ap.add_argument("--gap-ms", type=float, default=1000.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src = json.loads(Path(a.line_map).read_text())
    line_map = {k: int(v) for k, v in src["manual_line_map"].items()}
    for role in ("Arena_TTL", "L_eye_TTL", "R_eye_TTL", "LED_driver"):
        if role not in line_map:
            sys.exit(f"line map has no {role}")
    print(f"start {time.strftime('%F %T')}  {a.animal}/{a.date} blocks={a.blocks} map={line_map} "
          f"dry_run={a.dry_run}", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_set_root, initargs=(a.root,)) as ex:
        futs = [ex.submit(run_block, a.animal, a.date, b, line_map, a.line_map, a.tol, a.gap_ms, a.dry_run)
                for b in a.blocks]
        results = [f.result() for f in futs]
    for block, status, detail in results:
        print(f"{status:5s} block_{block}: " + (json.dumps(detail) if isinstance(detail, dict) else str(detail)),
              flush=True)
    print(f"done {time.strftime('%F %T')}", flush=True)
    sys.exit(0 if all(s in ("OK", "SKIP", "DRY") for _, s, _ in results) else 1)


def _set_root(root):
    global ROOT
    ROOT = root


if __name__ == "__main__":
    main()
