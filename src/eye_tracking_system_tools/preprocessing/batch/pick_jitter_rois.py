"""Pick the jitter cross-correlation ROIs for many blocks in one sitting (on the Mac).

Usage:
    python -m eye_tracking_system_tools.preprocessing.batch pick_jitter_rois --root /Volumes/Data/Nimrod/experiments --animal PV_210 \
        --date 2026_12_03 --blocks 012 013 ... [--redo]

For each block it opens the GUI's own ROI dialog (QtRoiPickerDialog, the one "Compute jitter
report" uses) on the first frame of the left, then the right eye video. The rectangle from the
previous block is already drawn: press "Use ROI" to keep it, or drag a new one. Cancel skips
the block. Each block's choice goes to analysis/jitter_rois.json:
    {"left_roi": [x, y, w, h], "right_roi": [...], "left_video": <rel path>, "right_video": ...}
(the ROIs normalized as the GUI does). the jitter batch step reads that file on the server.
A block that already has jitter_rois.json is skipped unless --redo. Nothing else is written.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from PyQt6 import QtWidgets

from eye_tracking_system_tools.annotation.preprocessing_gui.qt_roi_picker import (
    _JITTER_ROI_INSTRUCTION,
    QtRoiPickerDialog,
    load_first_video_frame_bgr,
    normalize_correlation_roi,
)


def eye_video(block_path: Path, eye: str) -> Path:
    vids = sorted(p for p in (block_path / "eye_videos" / eye).rglob("*.mp4") if "DLC" not in str(p))
    if not vids:
        raise FileNotFoundError(f"no {eye} video in {block_path}")
    return vids[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/Volumes/Data/Nimrod/experiments")
    ap.add_argument("--animal", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--blocks", nargs="+", required=True)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    last = {"left_roi": None, "right_roi": None}
    for block in a.blocks:
        bp = Path(a.root) / a.animal / a.date / f"block_{block}"
        out = bp / "analysis" / "jitter_rois.json"
        if out.is_file() and not a.redo:
            prev = json.loads(out.read_text())
            last.update({k: prev[k] for k in ("left_roi", "right_roi")})
            print(f"block_{block}: jitter_rois.json already there, kept", flush=True)
            continue
        rec = {}
        for key, eye, side in (("left_roi", "LE", "Left"), ("right_roi", "RE", "Right")):
            vid = eye_video(bp, eye)
            dlg = QtRoiPickerDialog(load_first_video_frame_bgr(vid),
                                    title=f"{a.animal} block_{block} - {side} eye - jitter ROI",
                                    instruction=_JITTER_ROI_INSTRUCTION)
            if last[key] is not None:
                dlg.set_selection_rect(*last[key])
            dlg.raise_()
            dlg.activateWindow()
            if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted or dlg.selected_roi() is None:
                rec = None
                break
            rec[key] = normalize_correlation_roi(dlg.selected_roi())
            rec[key.replace("_roi", "_video")] = str(vid.relative_to(bp))
        if rec is None:
            print(f"block_{block}: skipped (cancelled)", flush=True)
            continue
        rec["picked_at"] = time.strftime("%F %T")
        rec["picked_with"] = "pick_jitter_rois.py (QtRoiPickerDialog)"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(rec, indent=2))
        last.update({k: rec[k] for k in ("left_roi", "right_roi")})
        print(f"block_{block}: L {rec['left_roi']}  R {rec['right_roi']} -> {out}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
