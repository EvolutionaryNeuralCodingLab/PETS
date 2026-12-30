"""Open Ephys time of every video frame, corrected for the eye cameras' delay.

An eye picture reaches Open Ephys late: the camera computer sends its "new frame" signal only
after the frame is complete. For each eye this module

1. checks that the left and right camera signals are not crossed (frames against signals),
2. puts the camera's own frame timestamps on the Open Ephys clock with a straight line through
   all the signals, so that no single signal decides,
3. measures the delay from the LED blinks: the LEDs go off for ~32 ms about once a minute, and
   Open Ephys knows when. The picture is read row by row, so the delay is measured per row and
   taken at the pupil's row,
4. subtracts it, in milliseconds.

``write_frame_times`` saves one table per video source in ``analysis/frame_times/``.

What it assumes: both clocks run steadily, and the light goes off together with its signal.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from eye_tracking_system_tools.preprocessing.block_sync_core import (
    _get_fs,
    _read_eye_internal_seconds,
    build_eye_df_simple,
    led_blink_windows_from_oe_events,
)

FOLDER = "frame_times"
USUAL_DELAY_MS = 28.0        # mid picture; four eyes of PV_288 and PV_143, 28-30 ms at the pupil
USUAL_RANGE_MS = (15.0, 40.0)
MIN_BLINKS = 5
MAX_SPREAD_MS = 8.0          # half a frame
MAX_DRIFT_MS = 8.0
BANDS = 16                   # horizontal bands the picture is cut into
AROUND = 6                   # frames read on each side of a blink


class CrossedCameraSignals(RuntimeError):
    """The left camera's signals are labelled as the right camera's, and the reverse."""


# ------------------------------------------------------------------ whose signal is whose

def _off_line(t_ms, signal_ms) -> float:
    """How far (ms, rms) the frames are from a straight line through the signals."""
    n = min(len(t_ms), len(signal_ms))
    if n < 10:
        return float("nan")
    fit = np.polyfit(t_ms[:n] - t_ms[0], signal_ms[:n], 1)
    return float(np.sqrt(np.mean((signal_ms[:n] - np.polyval(fit, t_ms[:n] - t_ms[0])) ** 2)))


def camera_signals(t_left, t_right, sig_left, sig_right) -> tuple[str, str]:
    """``("in order" | "crossed" | "cannot tell", reason)`` for the two eye cameras' signals.

    By number: each camera sends one signal per frame. When the two videos are too alike for
    that, by timing: skipped frames leave the same gaps in a camera's timestamps and its signals.
    """
    frames, signals = (len(t_left), len(t_right)), (len(sig_left), len(sig_right))
    as_is = abs(frames[0] - signals[0]) + abs(frames[1] - signals[1])
    swapped = abs(frames[0] - signals[1]) + abs(frames[1] - signals[0])
    why = f"frames {frames[0]}/{frames[1]}, signals {signals[0]}/{signals[1]} (left/right)"
    if abs(as_is - swapped) >= 6 and min(as_is, swapped) <= 0.25 * max(as_is, swapped):
        return ("in order" if as_is < swapped else "crossed"), why
    a = _off_line(t_left, sig_left) + _off_line(t_right, sig_right)
    b = _off_line(t_left, sig_right) + _off_line(t_right, sig_left)
    why += f"; off the line {a:.1f} ms as labelled, {b:.1f} ms swapped"
    if min(as_is, swapped) <= 5 and max(a, b) > 1.5 * min(a, b):
        return ("in order" if a < b else "crossed"), why
    return "cannot tell", why


# ------------------------------------------------------------------ the two clocks

def camera_to_oe(t_ms, signal_ms) -> tuple[np.ndarray, dict]:
    """Open Ephys time (ms) of each frame, by a straight line through all the signals.

    Falls back to the first signal when the signals do not belong one to one to the frames.
    """
    t = np.asarray(t_ms, float) - t_ms[0]
    s = np.asarray(signal_ms, float)
    n = min(len(t), len(s))
    if abs(len(t) - len(s)) <= max(5, 0.001 * len(t)) and n > 100:
        fit = np.polyfit(t[:n], s[:n], 1)
        for _ in range(3):  # a stalled computer sends a few signals up to 0.6 s late
            off = s[:n] - np.polyval(fit, t[:n])
            keep = np.abs(off - np.median(off)) < 25
            if keep.sum() < 0.9 * n:
                break
            fit = np.polyfit(t[:n][keep], s[:n][keep], 1)
        off = s[:n] - np.polyval(fit, t[:n])
        if np.percentile(np.abs(off), 95) < 25 and abs(fit[0] - 1) < 1e-3:
            return np.polyval(fit, t), {
                "clock": "line through all signals",
                "signal_scatter_ms": round(float(np.percentile(np.abs(off), 95)), 1),
                "first_signal_off_ms": round(float(off[0]), 1),
            }
    return s[0] + t, {"clock": "first signal only", "signal_scatter_ms": None,
                      "first_signal_off_ms": 0.0}


# ------------------------------------------------------------------ the delay, from the LED blinks

def blink_delays(video, frame_ms, blink_ms) -> tuple[np.ndarray, int]:
    """Delay (ms) of each LED blink in each horizontal band: array (blinks, BANDS), and the
    picture's height. NaN where the band does not go dark."""
    frame_ms = np.asarray(frame_ms, float)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    edges = np.linspace(0, height, BANDS + 1).astype(int)
    out = []
    try:
        for mid in np.asarray(blink_ms, float):
            c = int(np.searchsorted(frame_ms, mid + USUAL_DELAY_MS))
            first = c - AROUND
            if first < 0 or c + AROUND >= len(frame_ms):
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            light = np.full((2 * AROUND + 1, BANDS), np.nan)
            for k in range(2 * AROUND + 1):
                ok, img = cap.read()
                if not ok:
                    break
                rows = img[:, :, 0].mean(axis=1)
                light[k] = [rows[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]
            if not np.isfinite(light).all():
                continue
            whole = light.mean(axis=1)
            dark = int(np.argmin(whole))
            if dark < 3 or dark > 2 * AROUND - 2 or whole[dark] > 0.6 * np.median(whole):
                continue
            # The camera brightens the picture after a blink: compare with the frames before it.
            before = np.median(light[: dark - 1], axis=0)
            loss = np.clip(1 - light / np.where(before > 0, before, np.nan), 0, None)
            loss[loss < 0.05] = 0
            near = np.abs(np.arange(len(light)) - dark) <= 3
            loss[~near] = 0
            total = np.nansum(loss, axis=0)
            t = frame_ms[first: first + len(light)]
            with np.errstate(invalid="ignore", divide="ignore"):
                centre = np.nansum(loss * t[:, None], axis=0) / total
            out.append(np.where(total > 0.5, centre - mid, np.nan))
    finally:
        cap.release()
    return (np.array(out) if out else np.empty((0, BANDS))), height


def delay_at_row(delays, height: int, row: float) -> dict | None:
    """Delay at one picture row from ``blink_delays``: median, spread between blinks, drift."""
    if len(delays) == 0:
        return None
    y = (np.arange(BANDS) + 0.5) * height / BANDS
    middle = np.nanmedian(delays, axis=0) if np.isfinite(delays).any() else np.full(BANDS, np.nan)
    ok = np.isfinite(middle) & (np.isfinite(delays).sum(axis=0) >= max(1, len(delays) / 2))
    if ok.sum() < 4:
        return None
    slope, base = np.polyfit(y[ok], middle[ok], 1)
    # Each blink's own delay, once the row-by-row reading is taken out.
    each = np.nanmedian((delays - (base + slope * y))[:, ok], axis=1)
    each = each[np.isfinite(each)]
    trend = np.polyfit(np.arange(len(each)), each, 1)[0] * (len(each) - 1) if len(each) > 2 else 0.0
    return {
        "delay_ms": round(float(base + slope * row + np.median(each)), 1),
        "spread_ms": round(float(1.4826 * np.median(np.abs(each - np.median(each)))), 1),
        "drift_ms": round(float(trend), 1),
        "blinks": int(len(each)),
        "top_to_bottom_ms": round(float(-slope * height), 1),
    }


def pupil_row(eye_folder) -> float | None:
    """The pupil's usual row in the picture, from the eye's DLC file; None without one."""
    from eye_tracking_system_tools.preprocessing.dlc_csv_io import resolve_dlc_csv

    try:
        d = pd.read_csv(resolve_dlc_csv(eye_folder, None), header=1, low_memory=False).iloc[1:]
        cols = [c for c in d.columns if "Pupil" in c]
        y = d[cols[1::3]].apply(pd.to_numeric).to_numpy(float)
        p = d[cols[2::3]].apply(pd.to_numeric).to_numpy(float)
        y = y[p > 0.7]
        return float(np.median(y)) if y.size else None
    except (OSError, ValueError, KeyError, IndexError, RuntimeError):
        return None


# ------------------------------------------------------------------ aligning a block

def align_eyes(block, *, use_leds: bool = True):
    """``(left, right, report)``: the tables of ``simple_sync_build`` with corrected times.

    ``report[eye]["status"]`` is ``measured``, ``usual delay`` (no usable blinks: the setup's
    usual delay) or ``needs a look`` (the blinks disagree: the delay is NOT removed).
    Raises ``CrossedCameraSignals`` when left and right are exchanged.
    ``use_leds=False`` when the LED events were typed in from the video: they hold no delay.
    """
    fs = _get_fs(block)
    t = {eye: _read_eye_internal_seconds(block, eye) * 1000 for eye in ("left", "right")}
    sig = {eye: np.sort(block.oe_events[col].dropna().to_numpy(float)) * 1000 / fs
           for eye, col in (("left", "L_eye_TTL"), ("right", "R_eye_TTL"))}
    verdict, why = camera_signals(t["left"], t["right"], sig["left"], sig["right"])
    if verdict == "crossed":
        raise CrossedCameraSignals(
            f"The left and right camera signals are crossed: {why}. "
            "Exchange L_eye_TTL and R_eye_TTL in Manual TTL mapping, then build again."
        )
    off, on = led_blink_windows_from_oe_events(block.oe_events, fs)
    n = min(len(off), len(on))
    blinks = (off[:n] + on[:n]) / 2 * 1000 / fs if use_leds else np.array([])

    report = {"made": datetime.now().isoformat(timespec="seconds"), "sample_rate_hz": fs,
              "camera_signals": verdict, "camera_signals_why": why}
    tables = {}
    for eye in ("left", "right"):
        times, r = camera_to_oe(t[eye], sig[eye])
        video = (block.le_videos if eye == "left" else block.re_videos)[0]
        delays, height = blink_delays(video, times, blinks)
        row = pupil_row(block.l_e_path if eye == "left" else block.r_e_path)
        r["at"] = "pupil's row" if row is not None else "middle of the picture"
        r["row"] = round(row if row is not None else height / 2)
        found = delay_at_row(delays, height, r["row"])
        r.update(found or {"delay_ms": None, "spread_ms": None, "drift_ms": None,
                           "blinks": 0, "top_to_bottom_ms": None})
        notes = []
        if r["blinks"] < MIN_BLINKS:
            r["status"], removed = "usual delay", USUAL_DELAY_MS
            notes.append(f"{r['blinks']} usable LED blinks: the usual {USUAL_DELAY_MS:g} ms was removed")
            if r["clock"].startswith("first"):
                notes.append("the time rests on the first signal alone")
        elif r["spread_ms"] > MAX_SPREAD_MS or abs(r["drift_ms"]) > MAX_DRIFT_MS:
            r["status"], removed = "needs a look", 0.0
            notes.append("the blinks do not agree with each other: nothing was removed, align by hand")
        else:
            r["status"], removed = "measured", r["delay_ms"]
            if not USUAL_RANGE_MS[0] <= removed <= USUAL_RANGE_MS[1]:
                notes.append(f"outside the usual {USUAL_RANGE_MS[0]:g}-{USUAL_RANGE_MS[1]:g} ms")
        r["removed_ms"], r["by_hand_ms"], r["notes"] = removed, 0.0, notes
        df = build_eye_df_simple(block, eye).reset_index(drop=True)
        df["oe_sample"] = np.round((times[df["frame_idx"]] - removed) * fs / 1000).astype(np.int64)
        df["oe_time_s"] = df["oe_sample"] / fs
        tables[eye] = df.set_index("oe_sample")
        report[eye] = r
    return tables["left"], tables["right"], report


def shift_eye_df_by_ms(df: pd.DataFrame, ms: float, fs: float) -> pd.DataFrame:
    """Move an eye's trace in time: positive is later. Frames keep their real spacing."""
    out = df.copy()
    name = df.index.name
    out.index = df.index.to_numpy(np.int64) + int(round(ms * fs / 1000))
    out.index.name = name
    out["oe_time_s"] = out.index.to_numpy(float) / fs
    return out


def add_by_hand(report: dict | None, left_ms: float, right_ms: float) -> dict:
    """The report after a shift by hand; a fresh one when nothing was aligned before."""
    out = copy.deepcopy(report) if report else {
        "made": datetime.now().isoformat(timespec="seconds"),
        "camera_signals": "not checked", "camera_signals_why": "aligned by hand only",
        **{eye: {"status": "by hand only", "removed_ms": 0.0, "blinks": 0, "by_hand_ms": 0.0,
                 "notes": []} for eye in ("left", "right")},
    }
    for eye, ms in (("left", left_ms), ("right", right_ms)):
        out[eye]["by_hand_ms"] = round(out[eye]["by_hand_ms"] + float(ms), 1)
    return out


def add_note(report: dict | None, eye: str, note: str) -> dict | None:
    if report is None:
        return None
    out = copy.deepcopy(report)
    out[eye]["notes"].append(note)
    return out


def describe_arena(r: dict) -> str:
    if "blinks_seen" not in r or "offset_ms" not in r:
        return f"Arena video: not checked ({r.get('why', 'unknown')})."
    seen = f"{r['blinks_seen']} of {r['blinks']} LED blinks seen, {r['offset_ms']:g} ms"
    if r["offset_frames"] == 0:
        return f"Arena video: its frame numbers fit Open Ephys ({seen})."
    return (f"Arena video: ! its frame numbers are off by {r['offset_frames']:+d} frame(s) "
            f"({seen}). Reported only, nothing was changed.")


def describe_alignment(report: dict | None) -> str:
    """The report in a few plain lines."""
    if not report:
        return "Not aligned: these tables were loaded from file. Press Align automatically."
    lines = [f"Camera signals: {report['camera_signals']} ({report['camera_signals_why']})"]
    for eye in ("left", "right"):
        r = report[eye]
        s = f"{eye.capitalize()}: {r['status']}, {r['removed_ms']:g} ms removed"
        if r["blinks"]:
            s += (f" | {r['blinks']} blinks, {r['delay_ms']:g} ms at the {r['at']}, "
                  f"spread {r['spread_ms']:g} ms, drift {r['drift_ms']:g} ms")
        if r["by_hand_ms"]:
            s += f" | moved by hand {r['by_hand_ms']:+g} ms"
        lines += [s, *(f"   ! {n}" for n in r["notes"])]
    return "\n".join(lines)


# ------------------------------------------------------------------ the arena video

def check_arena_leds(block, sat: int = 250) -> dict:
    """Do the arena video's frame numbers fit Open Ephys? Read from the head LEDs in the top camera.

    Around each blink, counts the very bright pixels that are not always bright (the rim and
    fixed lights are). Reports the offset; changes nothing.
    """
    top = [Path(v) for v in (block.arena_videos or []) if Path(v).name.lower().startswith("top")]
    arena = arena_frames(block)
    if not top or len(arena) < 100:
        return {"status": "not checked", "why": "no top camera video or no arena signals"}
    cap = cv2.VideoCapture(str(top[0]))
    try:
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fs = _get_fs(block)
        off, on = led_blink_windows_from_oe_events(block.oe_events, fs)
        n = min(len(off), len(on))
        mids = (off[:n] + on[:n]) / 2 * 1000 / fs
        ms, frame = arena["ms_axis"].to_numpy(), arena["frame"].to_numpy()

        def grey(i=None):
            if i is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, img = cap.read()
            return img[:, :, 0] if ok else None

        edge = min(500, n_video // 10)
        samples = [g for g in map(grey, np.linspace(edge, n_video - edge - 1, 40)) if g is not None]
        fixed = np.mean([g >= sat for g in samples], axis=0) > 0.5
        keep = cv2.dilate(fixed.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        late, reach = [], 8
        for mid in mids:
            c = int(np.searchsorted(ms, mid))
            if c < reach or c + reach >= len(ms) or frame[c] + reach >= n_video:
                continue
            first = grey(frame[c] - reach)
            pics = [first, *(grey() for _ in range(2 * reach))]
            if any(p is None for p in pics):
                continue
            lit = np.array([np.count_nonzero(p[keep] >= sat) for p in pics], float)
            usual = np.median(lit)
            loss = 1 - lit / usual if usual >= 30 else np.zeros_like(lit)
            if loss.max() < 0.6:  # the head hides the LEDs
                continue
            dark = np.abs(np.arange(len(lit)) - int(np.argmax(loss))) <= 2
            loss = np.where(dark & (loss > 0.25), loss, 0)
            t = ms[c - reach: c + reach + 1]
            late.append((loss * t).sum() / loss.sum() - mid)
    finally:
        cap.release()
    out = {"video": top[0].name, "video_frames": n_video, "signals": int(len(arena)),
           "blinks": int(len(mids)), "blinks_seen": int(len(late))}
    if len(late) < MIN_BLINKS:
        return {"status": "not checked", "why": "the LEDs are visible in too few blinks", **out}
    step = float(np.median(np.diff(ms)))
    offset = float(np.median(late))
    # Exposure alone puts the picture a few ms from its signal, so ask for clearly more than half.
    frames_off = int(round(offset / step)) if abs(offset) > 0.75 * step else 0
    agree = float(np.mean(np.abs(np.array(late) - offset) < step / 2))
    return {"status": "fits" if frames_off == 0 else "off by whole frames", **out,
            "offset_ms": round(offset, 1), "offset_frames": frames_off,
            "blinks_that_agree": round(agree, 2)}


# ------------------------------------------------------------------ the files

def arena_frames(block) -> pd.DataFrame:
    """Every numbered arena frame with the time of its own signal."""
    fs = _get_fs(block)
    a = block.oe_events[["Arena_TTL", "Arena_TTL_frame"]].dropna().astype(np.int64)
    a = a.sort_values("Arena_TTL")
    return pd.DataFrame({"frame": a["Arena_TTL_frame"].to_numpy(),
                         "oe_sample": a["Arena_TTL"].to_numpy(),
                         "ms_axis": a["Arena_TTL"].to_numpy() * 1000 / fs})


def eye_frames(df: pd.DataFrame, fs: float) -> pd.DataFrame:
    """Every video frame of one eye with its Open Ephys time and brightness."""
    d = df[df["frame_idx"].notna()].sort_index()
    d = d[~d["frame_idx"].duplicated()]
    sample = d.index.to_numpy(np.int64)
    return pd.DataFrame({"frame": d["frame_idx"].to_numpy(np.int64), "oe_sample": sample,
                         "ms_axis": sample * 1000 / fs, "brightness": d["brightness"].to_numpy(float)})


def write_frame_times(block, df_left, df_right, report: dict | None) -> Path:
    """Save ``analysis/frame_times/``. An earlier folder is moved aside, never overwritten."""
    fs = _get_fs(block)
    tables = {"left_eye_frames.csv": eye_frames(df_left, fs),
              "right_eye_frames.csv": eye_frames(df_right, fs),
              "arena_frames.csv": arena_frames(block)}
    folder = Path(block.analysis_path) / FOLDER
    if folder.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        aside = folder.with_name(f"_superseded_{stamp}_{FOLDER}")
        k = 1
        while aside.exists():
            k += 1
            aside = folder.with_name(f"_superseded_{stamp}_{k}_{FOLDER}")
        folder.rename(aside)
    folder.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(folder / name, index=False)
    content = dict(report) if report else {"status": "alignment not recorded"}
    (folder / "alignment.json").write_text(json.dumps(content, indent=2))
    return folder


def load_frame_times(analysis_path, source: str) -> pd.DataFrame:
    """One saved table: ``source`` is ``left_eye``, ``right_eye`` or ``arena``."""
    return pd.read_csv(Path(analysis_path) / FOLDER / f"{source}_frames.csv")
