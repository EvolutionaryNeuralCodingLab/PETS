"""Open Ephys time of every arena picture.

The arena computer sends one pulse per picture. The cameras open the shutter when the pulse
ENDS and keep it open for the exposure set in ``config.yaml``. A picture's time is therefore the
end of its pulse plus half the exposure: the middle of the picture.

Which pulse made picture 0 is found by matching the gaps between the pictures to the gaps between
the pulse ends, long pauses included: they fit for one starting pulse only. The arena computer's
clock need not agree with Open Ephys: its time of day and its speed are both left free, and its
timestamps are not used for anything else. The numbering in
``parsed_events.csv`` is not used, so it does not matter how the signal window was chosen.

``check_arena_leds`` judges the result with something the times do not use: the head LEDs, which
go off for ~32 ms about once a minute. It reports; it never changes a time.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from eye_tracking_system_tools.preprocessing.arena_video_io import list_arena_mp4s, resolve_arena_path

USUAL_EXPOSURE_MS = 15.0
PAUSE_MS = 1000.0            # a longer gap between pulses is a pause of the trigger
MAX_CLOCK_MISFIT_MS = 2.0    # picture gaps against pulse gaps; a real fit is within 0.1 ms
MIN_BLINKS = 5


def _fs(block) -> float:
    return float(getattr(block, "sample_rate", None) or block.get_sample_rate())


# ------------------------------------------------------------------ what the recording says

def _pulses(block) -> tuple[np.ndarray, np.ndarray]:
    """Starts and ends (ms) of all pulses on the arena line, from the raw ``events.csv``."""
    path = Path(block.block_path) / "oe_files" / block.oe_dirname / "events.csv"
    if not path.is_file():
        raise ValueError("no events.csv, so the ends of the pulses are unknown")
    ev = pd.read_csv(path, usecols=["line", "state", "sample_number"])
    known = block.oe_events["Arena_TTL"].dropna().to_numpy(np.int64)
    for _, one in ev.groupby("line"):
        up = np.sort(one.loc[one["state"] == 1, "sample_number"].to_numpy(np.int64))
        if len(known) and len(up) >= len(known) and np.isin(known, up).all():
            down = np.sort(one.loc[one["state"] == 0, "sample_number"].to_numpy(np.int64))
            return up * 1000 / _fs(block), down * 1000 / _fs(block)
    raise ValueError("the arena signals are not in events.csv")


def _camera_clocks(block) -> dict[str, np.ndarray]:
    """``{camera: ms}``: the cameras' own timestamps, top camera first."""
    folder = resolve_arena_path(Path(block.block_path))
    videos = {v.name.split("_")[0].lower() for v in list_arena_mp4s(folder)}
    files = sorted((folder / "frames_timestamps").glob("*.csv")) or sorted(folder.glob("*.csv"))
    files = [f for f in files if f.name.split("_")[0].lower() in videos]  # not the behaviour logs
    files.sort(key=lambda f: not f.name.lower().startswith("top"))
    clocks = {}
    for f in files:
        table = pd.read_csv(f)
        if table.shape[1] == 2 and len(table) >= 100:
            clocks[f.name.split("_")[0].lower()] = table.iloc[:, 1].to_numpy(float) * 1000
    if not clocks:
        raise ValueError("no timestamps of the arena cameras")
    return clocks


def _exposure_ms(block, camera: str) -> float | None:
    """The camera's exposure in ``config.yaml``. Read as text: the file holds Python objects."""
    path = Path(block.block_path) / "arena_videos" / "config.yaml"
    if not path.is_file():
        return None
    cameras = re.search(r"^cameras:\n((?: .*\n|\n)*)", path.read_text() + "\n", re.M)
    found = re.search(rf"^  {re.escape(camera)}:\n(?:    .*\n)*?    exposure: ([\d.]+)",
                      cameras[1], re.M) if cameras else None
    return float(found[1]) / 1000 if found else None


# ------------------------------------------------------------------ which pulse made picture 0

def first_picture(clock_ms: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[int, dict]:
    """Index in ``ends`` of the pulse that made picture 0, and how sure that is.

    Tries every pulse end near a pause (and near the start of the recording). Status is
    ``matched to the pulses`` when exactly one fits, or ``first pulse after the pause`` when several do:
    a video without a pause inside looks the same one pulse earlier or later.
    Raises ``ValueError`` when none fits.
    """
    n = len(clock_ms)
    after_pause = np.r_[0, np.flatnonzero(np.diff(ends) > PAUSE_MS) + 1]
    tried = sorted({k for p in after_pause for k in range(max(0, p - 4), p + 12) if k + n <= len(ends)})
    t = clock_ms - clock_ms[0]
    misfit = {}
    for k in tried:
        e = ends[k:k + n] - ends[k]
        misfit[k] = float(np.abs(e - np.polyval(np.polyfit(t, e, 1), t)).max())
    fits = [k for k in tried if misfit[k] <= MAX_CLOCK_MISFIT_MS]
    if not fits:
        closest = f"{min(misfit.values()):.1f} ms at best" if misfit else "fewer pulses than pictures"
        raise ValueError(f"the pictures' timestamps fit no run of pulses ({closest})")
    if len(fits) == 1:
        others = [m for k, m in misfit.items() if k != fits[0]]
        return fits[0], {"status": "matched to the pulses", "clock_misfit_ms": round(misfit[fits[0]], 3),
                         "next_best_misfit_ms": round(min(others), 1) if others else None}
    # Several fit. The first whole pulse after a pause: its start also comes after the pause.
    first_starts = starts[np.r_[0, np.flatnonzero(np.diff(starts) > PAUSE_MS) + 1]]
    whole = sorted(set(fits) & set(np.searchsorted(ends, first_starts).tolist()))
    if len(whole) != 1:
        raise ValueError("several pulses could have made the first picture")
    return whole[0], {"status": "first pulse after the pause",
                      "clock_misfit_ms": round(misfit[whole[0]], 3), "next_best_misfit_ms": None}


def arena_times(block) -> tuple[pd.DataFrame, dict]:
    """``(table, report)``: every arena picture with its time (``frame``, ``oe_sample``, ``ms_axis``).

    ``report["status"]`` is ``matched to the pulses``, ``first pulse after the pause`` or ``not corrected``:
    then the pictures keep the times of the signals as numbered, and ``report["why"]`` says why.
    """
    try:
        starts, ends = _pulses(block)
        clocks = _camera_clocks(block)
        camera, clock = next(iter(clocks.items()))
        k, report = first_picture(clock, starts, ends)
    except (ValueError, OSError, AttributeError, KeyError) as e:
        return _as_numbered(block), {"status": "not corrected", "why": str(e), "notes": []}
    notes = []
    for other, t in clocks.items():
        if len(t) != len(clock):
            notes.append(f"the {other} camera has {len(t)} pictures, the {camera} camera {len(clock)}: "
                         f"these times are the {camera} camera's")
    exposure = _exposure_ms(block, camera)
    if exposure is None:
        exposure = USUAL_EXPOSURE_MS
        notes.append(f"no exposure in config.yaml: the usual {exposure:g} ms was taken")
    if report["status"] != "matched to the pulses":
        notes.append("the video has no pause to fix its start: see that the LED blinks agree")
    ms = ends[k:k + len(clock)] + exposure / 2
    sample = np.round(ms * _fs(block) / 1000).astype(np.int64)
    pulse = ends[k:k + len(clock)] - starts[np.maximum(np.searchsorted(starts, ends[k:k + len(clock)]) - 1, 0)]
    report.update(camera=camera, pictures=len(clock), exposure_ms=exposure,
                  pulse_ms=round(float(np.median(pulse)), 2), first_picture_ms=round(float(ms[0]), 2),
                  notes=notes)
    return pd.DataFrame({"frame": np.arange(len(clock)), "oe_sample": sample,
                         "ms_axis": sample * 1000 / _fs(block)}), report


def _as_numbered(block) -> pd.DataFrame:
    """The numbered arena signals with their own times: the start of each pulse."""
    a = block.oe_events[["Arena_TTL", "Arena_TTL_frame"]].dropna().astype(np.int64).sort_values("Arena_TTL")
    sample = a["Arena_TTL"].to_numpy()
    return pd.DataFrame({"frame": a["Arena_TTL_frame"].to_numpy(), "oe_sample": sample,
                         "ms_axis": sample * 1000 / _fs(block)})


# ------------------------------------------------------------------ the check

def _read_from(cap, frame: int, count: int):
    """``count`` grey pictures from ``frame`` on, and the number of the first one.

    In long videos a jump can land one picture early, so the number is read from the
    picture's own time in the file.
    """
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    pics, landed = [], None
    for _ in range(count):
        ok, img = cap.read()
        if not ok:
            return None, None
        if landed is None:
            landed = int(round(cap.get(cv2.CAP_PROP_POS_MSEC) * cap.get(cv2.CAP_PROP_FPS) / 1000))
        pics.append(img[:, :, 0])
    return pics, landed


def check_arena_leds(block, arena: pd.DataFrame | None = None, sat: int = 250) -> dict:
    """Do the dark pictures fall on the LED blinks? Read from the head LEDs in the top camera.

    Around each blink, counts the very bright pixels that are not always bright (the rim and
    fixed lights are). Reports the offset; changes nothing.
    """
    from eye_tracking_system_tools.preprocessing.block_sync_core import led_blink_windows_from_oe_events

    top = [Path(v) for v in (block.arena_videos or []) if Path(v).name.lower().startswith("top")]
    arena = arena_times(block)[0] if arena is None else arena
    if not top or len(arena) < 100:
        return {"status": "not checked", "why": "no top camera video or no arena signals"}
    fs = _fs(block)
    off, on = led_blink_windows_from_oe_events(block.oe_events, fs)
    n = min(len(off), len(on))
    mids = (off[:n] + on[:n]) / 2 * 1000 / fs
    ms, frame = arena["ms_axis"].to_numpy(), arena["frame"].to_numpy()
    cap = cv2.VideoCapture(str(top[0]))
    try:
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        edge = min(500, n_video // 10)
        samples = [_read_from(cap, i, 1)[0] for i in np.linspace(edge, n_video - edge - 1, 40)]
        fixed = np.mean([s[0] >= sat for s in samples if s], axis=0) > 0.5
        keep = cv2.dilate(fixed.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        late, reach = [], 8
        for mid in mids:
            c = int(np.searchsorted(ms, mid))
            if c < reach + 2 or c + reach + 2 >= len(ms) or frame[c] + reach >= n_video:
                continue
            pics, landed = _read_from(cap, frame[c] - reach, 2 * reach + 1)
            if pics is None:
                continue
            at = c - reach + (landed - (frame[c] - reach))  # where the jump really landed
            if at < 0 or at + len(pics) > len(ms):
                continue
            lit = np.array([np.count_nonzero(p[keep] >= sat) for p in pics], float)
            usual = np.median(lit)
            loss = 1 - lit / usual if usual >= 30 else np.zeros_like(lit)
            if loss.max() < 0.6:  # the head hides the LEDs
                continue
            dark = np.abs(np.arange(len(lit)) - int(np.argmax(loss))) <= 2
            loss = np.where(dark & (loss > 0.25), loss, 0)
            late.append((loss * ms[at: at + len(pics)]).sum() / loss.sum() - mid)
    finally:
        cap.release()
    out = {"video": top[0].name, "video_frames": n_video, "pictures": int(len(arena)),
           "blinks": int(len(mids)), "blinks_seen": int(len(late))}
    if len(late) < MIN_BLINKS:
        return {"status": "not checked", "why": "the LEDs are visible in too few blinks", **out}
    step = float(np.median(np.diff(ms)))
    offset = float(np.median(late))
    agree = float(np.mean(np.abs(np.array(late) - offset) < step / 2))
    return {"status": "fits" if abs(offset) <= step / 2 else "does not fit", **out,
            "offset_ms": round(offset, 1), "offset_frames": int(round(offset / step)),
            "blinks_that_agree": round(agree, 2)}


def describe_arena(report: dict | None, leds: dict | None = None) -> str:
    """The timing and the check in a few plain lines."""
    if not report:
        return "Arena video: no timing recorded."
    if report["status"] == "not corrected":
        lines = [f"Arena video: ! timed by the start of its signals, not corrected ({report['why']})."]
    else:
        start = ("found by matching the pictures to the pulses" if report["status"] == "matched to the pulses"
                 else "taken as the first pulse after the pause")
        lines = [f"Arena video: each picture at the end of its pulse plus half of {report['exposure_ms']:g} ms "
                 f"exposure. Start {start}, "
                 f"which fits within {report['clock_misfit_ms']:g} ms."]
    lines += [f"   ! {n}" for n in report["notes"]]
    if leds and "offset_ms" in leds:
        seen = f"{leds['blinks_seen']} of {leds['blinks']} LED blinks seen, dark pictures {leds['offset_ms']:+g} ms"
        lines.append(f"   Check: fits the LEDs ({seen})." if leds["status"] == "fits"
                     else f"   ! Check: does NOT fit the LEDs ({seen}). Nothing was changed; look before using arena times.")
        if leds["video_frames"] != leds["pictures"]:
            lines.append(f"   ! The top video has {leds['video_frames']} pictures, the timing {leds['pictures']}.")
    elif leds:
        lines.append(f"   ! Check: not done ({leds.get('why', 'unknown')}).")
    return "\n".join(lines)
