"""Per-event sync check of the arena top camera against the OE events and the eye videos.

Prototype (not yet in the GUI). For one block:
- LED blinks: the OE LED_driver line goes low ~32 ms every 60 s, which darkens the eye-camera IR
  LEDs on the head. Expected arena frames come from parsed_events.csv (LED_driver_fall / LED_driver
  mapped to the nearest Arena_TTL edge). In the top video we count saturated pixels outside a
  static-bright mask (see arena_led_trace.py); in final_sync_df.csv we read L_values / R_values.
  A frame is "dark" when the value falls below --dark of the median of its +-30-frame window.
- Arena_IR pulses: the arena IR flash (~2 s, every 10 min) raises the whole-frame mean; its rise
  and fall frames are found at the midpoint between the before and during levels.

The video is decoded once, front to back (only frames near events are measured), so a block
takes about a minute. Writes <block>/analysis/arena_sync_check.csv and prints a summary.

Usage:
    python arena_sync_check.py <block_path> [--half 30] [--dark 0.3] [--plot out.png]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from arena_led_trace import probe, static_mask  # noqa: E402


def to_arena_frame(arena_t, arena_f, t):
    i = np.clip(np.searchsorted(arena_t, t), 1, len(arena_t) - 1)
    i = np.where(np.abs(arena_t[i - 1] - t) < np.abs(arena_t[i] - t), i - 1, i)
    return arena_f[i].astype(int)


def dark_frames(frames, values, thr):
    v = np.asarray(values, float)
    if np.all(np.isnan(v)):
        return []
    base = np.nanmedian(v)
    return [int(f) for f, x in zip(frames, v) if np.isfinite(x) and x < thr * base]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("block_path")
    ap.add_argument("--half", type=int, default=30)
    ap.add_argument("--dark", type=float, default=0.3)
    ap.add_argument("--sat", type=int, default=250)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    bp = Path(a.block_path)
    t0 = time.time()

    pe_path = next((bp / "oe_files").glob("*/parsed_events.csv"))
    pe = pd.read_csv(pe_path, index_col=0)
    ar = pe[["Arena_TTL", "Arena_TTL_frame"]].dropna().sort_values("Arena_TTL")
    at, af = ar["Arena_TTL"].to_numpy(), ar["Arena_TTL_frame"].to_numpy()
    fall = to_arena_frame(at, af, np.sort(pe["LED_driver_fall"].dropna().to_numpy()))
    rise = to_arena_frame(at, af, np.sort(pe["LED_driver"].dropna().to_numpy()))
    ir_samples = np.sort(pe["Arena_IR"].dropna().to_numpy()) if "Arena_IR" in pe else np.array([])
    ir_rise = to_arena_frame(at, af, ir_samples) if len(ir_samples) else np.array([], int)

    fs = pd.read_csv(bp / "analysis" / "final_sync_df.csv")
    eye = fs.groupby("Arena_frame")[["L_values", "R_values"]].min()

    video = str(next((bp / "arena_videos" / "videos").glob("top_*.mp4")))
    w, h, fps, n_frames = probe(video)
    mask = static_mask(video, w, h, fps, n_frames, a.sat)
    keep = ~mask

    # frames to measure: +-half around each blink; IR: from -half to +200 (the pulse is ~126 frames)
    want_led, want_mean = set(), set()
    for f in fall:
        want_led.update(range(f - a.half, f + a.half + 1))
    for f in ir_rise:
        want_mean.update(range(f - a.half, f + 200))
    last = max(want_led | want_mean)

    led, mean = {}, {}
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "8", "-i", video, "-frames:v", str(last + 1),
                             "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE, bufsize=w * h * 8)
    for i in range(last + 1):
        buf = proc.stdout.read(w * h)
        if len(buf) < w * h:
            break
        if i in want_led or i in want_mean:
            f = np.frombuffer(buf, np.uint8).reshape(h, w)
            if i in want_led:
                led[i] = int(np.count_nonzero(f[keep] >= a.sat))
            if i in want_mean:
                mean[i] = float(f.mean())
    proc.kill()

    rows, panels = [], []
    for k, (f0, f1) in enumerate(zip(fall, rise)):
        fr = np.arange(f0 - a.half, f0 + a.half + 1)
        av = np.array([led.get(i, np.nan) for i in fr], float)
        lv = eye["L_values"].reindex(fr).to_numpy()
        rv = eye["R_values"].reindex(fr).to_numpy()
        da, dl, dr = dark_frames(fr, av, a.dark), dark_frames(fr, lv, a.dark), dark_frames(fr, rv, a.dark)
        # keep only dark frames near the expected blink (head turns can also darken the arena trace)
        near = lambda d: [x for x in d if f0 - 5 <= x <= f1 + 5]
        da, dl, dr = near(da), near(dl), near(dr)
        first = lambda d: d[0] if d else None
        rows.append(dict(kind="LED_blink", n=k + 1, oe_off=int(f0), oe_on=int(f1),
                         arena_dark=" ".join(map(str, da)), L_dark=" ".join(map(str, dl)), R_dark=" ".join(map(str, dr)),
                         arena_minus_oe=None if not da else first(da) - f0,
                         L_minus_oe=None if not dl else first(dl) - f0,
                         R_minus_oe=None if not dr else first(dr) - f0,
                         L_minus_arena=None if not (dl and da) else first(dl) - first(da),
                         R_minus_arena=None if not (dr and da) else first(dr) - first(da),
                         arena_depth=None if np.all(np.isnan(av)) else round(float(np.nanmin(av[(fr >= f0 - 3) & (fr <= f1 + 3)]) / np.nanmedian(av)), 2)))
        panels.append((f"blink {k + 1}", fr, av, lv, rv, f0, f1))

    for k, f0 in enumerate(ir_rise):
        fr = np.arange(f0 - a.half, f0 + 200)
        mv = np.array([mean.get(i, np.nan) for i in fr], float)
        before = np.nanmedian(mv[: a.half - 3])
        during = np.nanmedian(mv[a.half + 10: a.half + 100])
        mid = (before + during) / 2
        above = fr[mv > mid] if during > before else fr[mv < mid]
        rows.append(dict(kind="Arena_IR", n=k + 1, oe_off=int(f0), oe_on=None,
                         arena_dark=None if not len(above) else f"{above[0]}-{above[-1]}",
                         arena_minus_oe=None if not len(above) else int(above[0] - f0),
                         arena_depth=round(during - before, 1)))

    df = pd.DataFrame(rows)
    out = bp / "analysis" / "arena_sync_check.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_rows", 100)
    print(df.to_string(index=False))
    print(f"\n{len(fall)} blinks, {len(ir_rise)} IR pulses, {time.time() - t0:.0f}s -> {out}")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        nc = 8
        nr = int(np.ceil(len(panels) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(2.4 * nc, 1.9 * nr), sharey=True)
        for ax, (title, fr, av, lv, rv, f0, f1) in zip(axs.ravel(), panels):
            s = (fr >= f0 - 8) & (fr <= f0 + 10)
            for v, c in ((av, "k"), (lv, "tab:blue"), (rv, "tab:red")):
                ax.plot(fr[s] - f0, v[s] / np.nanmedian(v), ".-", color=c, ms=3, lw=0.8)
            ax.axvspan(0, f1 - f0, color="orange", alpha=0.25)
            ax.set_title(title, fontsize=8)
            ax.set_ylim(-0.1, 1.5)
            ax.tick_params(labelsize=6)
        for ax in axs.ravel()[len(panels):]:
            ax.axis("off")
        fig.suptitle(f"{bp.name}: arena LEDs (black), L eye (blue), R eye (red); x = arena frames from OE LED-off; "
                     f"orange = OE LED off", fontsize=9)
        plt.tight_layout()
        plt.savefig(a.plot, dpi=90)


if __name__ == "__main__":
    main()
