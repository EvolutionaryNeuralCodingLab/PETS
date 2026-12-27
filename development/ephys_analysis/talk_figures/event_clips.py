#!/usr/bin/env python3
"""Event clips for the 2026-12-07 talk: synchronized, slow-motion, with arena events.

Wraps the existing montage exporter (video_exporter_new.ipynb, right eye | arena | left
eye, scrolling phi/theta/pupil traces) without changing it, and adds:

- the arena's own events (bug trials, screen strikes) mapped onto the block's ms axis,
- vertical markers for those events and for detected saccades on the trace panel,
- slow motion (the clip is re-timed, never interpolated: every frame is a real frame),
- H.264 output that Keynote / PowerPoint play.

Read-only on the block: nothing is written under the block folder. Clips go to
``outputs/talk_2026_12_07/clips/`` (gitignored).

Usage
-----
List a block's events (ms on the block axis)::

    python development/ephys_analysis/talk_figures/event_clips.py BLOCK_PATH --list

Export one clip around a strike / a trial start / any time::

    python development/ephys_analysis/talk_figures/event_clips.py BLOCK_PATH --strike 1 --slow 4
    python development/ephys_analysis/talk_figures/event_clips.py BLOCK_PATH --all-strikes --pre 3000 --post 2000
    python development/ephys_analysis/talk_figures/event_clips.py BLOCK_PATH --trial 12 --pre 1000 --post 8000
    python development/ephys_analysis/talk_figures/event_clips.py BLOCK_PATH --ms 117655 --slow 2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
NB = REPO / "src/eye_tracking_system_tools/figures/reproduction/video_creation/video_exporter_new.ipynb"
OUT_DIR = REPO / "outputs/talk_2026_12_07/clips"

# Marker colours (BGR not needed: these go through matplotlib).
EVENT_STYLE = {
    "strike_hit": dict(color="#1a9e3a", lw=2.2, ls="-", label="strike ✓"),
    "strike_miss": dict(color="#c0392b", lw=2.2, ls="-", label="strike ✗"),
    "trial_start": dict(color="#555555", lw=1.2, ls="--", label="bugs on"),
    "trial_end": dict(color="#555555", lw=1.2, ls=":", label="bugs off"),
}
SACCADE_STYLE = {"L": "#2b6cb0", "R": "#E87722"}


# --------------------------------------------------------------------------- events

def _sync_df(block: Path) -> pd.DataFrame:
    df = pd.read_csv(block / "analysis/final_sync_df.csv", usecols=["Arena_frame", "ms_axis"])
    df = df[(df["Arena_frame"] >= 0) & np.isfinite(df["ms_axis"])]
    return df.sort_values("Arena_frame")


def _arena_frame_times(block: Path, camera: str) -> np.ndarray:
    folder = block / "arena_videos/videos/frames_timestamps"
    hits = sorted(folder.glob(f"{camera}_*.csv"))
    if not hits:
        raise FileNotFoundError(f"no {camera}_*.csv in {folder}")
    ts = pd.read_csv(hits[0], index_col=0).iloc[:, 0].to_numpy(dtype=float)
    return ts  # unix seconds, one per arena frame


def _wall_to_ms(wall: pd.Series, frame_ts: np.ndarray, sync: pd.DataFrame) -> np.ndarray:
    """Wall-clock time -> nearest arena frame -> block ms (linear between synced frames)."""
    unix = pd.to_datetime(wall, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9
    frames = np.clip(np.searchsorted(frame_ts, unix), 0, len(frame_ts) - 1)
    return np.interp(frames, sync["Arena_frame"].to_numpy(float), sync["ms_axis"].to_numpy(float),
                     left=np.nan, right=np.nan)


def load_block_events(block: Path, camera: str = "top") -> pd.DataFrame:
    """Bug trials and screen strikes of one block, on the block ms axis."""
    block = Path(block)
    arena = block / "arena_videos"
    sync = _sync_df(block)
    frame_ts = _arena_frame_times(block, camera)
    rows = []

    trials_csv = arena / "trials_data.csv"
    if trials_csv.exists():
        tr = pd.read_csv(trials_csv).reset_index(drop=True)
        tr["n"] = np.arange(1, len(tr) + 1)
        for col, kind in (("start_time", "trial_start"), ("end_time", "trial_end")):
            ms = _wall_to_ms(tr[col], frame_ts, sync)
            for (_, r), m in zip(tr.iterrows(), ms):
                rows.append(dict(kind=kind, trial=int(r["n"]), ms=m, wall=r[col],
                                 label=f"trial {r['n']}: {r['trial_bugs']}"))

    touches_csv = arena / "screen_touches.csv"
    if touches_csv.exists():
        st = pd.read_csv(touches_csv).reset_index(drop=True)
        ms = _wall_to_ms(st["time"], frame_ts, sync)
        for i, ((_, r), m) in enumerate(zip(st.iterrows(), ms), start=1):
            hit = bool(r["is_hit"])
            rows.append(dict(kind="strike_hit" if hit else "strike_miss", strike=i,
                             trial=int(r["in_block_trial_id"]), ms=m, wall=r["time"],
                             label=f"strike {i} ({'hit' if hit else 'miss'}, {r['bug_type']})"))

    ev = pd.DataFrame(rows)
    if len(ev):
        ev = ev.sort_values("ms").reset_index(drop=True)
    return ev


def load_saccades(block: Path) -> pd.DataFrame:
    p = Path(block) / "analysis/saccades/saccade_synced.csv"
    if not p.exists():
        return pd.DataFrame(columns=["eye", "saccade_on_ms", "magnitude_raw_angular"])
    return pd.read_csv(p)


# --------------------------------------------------------------------------- exporter

def _load_exporter() -> dict:
    """Exec the notebook's exporter cells (same cells as scripts/run_video_exporter_smoke.py)."""
    sys.path.insert(0, str(REPO / "src"))
    nb = json.loads(NB.read_text())
    cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    g: dict = {"__name__": "event_clips_exporter"}
    for idx in (1, 4, 6):
        code = cells[idx].replace("%matplotlib inline\n", "")
        exec(compile(code, f"video_exporter_new_cell_{idx}", "exec"), g)
    return g


def _install_marker_renderer(g: dict, events: pd.DataFrame, saccades: pd.DataFrame) -> None:
    """Swap in a renderer subclass that draws event / saccade lines once; they scroll with xlim."""
    Base = g["PaperTraceRenderer"]

    class EventMarkerRenderer(Base):  # type: ignore[misc, valid-type]
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            for _, e in events.iterrows():
                if not np.isfinite(e["ms"]):
                    continue
                st = EVENT_STYLE.get(e["kind"])
                if st is None:
                    continue
                for j, ax in enumerate(self.axes):
                    ax.axvline(e["ms"] / 1000.0, color=st["color"], lw=st["lw"], ls=st["ls"],
                               zorder=1)
                top = self.axes[0]
                top.annotate(st["label"], xy=(e["ms"] / 1000.0, 1.0),
                             xycoords=("data", "axes fraction"), xytext=(3, -2),
                             textcoords="offset points", va="top", fontsize=8,
                             color=st["color"], annotation_clip=True)
            for _, s in saccades.iterrows():
                t = float(s["saccade_on_ms"]) / 1000.0
                c = SACCADE_STYLE.get(str(s["eye"]), "#888888")
                self.axes[0].plot([t], [0.04], marker="v", ms=5, color=c,
                                  transform=self.axes[0].get_xaxis_transform(), zorder=3)
            self.fig.canvas.draw()

    g["PaperTraceRenderer"] = EventMarkerRenderer


def _retime(raw: Path, out: Path, slow: float) -> None:
    """Slow the clip down by re-timing frames (no interpolation) and encode H.264."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-itsscale", f"{slow}", "-i", str(raw),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
           "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)


def export_event_clip(
    block_path: Path | str,
    center_ms: float,
    *,
    pre_ms: float = 3000.0,
    post_ms: float = 3000.0,
    slow: float = 4.0,
    arena: str = "top",
    half_window_ms: float = 2000.0,
    title: Optional[str] = None,
    out: Optional[Path] = None,
    show_saccades: bool = True,
) -> Path:
    """One synced clip around ``center_ms``, slowed ``slow`` times, with event markers."""
    return export_event_clips(block_path, [(center_ms, title, out)], pre_ms=pre_ms,
                              post_ms=post_ms, slow=slow, arena=arena,
                              half_window_ms=half_window_ms, show_saccades=show_saccades)[0]


def export_event_clips(
    block_path: Path | str,
    clips: list,
    *,
    pre_ms: float = 3000.0,
    post_ms: float = 3000.0,
    slow: float = 4.0,
    arena: str = "top",
    half_window_ms: float = 2000.0,
    show_saccades: bool = True,
) -> list:
    """Several clips from one block, preparing the block once. ``clips``: [(center_ms, title, out|None)]."""
    block = Path(block_path)
    events = load_block_events(block, camera=arena)
    sacc = load_saccades(block) if show_saccades else load_saccades(Path("/nonexistent"))
    g = _load_exporter()
    _install_marker_renderer(g, events, sacc)
    prepared = g["prepare_block_for_export"](block)
    animal, blk = block.parts[-3], block.parts[-1]
    outs = []
    for center_ms, title, out in clips:
        tag = f"{animal}_{blk}_{int(center_ms)}ms_x{slow:g}"
        out = Path(out) if out else OUT_DIR / f"{tag}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = out.with_name(out.stem + "_raw60.mp4")
        _export_one(g, prepared, raw, out, center_ms, pre_ms, post_ms, slow, arena,
                    half_window_ms, title or tag)
        print(out, flush=True)
        outs.append(out)
    return outs


def _export_one(g, prepared, raw, out, center_ms, pre_ms, post_ms, slow, arena,
                half_window_ms, title):
    speed = "real time" if slow == 1 else f"{slow:g}x slower"
    g["export_block_synchronized_montage_video_moving_window"](
        prepared,
        out_path=raw,
        start_ms=center_ms - pre_ms,
        end_ms=center_ms + post_ms,
        half_window_ms=half_window_ms,
        fps=60.0,
        eye_video_mode="raw",
        arena_video=arena,
        require_all_three=True,
        interpolate=True,
        aspect_ratio="16:9",
        banner_title=f"{title}  |  {speed}",
        show_debug_prints=False,
    )
    _retime(raw, out, slow)
    raw.unlink(missing_ok=True)


# --------------------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("block", type=Path)
    ap.add_argument("--list", action="store_true", help="print the block's events and exit")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--strike", type=int, help="center on strike N (1-based, in time order)")
    g.add_argument("--trial", type=int, help="center on the start of trial N")
    g.add_argument("--ms", type=float, help="center on this block time (ms)")
    g.add_argument("--all-strikes", action="store_true", help="one clip per strike, block prepared once")
    ap.add_argument("--pre", type=float, default=3000.0)
    ap.add_argument("--post", type=float, default=3000.0)
    ap.add_argument("--slow", type=float, default=4.0)
    ap.add_argument("--arena", default="top", help="arena camera: top, front, left, right")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    ev = load_block_events(a.block, camera=a.arena)
    if a.list:
        with pd.option_context("display.max_rows", 500, "display.width", 160):
            print(ev[["kind", "ms", "label"]].to_string())
        return

    if a.all_strikes:
        st = ev[ev["kind"].str.startswith("strike") & np.isfinite(ev["ms"])]
        clips = [(float(r["ms"]), r["label"], None) for _, r in st.iterrows()]
        export_event_clips(a.block, clips, pre_ms=a.pre, post_ms=a.post, slow=a.slow, arena=a.arena)
        return

    if a.strike is not None:
        row = ev[(ev["kind"].str.startswith("strike")) & (ev["strike"] == a.strike)]
    elif a.trial is not None:
        row = ev[(ev["kind"] == "trial_start") & (ev["trial"] == a.trial)]
    else:
        row = None
    if row is not None:
        if row.empty:
            sys.exit("no such event; use --list")
        center, title = float(row.iloc[0]["ms"]), a.title or row.iloc[0]["label"]
    elif a.ms is not None:
        center, title = a.ms, a.title
    else:
        sys.exit("give --list, --strike, --trial or --ms")

    export_event_clip(a.block, center, pre_ms=a.pre, post_ms=a.post, slow=a.slow,
                      arena=a.arena, title=title, out=a.out)


if __name__ == "__main__":
    main()
