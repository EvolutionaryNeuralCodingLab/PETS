#!/usr/bin/env python3
"""One synchronized video of every screen strike of a day (first made for PV_210 day 3, the 2026-12-07 talk).

Layout (1920x1080, slowed 3x by default; frames are re-timed, never interpolated):

    banner: block, strike, time from strike
    right eye | arena (left camera) | left eye        <- green dot while that eye is in a saccade
    phi and theta (recentred to the block median), small triangles = saccade onsets per eye
    pupil diameter, z-scored per eye over the block   <- traces slide past a fixed red "now" line
    one Open Ephys channel (--channel, default 18), raw (wideband), uV, smoothly auto-zoomed to the visible 99th
    percentile within +-1 s of now (larger samples go out of bounds)
    black line = strike, purple line = bugs appear
    eyes are flipped vertically, as in the other talk videos

Each strike plays from -pre to +post seconds (default -10 / +15), after a one-second title card.

Read-only on the blocks. Output goes to ``outputs/clips/`` (gitignored) unless --out is given.

Usage::

    python -m eye_tracking_system_tools.ephys_analysis.video.strike_montage                 # all day-3 strikes with eyes
    python -m eye_tracking_system_tools.ephys_analysis.video.strike_montage --only 013:1 --pre 5 --post 5 --out /tmp/x.mp4
    python -m eye_tracking_system_tools.ephys_analysis.video.strike_montage --check-seek     # frame-exact seek test
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .event_clips import load_block_events  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
OUT_DIR = REPO / "outputs/clips"
DAY3_DEFAULT = Path("/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03")
BLOCKS_DEFAULT = ["013", "015", "016", "018", "019"]  # day-3 blocks with strikes and eye data

FPS = 30.0
W, H = 1920, 1080
BANNER_H = 48
VID_W, VID_H = 640, 480
TRACE_Y0 = BANNER_H + VID_H
TRACE_H = H - TRACE_Y0
GUTTER_W = 150          # static y-axis column on the left
RIGHT_W = 110           # static legend column on the right
VIEW_W = W - GUTTER_W - RIGHT_W
HALF_WINDOW_S = 2.5     # visible trace: +-2.5 s around now
PPS = VIEW_W / (2 * HALF_WINDOW_S)  # strip pixels per second

GREEN = "#1a9e3a"
GREEN_BGR = (58, 158, 26)
COLOR_R = "#E87722"
COLOR_L = "#2b6cb0"
EPHYS_CH = 18
FS = 20000

BUGS_ON = "#7b3294"

# Axes rows in the trace figure (fractions of TRACE_H, from the bottom): (bottom, height)
PANELS = {
    "phi": (0.80, 0.15),
    "theta": (0.62, 0.15),
    "pupil": (0.44, 0.15),
    "ephys": (0.10, 0.30),
}
AX_TOP = PANELS["phi"]
AX_EPHYS = PANELS["ephys"]
EYE_PANELS = ("phi", "theta", "pupil")
LABELS = {"phi": r"$\phi$ [°]", "theta": r"$\theta$ [°]", "pupil": "pupil [z]"}


# ----------------------------------------------------------------------------- data

def _ephys_channel(block: Path, ch: int) -> np.ndarray:
    """Legacy Open Ephys .continuous -> float32 uV, indexed by sample - first sample (= ms*20)."""
    f = next((block / "oe_files").glob(f"*/Record Node */*_CH{ch}.continuous"))
    rec = np.dtype([("ts", "<i8"), ("n", "<u2"), ("rec", "<u2"), ("x", ">i2", 1024), ("m", "u1", 10)])
    hdr = f.open("rb").read(1024).decode("latin1")
    bitvolts = float(hdr.split("bitVolts = ")[1].split(";")[0])
    r = np.memmap(f, dtype=rec, mode="r", offset=1024)
    ts = r["ts"].astype(np.int64)
    idx = ts - ts[0]
    out = np.full(int(idx[-1]) + 1024, np.nan, dtype=np.float32)
    for i0, x in zip(idx, r["x"]):  # place by timestamp so dropped records stay as gaps
        out[i0:i0 + 1024] = x
    return out * np.float32(bitvolts)


def _eye_signals(block: Path, side: str):
    """phi/theta recentred to the block median (as the exporter does) and pupil z-scored."""
    from eye_tracking_system_tools.analysis.eye_trace_io import resolve_eye_csv
    path = resolve_eye_csv(block / "analysis", side).path
    d = pd.read_csv(path, usecols=["ms_axis", "k_phi", "k_theta", "major_ax"])
    d = d[np.isfinite(d["ms_axis"])]
    t = d["ms_axis"].to_numpy(float)
    phi = d["k_phi"].to_numpy(float)
    theta = d["k_theta"].to_numpy(float)
    pupil = d["major_ax"].to_numpy(float)
    return t, {"phi": phi - np.nanmedian(phi), "theta": theta - np.nanmedian(theta),
               "pupil": (pupil - np.nanmean(pupil)) / np.nanstd(pupil)}


def _events_for_plot(block: Path) -> pd.DataFrame:
    """Strikes and bug appearances (trial starts) on the block ms axis."""
    ev = load_block_events(block, camera="top")
    ev = ev[np.isfinite(ev["ms"]) & (ev["kind"].str.startswith("strike") | (ev["kind"] == "trial_start"))]
    ev = ev.assign(kind=np.where(ev["kind"].str.startswith("strike"), "strike", "bugs_on"))
    return ev[["kind", "ms"]].reset_index(drop=True)


def _saccades(block: Path) -> pd.DataFrame:
    s = pd.read_csv(block / "analysis/saccades/saccade_events.csv")
    s = s[~s["bad_detections"].astype(bool)]
    return s[["eye", "saccade_on_ms", "saccade_off_ms"]].reset_index(drop=True)


def _frame_lookup(block: Path):
    """ms -> (arena, left eye, right eye) frame, nearest synced row with a value."""
    f = pd.read_csv(block / "analysis/final_sync_df.csv",
                    usecols=["Arena_frame", "L_eye_frame", "R_eye_frame", "ms_axis"])
    f = f[np.isfinite(f["ms_axis"])].sort_values("ms_axis")
    cols = {}
    for c in ("Arena_frame", "L_eye_frame", "R_eye_frame"):
        v = f[c].to_numpy(float)
        ok = np.isfinite(v) & (v >= 0)
        cols[c] = (f["ms_axis"].to_numpy(float)[ok], v[ok].astype(np.int64))

    def lookup(ms: float):
        out = []
        for c in ("Arena_frame", "L_eye_frame", "R_eye_frame"):
            t, v = cols[c]
            i = int(np.clip(np.searchsorted(t, ms), 1, len(t) - 1))
            i = i if abs(t[i] - ms) < abs(t[i - 1] - ms) else i - 1
            out.append(int(v[i]) if abs(t[i] - ms) < 50 else None)
        return out

    return lookup


def _videos(block: Path):
    arena = next((block / "arena_videos/videos").glob("left_*.mp4"))
    le = [p for p in (block / "eye_videos/LE").rglob("*.mp4") if "DLC" not in p.name][0]
    re_ = [p for p in (block / "eye_videos/RE").rglob("*.mp4") if "DLC" not in p.name][0]
    return arena, le, re_


# ----------------------------------------------------------------------------- video in

def _fps_of(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                        "stream=r_frame_rate", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True, check=True).stdout.strip()
    a, b = r.split("/")
    return float(a) / float(b)


class ForwardReader:
    """Frame-exact forward reader: ffmpeg seeks to a start frame, then frames are counted."""

    def __init__(self, path: Path, start_idx: int, size=(VID_W, VID_H)):
        self.path, self.size = path, size
        self.fps = _fps_of(path)
        self.start = max(0, int(start_idx))
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{self.start / self.fps:.6f}", "-i", str(path),
               "-vf", f"scale={size[0]}:{size[1]}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.cur_idx = self.start - 1
        self.cur = None

    def read_at(self, idx):
        if idx is None or idx < self.start:
            return None
        nbytes = self.size[0] * self.size[1] * 3
        while self.cur_idx < idx:
            buf = self.p.stdout.read(nbytes)
            if len(buf) < nbytes:
                return self.cur
            self.cur = np.frombuffer(buf, np.uint8).reshape(self.size[1], self.size[0], 3)
            self.cur_idx += 1
        return self.cur

    def close(self):
        self.p.kill()
        self.p.wait()


# ----------------------------------------------------------------------------- trace strip



def _minmax_envelope(t_s: np.ndarray, y: np.ndarray, bin_s: float):
    """Interleaved per-bin min/max so a wideband trace keeps its extremes at strip resolution."""
    nb = len(y) // max(1, int(round(bin_s * FS)))
    k = len(y) // nb if nb else 1
    yy = y[: nb * k].reshape(nb, k)
    tt = t_s[: nb * k].reshape(nb, k)[:, 0]
    with np.errstate(all="ignore"):
        lo, hi = np.nanmin(yy, axis=1), np.nanmax(yy, axis=1)
    return np.repeat(tt, 2), np.column_stack([lo, hi]).ravel()


def _limits(t, sig, t0, t1, lo_pct=0.5, hi_pct=99.5, min_half=1.0):
    v = np.concatenate([y[(tt >= t0) & (tt <= t1)] for tt, y in zip(t, sig)])
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (-min_half, min_half)
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    mid = (lo + hi) / 2
    half = max((hi - lo) / 2, min_half)
    return (mid - 1.1 * half, mid + 1.1 * half)


def render_strip(t0_s, t1_s, eye, sacc, events, ylims):
    """Whole segment as one wide image; x in seconds from the strike.

    eye: {side: (t_s, {panel: y})}; sacc: rows with eye, t_s; events: rows with t_s, kind.
    """
    width_px = int(round((t1_s - t0_s) * PPS))
    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, TRACE_H / dpi), dpi=dpi, facecolor="white")
    axes = {k: fig.add_axes([0, b, 1, h]) for k, (b, h) in PANELS.items()}
    for k, ax in axes.items():
        ax.set_xlim(t0_s, t1_s)
        ax.set_facecolor("white")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", left=False, labelleft=False)
        if k != "ephys":
            ax.tick_params(axis="x", labelbottom=False, length=0)
            ax.spines["bottom"].set_visible(False)
    for k in EYE_PANELS:
        ax = axes[k]
        for side, color in (("right", COLOR_R), ("left", COLOR_L)):
            t, sig = eye[side]
            ax.plot(t, sig[k], color=color, lw=1.8)
        ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
        ax.set_ylim(*ylims[k])

    ax_e = axes["ephys"]
    ax_e.set_ylim(-1, 1)  # the ephys trace is drawn per frame (auto-zoom), not here
    ax_e.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1.0))
    ax_e.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_e.tick_params(axis="x", labelsize=14, length=6, width=1.2)
    ax_e.spines["bottom"].set_linewidth(1.2)

    top = axes["phi"]
    for _, sc in sacc.iterrows():  # saccade onsets: small triangles along the bottom of phi
        c = COLOR_R if sc["eye"] == "R" else COLOR_L
        top.plot([sc["t_s"]], [0.06], marker="v", ms=8, color=c, mec="none",
                 transform=top.get_xaxis_transform(), zorder=5, clip_on=False)

    for _, ev in events.iterrows():
        color, text = ("black", "strike") if ev["kind"] == "strike" else (BUGS_ON, "bugs on")
        for ax in axes.values():
            ax.axvline(ev["t_s"], color=color, lw=3.0, zorder=4)
        top.annotate(text, xy=(ev["t_s"], 1.0), xycoords=("data", "axes fraction"),
                     xytext=(5, 16), textcoords="offset points", va="top", fontsize=13,
                     fontweight="bold", color=color, annotation_clip=False)

    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def render_gutter(ylims):
    dpi = 100
    fig = plt.figure(figsize=(GUTTER_W / dpi, TRACE_H / dpi), dpi=dpi, facecolor="white")
    for key, (b, h) in PANELS.items():
        ax = fig.add_axes([0.999, b, 0.001, h])
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        if key in EYE_PANELS:
            ax.set_ylim(*ylims[key])
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            ax.tick_params(axis="y", labelsize=12, width=1.2, length=5)
            ax.spines["left"].set_linewidth(1.2)
            ax.set_ylabel(LABELS[key], fontsize=14, labelpad=6)
        else:  # ticks follow the auto-zoom and are drawn per frame
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_ylabel(f"ch {EPHYS_CH} [µV]\nauto-scaled", fontsize=14, labelpad=62)
    fig.align_ylabels()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def render_legend():
    img = np.full((TRACE_H, RIGHT_W, 3), 255, np.uint8)
    y_p = int(TRACE_H * (1 - AX_TOP[0] - AX_TOP[1])) + 18

    def hexbgr(h):
        h = h.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))

    for i, (lab, col) in enumerate((("right", COLOR_R), ("left", COLOR_L))):
        y = y_p + 26 * i
        cv2.line(img, (8, y), (34, y), hexbgr(col), 3, cv2.LINE_AA)
        cv2.putText(img, lab, (40, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------- compose

def _label(img, text, org, scale=0.7, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def _in_saccade(sacc_eye: pd.DataFrame, ms: float, min_show_ms: float) -> bool:
    on = sacc_eye["saccade_on_ms"].to_numpy()
    off = np.maximum(sacc_eye["saccade_off_ms"].to_numpy(), on + min_show_ms)
    return bool(np.any((on <= ms) & (ms <= off)))


def title_card(text_lines):
    img = np.zeros((H, W, 3), np.uint8)
    for i, (t, s) in enumerate(text_lines):
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
        cv2.putText(img, t, ((W - tw) // 2, H // 2 - 30 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, s,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return img


def _ephys_columns(et, ey, x_origin, n_cols):
    """Per strip column (1/PPS s wide): min and max of the raw trace."""
    edges = np.searchsorted(et, x_origin + np.arange(n_cols + 1) / PPS)
    edges = np.clip(edges, 0, len(ey))
    lo = np.full(n_cols, np.nan, np.float32)
    hi = np.full(n_cols, np.nan, np.float32)
    ok = edges[1:] > edges[:-1]
    idx = edges[:-1][ok]
    if idx.size:
        y = np.nan_to_num(ey, nan=0.0)
        lo[ok] = np.minimum.reduceat(y, idx)[: ok.sum()]
        hi[ok] = np.maximum.reduceat(y, idx)[: ok.sum()]
    return lo, hi


def _auto_scale(lo, hi, q=0.99, window_s=2.0, smooth_s=0.4, floor_uv=50.0):
    """Half-range per strip column: q-quantile of |trace| within +-window_s/2 of now, smoothed."""
    from scipy.ndimage import gaussian_filter1d
    amp = pd.Series(np.fmax(np.abs(lo), np.abs(hi)))
    target = amp.rolling(int(window_s * PPS), center=True, min_periods=1).quantile(q).bfill().ffill().to_numpy()
    target = gaussian_filter1d(target, smooth_s * PPS, mode="nearest")
    return np.maximum(1.15 * target, floor_uv)


def _nice_step(lim):
    raw = lim / 2.0
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw * 0.8:
            return m * mag
    return 10 * mag


def draw_ephys(frame, lo, hi, lim):
    """Raw trace (per-column min/max) into the ephys axes, clipped at +-lim; y ticks in the gutter."""
    y0 = TRACE_Y0 + int(round(TRACE_H * (1 - AX_EPHYS[0] - AX_EPHYS[1])))
    y1 = TRACE_Y0 + int(round(TRACE_H * (1 - AX_EPHYS[0]))) - 1
    ym, half = (y0 + y1) / 2.0, (y1 - y0) / 2.0
    to_y = lambda v: np.clip(ym - np.nan_to_num(v) / lim * half, y0, y1)  # noqa: E731
    xs = GUTTER_W + np.arange(len(lo))
    cv2.line(frame, (GUTTER_W, int(ym)), (GUTTER_W + VIEW_W, int(ym)), (200, 200, 200), 1)
    pts = np.empty((2 * len(lo), 2), np.int32)
    pts[0::2, 0] = xs
    pts[1::2, 0] = xs
    pts[0::2, 1] = np.round(to_y(lo))
    pts[1::2, 1] = np.round(to_y(hi))
    cv2.polylines(frame, [pts], False, (34, 34, 34), 1, cv2.LINE_AA)
    # axis, ticks, labels
    xa = GUTTER_W - 1
    cv2.line(frame, (xa, y0), (xa, y1), (0, 0, 0), 2)
    step = _nice_step(lim)
    for v in np.arange(-np.floor(lim / step) * step, lim + 1e-9, step):
        yy = int(round(ym - v / lim * half))
        cv2.line(frame, (xa - 6, yy), (xa, yy), (0, 0, 0), 2)
        txt = f"{v:g}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(frame, txt, (xa - 10 - tw, yy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)


def write_segment(enc, block: Path, data: dict, strike: dict, k: int, n: int, pre_s: float,
                  post_s: float, min_show_ms: float, slow: float):
    strike_ms = strike["ms"]
    t0_ms, t1_ms = strike_ms - pre_s * 1000, strike_ms + post_s * 1000
    pad_ms = HALF_WINDOW_S * 1000 + 200
    lo_ms, hi_ms = t0_ms - pad_ms, t1_ms + pad_ms
    rel = lambda ms: (np.asarray(ms, float) - strike_ms) / 1000.0  # noqa: E731

    eye = {}
    for side in ("right", "left"):
        t, sig = data["eye"][side]
        m = (t >= lo_ms) & (t <= hi_ms)
        eye[side] = (rel(t[m]), {k: v[m] for k, v in sig.items()})
    sc = data["sacc"]
    sc = sc[(sc["saccade_on_ms"] >= lo_ms) & (sc["saccade_on_ms"] <= hi_ms)].copy()
    sc["t_s"] = rel(sc["saccade_on_ms"])
    ev = data["events"]
    ev = ev[(ev["ms"] >= lo_ms) & (ev["ms"] <= hi_ms)].copy()
    ev["t_s"] = rel(ev["ms"])
    i0, i1 = int(lo_ms * FS / 1000), int(hi_ms * FS / 1000)
    ey = data["ephys"][max(0, i0):i1]
    et = rel(np.arange(max(0, i0), max(0, i0) + len(ey)) * 1000.0 / FS)

    ylims = {k: _limits([eye[s][0] for s in eye], [eye[s][1][k] for s in eye], -pre_s, post_s,
                        min_half=(1.0 if k == "pupil" else 5.0)) for k in EYE_PANELS}
    strip = render_strip(rel(lo_ms), rel(hi_ms), eye, sc, ev, ylims)
    e_lo, e_hi = _ephys_columns(et, ey, rel(lo_ms), strip.shape[1])
    e_lim = _auto_scale(e_lo, e_hi)
    gutter = render_gutter(ylims)
    legend = render_legend()
    x_origin = rel(lo_ms)

    lookup = data["lookup"]
    arena_p, le_p, re_p = data["videos"]
    a0, l0, r0 = lookup(t0_ms)
    readers = {"A": ForwardReader(arena_p, (a0 or 0) - 2), "L": ForwardReader(le_p, (l0 or 0) - 2),
               "R": ForwardReader(re_p, (r0 or 0) - 2)}
    sL = data["sacc"][data["sacc"]["eye"] == "L"]
    sR = data["sacc"][data["sacc"]["eye"] == "R"]
    blank = np.zeros((VID_H, VID_W, 3), np.uint8)
    blk = block.name.replace("block_", "")

    card = title_card([(f"Strike {k} of {n}", 2.0),
                       (f"PV_210 block {blk}, strike {int(strike['strike'])}  ({strike['label'].split('(')[1].rstrip(')')})", 1.1)])
    for _ in range(int(FPS)):
        enc.stdin.write(card.tobytes())

    n_frames = int(round((pre_s + post_s) * FPS * slow)) + 1
    for fi in range(n_frames):
        ms = t0_ms + fi * 1000.0 / (FPS * slow)
        a, l, r = lookup(ms)
        frame = np.zeros((H, W, 3), np.uint8)
        fr = readers["R"].read_at(r)
        fa = readers["A"].read_at(a)
        fl = readers["L"].read_at(l)
        for j, (img, name, sx) in enumerate(((fr, "RIGHT EYE", sR), (fa, "ARENA (left camera)", None),
                                             (fl, "LEFT EYE", sL))):
            tile = (img if img is not None else blank).copy()
            if sx is not None:  # eyes flipped vertically, as in the other talk videos
                tile = cv2.flip(tile, 0)
            _label(tile, name, (12, 30), 0.75)
            if sx is not None and _in_saccade(sx, ms, min_show_ms):
                cv2.circle(tile, (VID_W - 34, 34), 16, GREEN_BGR, -1, cv2.LINE_AA)
                cv2.circle(tile, (VID_W - 34, 34), 16, (255, 255, 255), 2, cv2.LINE_AA)
            frame[BANNER_H:BANNER_H + VID_H, j * VID_W:(j + 1) * VID_W] = tile

        rel_s = (ms - strike_ms) / 1000.0
        cx = int(round((rel_s - x_origin) * PPS))
        crop = strip[:, cx - VIEW_W // 2: cx - VIEW_W // 2 + VIEW_W]
        frame[TRACE_Y0:, GUTTER_W:GUTTER_W + crop.shape[1]] = crop
        frame[TRACE_Y0:, :GUTTER_W] = gutter
        frame[TRACE_Y0:, W - RIGHT_W:] = legend
        c0 = cx - VIEW_W // 2
        draw_ephys(frame, e_lo[c0:c0 + VIEW_W], e_hi[c0:c0 + VIEW_W], float(e_lim[cx]))
        xc = GUTTER_W + VIEW_W // 2
        y_top = TRACE_Y0 + int(TRACE_H * (1 - AX_TOP[0] - AX_TOP[1])) - 6
        y_bot = TRACE_Y0 + int(TRACE_H * (1 - AX_EPHYS[0])) + 4
        cv2.line(frame, (xc, y_top), (xc, y_bot), (40, 40, 220), 3, cv2.LINE_AA)
        yt = TRACE_Y0 + int(TRACE_H * (1 - AX_EPHYS[0])) + 22
        cv2.putText(frame, "time from", (W - RIGHT_W + 8, yt), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, "strike [s]", (W - RIGHT_W + 8, yt + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)

        banner = (f"Strike {k}/{n}  |  PV_210 block {blk}, strike {int(strike['strike'])}  |  "
                  f"t = {rel_s:+.2f} s from strike  |  " + ("real time" if slow == 1 else f"{slow:g}x slower"))
        _label(frame, banner, (16, 33), 0.85)
        enc.stdin.write(frame.tobytes())
    for rd in readers.values():
        rd.close()


def _open_encoder(out: Path):
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", f"{FPS}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium", "-movflags", "+faststart", str(out)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def check_seek(block: Path, n: int = 3000):
    """Compare an ffmpeg-seeked frame with the same frame read sequentially by OpenCV."""
    for p in _videos(block):
        cap = cv2.VideoCapture(str(p))
        for _ in range(n + 1):
            ok, seq = cap.read()
        cap.release()
        seq = cv2.resize(seq, (VID_W, VID_H))
        rd = ForwardReader(p, n)
        sk = rd.read_at(n).astype(float)
        rd.close()
        d = [np.abs(sk - cv2.resize(cv2.VideoCapture(str(p)).read()[1], (VID_W, VID_H))).mean()]
        print(f"{p.name}: |seek - seq| at frame {n} = {np.abs(sk - seq).mean():.2f} "
              f"(vs frame 0 = {d[0]:.2f})")


def main():
    global EPHYS_CH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pre", type=float, default=10.0, help="seconds before each strike")
    ap.add_argument("--post", type=float, default=15.0, help="seconds after each strike")
    ap.add_argument("--only", nargs="*", default=None, help="BLOCK:STRIKE, e.g. 013:1")
    ap.add_argument("--slow", type=float, default=3.0, help="slow-motion factor (frames re-timed)")
    ap.add_argument("--min-dot-ms", type=float, default=50.0,
                    help="keep the saccade dot on at least this long (saccades last 1-4 frames)")
    ap.add_argument("--day-dir", type=Path, default=DAY3_DEFAULT, help="the day folder holding block_NNN")
    ap.add_argument("--blocks", nargs="+", default=BLOCKS_DEFAULT, help="blocks with strikes and eye data")
    ap.add_argument("--channel", type=int, default=EPHYS_CH, help="Open Ephys channel shown under the traces")
    ap.add_argument("--out", type=Path, default=None, help="default outputs/clips/strikes_<day>_ch<N>.mp4")
    ap.add_argument("--check-seek", action="store_true")
    a = ap.parse_args()
    EPHYS_CH = a.channel
    DAY3 = a.day_dir
    if a.out is None:
        a.out = OUT_DIR / f"strikes_{DAY3.name}_ch{EPHYS_CH}.mp4"

    if a.check_seek:
        check_seek(DAY3 / f"block_{a.blocks[0]}")
        return

    plan = []
    for b in a.blocks:
        ev = load_block_events(DAY3 / f"block_{b}", camera="top")
        st = ev[ev["kind"].str.startswith("strike") & np.isfinite(ev["ms"])]
        for _, r in st.iterrows():
            if a.only is None or f"{b}:{int(r['strike'])}" in a.only:
                plan.append((b, r.to_dict()))
    print(f"{len(plan)} strikes:", ", ".join(f"{b}:{int(r['strike'])}" for b, r in plan), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    enc = _open_encoder(a.out)
    cache: dict = {}
    for k, (b, strike) in enumerate(plan, start=1):
        block = DAY3 / f"block_{b}"
        if b not in cache:
            cache.clear()
            print(f"loading block {b}", flush=True)
            cache[b] = dict(ephys=_ephys_channel(block, EPHYS_CH),
                            eye={s: _eye_signals(block, s) for s in ("right", "left")},
                            events=_events_for_plot(block),
                            sacc=_saccades(block), lookup=_frame_lookup(block), videos=_videos(block))
        print(f"  strike {k}/{len(plan)}: block {b} strike {int(strike['strike'])} at {strike['ms']:.0f} ms",
              flush=True)
        write_segment(enc, block, cache[b], strike, k, len(plan), a.pre, a.post, a.min_dot_ms, a.slow)
    enc.stdin.close()
    enc.wait()
    print(a.out)


if __name__ == "__main__":
    main()
