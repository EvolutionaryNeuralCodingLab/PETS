"""Arena-side LED trace: how bright the head-mounted eye-camera IR LEDs look in the arena's top camera.

Prototype (not yet in the GUI). Per arena frame it counts saturated pixels (>= --sat) outside a
"static bright" mask, i.e. pixels saturated in most of 40 frames sampled across the whole video
(the arena rim and fixed lights). What is left is mostly the head LEDs, so the count drops to
near zero at each LED_driver blink (32 ms, ~2 arena frames), and jumps at each Arena_IR pulse
(the arena IR flash, ~2 s every 10 min), which also shows in the whole-frame mean.

Usage:
    python arena_led_trace.py <top_video.mp4> --out trace.npz [--start 0 --n 2700]
Writes arrays: frame, led_px (moving saturated pixels), frame_mean, and the static mask.
"""
import argparse
import subprocess
import time

import numpy as np
from scipy.ndimage import binary_dilation


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames", "-of", "csv=p=0", video],
                         capture_output=True, text=True).stdout.strip().split(",")
    w, h, rate, n = out
    num, den = rate.split("/")
    return int(w), int(h), float(num) / float(den), int(n)


def frame_at(video, i, w, h, fps):
    b = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{i / fps:.3f}", "-i", video, "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(h, w)


def static_mask(video, w, h, fps, n_frames, sat, n_samples=40, frac=0.5, grow=3):
    idx = np.linspace(min(500, n_frames // 10), n_frames - min(500, n_frames // 10), n_samples).astype(int)
    samp = np.stack([frame_at(video, i, w, h, fps) for i in idx])
    return binary_dilation((samp >= sat).mean(0) > frac, iterations=grow)


def trace(video, start=0, n=None, sat=250):
    w, h, fps, n_frames = probe(video)
    mask = static_mask(video, w, h, fps, n_frames, sat)
    keep = ~mask
    n = n_frames - start if n is None else n
    cmd = ["ffmpeg", "-v", "error", "-threads", "4"]
    if start:
        cmd += ["-ss", f"{start / fps:.4f}"]
    cmd += ["-i", video, "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 8)
    led, mean = [], []
    for _ in range(n):
        buf = proc.stdout.read(w * h)
        if len(buf) < w * h:
            break
        f = np.frombuffer(buf, np.uint8).reshape(h, w)
        led.append(int(np.count_nonzero(f[keep] >= sat)))
        mean.append(float(f.mean()))
    proc.kill()
    return dict(frame=np.arange(start, start + len(led)), led_px=np.array(led), frame_mean=np.array(mean),
                static_mask=mask, fps=fps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--sat", type=int, default=250)
    a = ap.parse_args()
    t0 = time.time()
    r = trace(a.video, a.start, a.n, a.sat)
    np.savez_compressed(a.out, **r)
    print(f"{len(r['led_px'])} frames in {time.time() - t0:.1f}s -> {a.out}")
