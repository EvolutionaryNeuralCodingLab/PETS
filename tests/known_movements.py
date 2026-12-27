"""Add movements of known shape to quiet stretches of the real recordings, and see what the finder says.

Shapes are lists of degrees per VIDEO frame, so the truth is exact: the first and last listed frames
are the start and end. Real tracking noise, real frame timing, random direction. Prints a table.
Run: PYTHONPATH=src:tests python tests/known_movements.py PV_288 [setting=value ...]
The short version of this runs in test_eye_movements.py.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd
import yaml

import old_detector_fingerprint as old
from eye_tracking_system_tools.analysis import eye_movements as em

R = np.random.default_rng(3)
ROOM = 45  # quiet rows needed on each side


def shapes():
    """name -> function giving (steps in deg per video frame, [(first, last) frame of each true movement])"""
    u = R.uniform
    def one(s): return np.array(s, float), [(0, len(s) - 1)]
    def saccade(lo, hi):
        a = u(lo, hi); n = max(2, int(round((20 + 2.5 * a) / 16))); x = np.linspace(0, 1, n + 1)
        return one(np.diff(x - np.sin(2 * np.pi * x) / 2 / np.pi) * a)
    def drift(speed):
        return one(np.full(max(2, int(round(u(1.5, 4) / speed))), speed))
    def back():  # out, then back slower: two movements
        a = u(3, 10); return np.r_[a * .4, a * .6, -a * .25, -a * .15, -a * .1], [(0, 1), (2, 4)]
    return {
        "one-frame jump 1-2 deg": lambda: one([u(1, 2)]),
        "one-frame jump 2-10 deg": lambda: one([u(2, 10)]),
        "saccade 2-15 deg, smooth": lambda: saccade(2, 15),
        "slow buildup, 2 frames": lambda: one([u(.4, .6), u(.5, .7), u(2, 4), u(2, 4)]),
        "slow end, 2 frames": lambda: one([u(2, 4), u(2, 4), u(.5, .7), u(.4, .6)]),
        "slow end, 5 frames": lambda: one([u(2, 4), u(2, 4), .7, .6, .5, .5, .4]),
        "one slow frame inside": lambda: one([u(2, 4), u(.3, .6), u(2, 4)]),
        "out and back": back,
        **{f"drift {v * 62.5:.0f} deg/s": (lambda v=v: drift(v)) for v in (.6, .4, .2, .1, .05, .03)},
    }


def quiet_spots(trace, s):
    """Rows with nothing found and nothing missing for ROOM rows on each side."""
    m, _ = em.find_movements(trace, s)
    t = em._Steps(trace, s)
    busy = np.zeros(len(trace), bool); busy[t.row[~t.known]] = True
    for a, b in zip(m.before_row, m.end_row): busy[a : b + 1] = True
    ok = ~em._widen(busy, ROOM)
    spots, last = [], -10**9
    for i in np.flatnonzero(ok):
        if i - last > 3 * ROOM: spots.append(i); last = i
    return np.array(spots), t


def inject(trace, spots, shape):
    out = trace.copy(); f = trace.eye_frame.to_numpy(float); add = np.zeros((len(trace), 2)); truth = []
    for spot in spots:
        steps, parts = shape(); a = R.uniform(0, 2 * np.pi); way = np.array([np.cos(a), np.sin(a)])
        path = np.r_[0, np.cumsum(steps)]
        k = np.clip(f - f[spot], 0, len(steps)); k = np.where(np.isfinite(k), k, 0).astype(int)
        k[:spot] = 0
        hold = path[k]
        hold[spot + ROOM :] = 0  # taken back out, far enough away; that place is not scored
        add += np.outer(hold, way)
        for p, q in parts:
            row = lambda n: spot + int(np.searchsorted(k[spot : spot + ROOM], n))
            truth.append((spot, row(p + 1), row(q + 1), path[q + 1] - path[p]))
    out[["k_phi", "k_theta"]] += add
    return out, truth


def score(found, truth, spots):
    m = found.sort_values("start_row"); rows = []
    for spot in spots:
        near = m[(m.end_row > spot) & (m.start_row < spot + ROOM - 1)]
        want = [t for t in truth if t[0] == spot]
        for _, a, b, size in want:
            hit = near[(near.end_row >= a) & (near.start_row <= b)]
            if len(hit): h = hit.loc[hit.size_deg.idxmax()]; rows.append((1, len(near) / len(want), abs(h.start_row - a), abs(h.end_row - b), h.size_deg / abs(size), h.crosses_threshold))
            else: rows.append((0, len(near) / len(want), *[np.nan] * 4))
    return pd.DataFrame(rows, columns="found count start end size fast".split())


def table(animal, s, names=None, most=250):
    r = old.detect(animal); out = {}
    for eye, trace in (("L", r.left), ("R", r.right)):
        spots, _ = quiet_spots(trace, s)
        spots = spots[R.permutation(len(spots))[:most]]
        for name, shape in shapes().items():
            if names and name not in names:
                continue
            x, truth = inject(trace, spots, shape); z = score(em.find_movements(x, s)[0], truth, spots)
            out[eye, name] = dict(n=len(z), found=z.found.mean(), per_true=z["count"].mean(), start_within_1=(z.start <= 1).sum() / z.found.sum() if z.found.sum() else np.nan,
                end_within_1=(z.end <= 1).sum() / z.found.sum() if z.found.sum() else np.nan, size_median=z["size"].median(), size_p10=z["size"].quantile(.1), size_p90=z["size"].quantile(.9))
    return pd.DataFrame(out).T.round(2)


if __name__ == "__main__":
    s = em.load_settings()
    for a in sys.argv[2:]: s = dataclasses.replace(s, **{a.split("=")[0]: yaml.safe_load(a.split("=")[1])})
    print(sys.argv[1:], "\n", table(sys.argv[1], s).to_string())
