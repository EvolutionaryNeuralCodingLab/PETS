"""Signals around events: epochs of a continuous signal, trial rejection, PSTH, event rates.

Continuous signals are on a 1 kHz grid where sample k = ms k (the LFP cache), so an event at
``on_ms`` is sample ``round(on_ms)``. Point processes (spikes) stay in Open Ephys samples.
"""
from __future__ import annotations

import numpy as np


def epochs(x: np.ndarray, ok: np.ndarray, on_ms, half_ms: int, baseline_ms=(-300, -100)) -> np.ndarray:
    """Cut ``x`` ([n] or [ch, n], 1 kHz) at each onset, -half..+half ms inclusive.

    Events whose window leaves the recording or touches a sample with ``ok`` False are dropped.
    Each trial minus its mean over ``baseline_ms`` ([lo, hi) ms; None = no baseline).
    Returns [trial, time] or [trial, ch, time].
    """
    t = np.arange(-half_ms, half_ms + 1)
    n = x.shape[-1]
    k = np.round(np.asarray(on_ms, float)).astype(int)
    k = k[(k - half_ms >= 0) & (k + half_ms < n)]
    keep = [i for i in k if ok[i - half_ms:i + half_ms + 1].all()]
    if not keep:
        return np.empty((0,) + x.shape[:-1] + (t.size,), np.float32)
    tr = x[..., np.asarray(keep)[:, None] + t[None, :]]
    if tr.ndim == 3:
        tr = tr.transpose(1, 0, 2)
    if baseline_ms is not None:
        b = (t >= baseline_ms[0]) & (t < baseline_ms[1])
        tr = tr - tr[..., b].mean(-1, keepdims=True)
    return tr


def reject_by_sd(tr: np.ndarray, k: float = 5.0) -> np.ndarray:
    """Drop trials whose sd over time exceeds k x the median trial sd (needs >= 3 trials)."""
    if k is None or len(tr) < 3:
        return tr
    sd = tr.std(-1)
    return tr[sd <= k * np.median(sd)]


def mean_sem(tr: np.ndarray):
    return tr.mean(0), tr.std(0) / np.sqrt(len(tr))


# ----------------------------------------------------------------------------- spikes

def psth_counts(spike_samples: np.ndarray, on_samples, window_s: float, bin_s: float,
                fs: float = 20000.0) -> tuple[np.ndarray, np.ndarray]:
    """Spike counts per event per bin, [event, bin], and the bin centres [s].

    ``spike_samples`` sorted. Bins are [-window, +window] in steps of ``bin_s``.
    """
    edges = np.arange(-window_s, window_s + bin_s / 2, bin_s)
    out = []
    for on in np.asarray(on_samples, float):
        i0, i1 = np.searchsorted(spike_samples, [on - window_s * fs, on + window_s * fs])
        out.append(np.histogram((spike_samples[i0:i1] - on) / fs, edges)[0])
    return np.array(out).reshape(-1, len(edges) - 1), edges[:-1] + bin_s / 2


def gaussian_smooth(x: np.ndarray, sd_bins: float = 2) -> np.ndarray:
    """Gaussian smoothing along the last axis, +-4 sd kernel, reflected edges."""
    k = np.exp(-0.5 * (np.arange(-4 * sd_bins, 4 * sd_bins + 1) / sd_bins) ** 2)
    k /= k.sum()
    p = int(4 * sd_bins)
    if p == 0:
        return np.array(x, float)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, p, mode="reflect"), k, "same")[p:-p], -1, x)


def rate_curve(counts: np.ndarray, bin_s: float, sd_bins: float = 2):
    """Mean rate [1/s] and SEM over events, both smoothed (the SEM from per-event smoothed rates)."""
    c = np.asarray(counts, float) / bin_s
    return gaussian_smooth(c.mean(0), sd_bins), gaussian_smooth(c, sd_bins).std(0) / np.sqrt(len(c))


# ----------------------------------------------------------------------------- event rates

def event_rate_around(event_ms: np.ndarray, lock_ms, window_ms: float, bin_ms: float):
    """Per lock, a histogram of ``event_ms`` relative to it, in events/s; [lock, bin], centres [s]."""
    bins = np.arange(-window_ms, window_ms + 1, bin_ms)
    rows = [np.histogram(np.asarray(event_ms, float) - l, bins)[0] for l in np.asarray(lock_ms, float)]
    return (np.array(rows).reshape(-1, len(bins) - 1) / (bin_ms / 1000.0),
            (bins[:-1] + bins[1:]) / 2000.0)
