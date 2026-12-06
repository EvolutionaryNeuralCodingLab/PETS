"""Artifact stretches of a block, and flagging the spikes that fall inside them.

Two kinds of stretch:
- ``ttl<N>``: a window around every edge of one TTL line (PV_210: the LED driver, line 1, whose
  pulses give a ~410 uV jolt on 8-15 channels).
- ``jolt``: moments where at least ``min_channels`` channels exceed ``x_noise`` times their own noise
  (median absolute deviation from 20 one-second samples) at the same sample after a 300 Hz
  high-pass: movement-like events that hit the whole probe at once (a neuron reaches ~100 um).
  Close hits are merged and each stretch is padded. On PV_210 block_012, 8x and 12 channels caught
  every event in the two movement bursts and the LED edges, and nothing else.

Nothing here changes Kilosort's output; the table and the per-spike flags are separate files.
"""
from __future__ import annotations

import csv
import os

import numpy as np

from ._common import merge_intervals, read_json, ttl_edges

JOLT_DEFAULTS = dict(x_noise=8.0, min_channels=12, merge_ms=10.0, pad_ms=5.0)
INTERVAL_COLUMNS = ['kind', 'start_sample', 'end_sample', 'start_oe_sample', 'end_oe_sample', 'start_s', 'end_s']


def ttl_intervals(rec_dir, line, first_ts, fs, n_samples, ms=(-1.0, 5.0)):
    e = ttl_edges(rec_dir, line) - first_ts
    lo = np.clip(e + int(round(ms[0] * fs / 1000)), 0, n_samples)
    hi = np.clip(e + int(round(ms[1] * fs / 1000)), 0, n_samples)
    return merge_intervals(lo, hi)


def find_jolts(x, fs, x_noise=8.0, min_channels=12, merge_ms=10.0, pad_ms=5.0, chunk_s=30):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(3, 300, btype='high', fs=fs, output='sos')
    one = int(fs)
    starts = np.linspace(0, max(len(x) - one, 0), 20).astype(int)
    sample = np.concatenate([sosfiltfilt(sos, x[a:a + one].astype(np.float32), axis=0)[1000:-1000]
                             for a in starts])
    thr = x_noise * np.median(np.abs(sample), 0) / 0.6745
    edge = int(0.05 * fs)
    step = int(chunk_s * fs)
    hits = []
    for s0 in range(0, len(x), step):
        a, b = max(0, s0 - edge), min(len(x), s0 + step + edge)
        h = sosfiltfilt(sos, x[a:b].astype(np.float32), axis=0)
        idx = np.nonzero((np.abs(h) > thr).sum(1) >= min_channels)[0] + a
        hits.append(idx[(idx >= s0) & (idx < s0 + step)])
    hits = np.concatenate(hits) if hits else np.array([], int)
    if not len(hits):
        return []
    pad = int(round(pad_ms * fs / 1000))
    merged = merge_intervals(hits, hits + 1, gap=int(round(merge_ms * fs / 1000)))
    return [[max(0, a - pad), min(len(x), b + pad)] for a, b in merged]


def block_intervals(bin_path, rec_dir=None, ttl_line=None, ttl_ms=(-1.0, 5.0), jolts=None):
    """All artifact stretches of one block binary (needs the .json beside it)."""
    meta = read_json(os.path.splitext(bin_path)[0] + '.json')
    fs, n_ch = meta['sample_rate_hz'], meta['n_channels']
    x = np.memmap(bin_path, dtype='<i2', mode='r').reshape(-1, n_ch)
    rows = []
    if ttl_line is not None:
        rows += [(f'ttl{ttl_line}', a, b) for a, b in
                 ttl_intervals(rec_dir or meta['source_dir'], ttl_line, meta['first_timestamp'], fs, len(x), ttl_ms)]
    j = {**JOLT_DEFAULTS, **(jolts or {})}
    rows += [('jolt', a, b) for a, b in find_jolts(x, fs, **j)]
    rows.sort(key=lambda r: (r[1], r[0]))
    return rows, meta


def write_intervals(path, rows, first_ts, fs):
    with open(path, 'w') as f:
        f.write('\t'.join(INTERVAL_COLUMNS) + '\n')
        for k, a, b in rows:
            f.write(f'{k}\t{a}\t{b}\t{a + first_ts}\t{b + first_ts}\t{a / fs:.5f}\t{b / fs:.5f}\n')


def read_intervals(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter='\t'))


def spikes_inside(spike_times, intervals) -> np.ndarray:
    """Bool per spike: inside any [start_sample, end_sample) of `intervals` (dicts or tuples)."""
    st = np.asarray(spike_times, dtype=np.int64).ravel()
    order = np.argsort(st, kind='stable')
    s = st[order]
    inside = np.zeros(len(st), bool)
    for iv in intervals:
        a, b = (int(iv['start_sample']), int(iv['end_sample'])) if isinstance(iv, dict) else (int(iv[1]), int(iv[2]))
        i0, i1 = np.searchsorted(s, [a, b])
        inside[order[i0:i1]] = True
    return inside


def flag_spikes(results_dir, intervals) -> int:
    """Write spikes_in_artifact.npy and artifact_by_unit.tsv into a Kilosort results folder."""
    st = np.load(os.path.join(results_dir, 'spike_times.npy')).astype(np.int64).ravel()
    sc = np.load(os.path.join(results_dir, 'spike_clusters.npy')).ravel()
    inside = spikes_inside(st, intervals)
    np.save(os.path.join(results_dir, 'spikes_in_artifact.npy'), inside)
    with open(os.path.join(results_dir, 'artifact_by_unit.tsv'), 'w') as f:
        f.write('cluster_id\tn_spikes\tn_in_artifact\tpct_in_artifact\n')
        for c in np.unique(sc):
            m = sc == c
            f.write(f'{c}\t{m.sum()}\t{inside[m].sum()}\t{100 * inside[m].mean():.2f}\n')
    return int(inside.sum())
