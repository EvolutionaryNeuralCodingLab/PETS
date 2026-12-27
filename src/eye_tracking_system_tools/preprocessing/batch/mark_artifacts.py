"""Mark artifact stretches on a finished Kilosort run, without changing any Kilosort file.

Two kinds of stretch:
- TTL: a window around every edge of one TTL line (1-based, as in the OE GUI). PV_210: the LED
  driver, line 1, gives a ~410 uV jolt on 8-15 channels at its pulses.
- jolt: moments where at least --jolt-min-ch channels exceed --jolt-x-noise times their own noise
  (median absolute deviation, from 20 one-second samples of the file) at the same sample, after a
  300 Hz high-pass. On PV_210 block_012, 8x and 12 channels catch every event in the two movement
  bursts and the LED edges, and nothing else (movement-like events that hit the whole probe at once; a neuron reaches ~100 um).
  Samples closer than --merge-ms are merged, then each stretch is padded by --pad-ms.

Writes into the results folder (Kilosort's own files are not touched):
- artifact_intervals.tsv : kind, start/end in bin samples, in OE sample numbers and in seconds
- spikes_in_artifact.npy : bool per spike (same order as spike_times.npy)
- artifact_by_unit.tsv   : per unit, total spikes and spikes inside a stretch

    python -m eye_tracking_system_tools.preprocessing.batch mark_artifacts <ch1_32.bin> <results_dir> --recording-dir "<Record Node>" --ttl-line 1

Needs the .json written by oe_to_kilosort_bin.py beside the binary (for first_timestamp).
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

HEADER_BYTES = 1024


def ttl_edges(rec_dir, line):
    names = [n for n in os.listdir(rec_dir) if n.endswith('.events') and n != 'messages.events']
    if len(names) != 1:
        sys.exit(f'expected one TTL .events file in {rec_dir}, found {names}')
    dt = np.dtype([('ts', '<i8'), ('sn', '<i2'), ('type', 'u1'), ('proc', 'u1'),
                   ('id', 'u1'), ('ch', 'u1'), ('rec', '<u2')])
    e = np.fromfile(os.path.join(rec_dir, names[0]), dtype=dt, offset=HEADER_BYTES)
    e = e[(e['type'] == 3) & (e['ch'] == line - 1)]
    return np.sort(e['ts'].astype(np.int64))


def merge(lo, hi, gap=0):
    order = np.argsort(lo)
    out = []
    for a, b in zip(lo[order], hi[order]):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], int(b))
        else:
            out.append([int(a), int(b)])
    return out


def find_jolts(x, fs, x_noise, min_ch, merge_ms, pad_ms, chunk_s=30):
    sos = butter(3, 300, btype='high', fs=fs, output='sos')
    starts = np.linspace(0, len(x) - fs, 20).astype(int)
    sample = np.concatenate([sosfiltfilt(sos, x[a:a + int(fs)].astype(np.float32), axis=0)[1000:-1000]
                             for a in starts])
    thr = x_noise * np.median(np.abs(sample), 0) / 0.6745
    pad_edge = int(0.05 * fs)
    hits = []
    step = int(chunk_s * fs)
    for s0 in range(0, len(x), step):
        a, b = max(0, s0 - pad_edge), min(len(x), s0 + step + pad_edge)
        h = sosfiltfilt(sos, x[a:b].astype(np.float32), axis=0)
        n = (np.abs(h) > thr).sum(1)
        idx = np.nonzero(n >= min_ch)[0] + a
        hits.append(idx[(idx >= s0) & (idx < s0 + step)])
    hits = np.concatenate(hits) if hits else np.array([], int)
    if not len(hits):
        return []
    pad = int(round(pad_ms * fs / 1000))
    out = merge(hits, hits + 1, gap=int(round(merge_ms * fs / 1000)))
    return [[max(0, a - pad), min(len(x), b + pad)] for a, b in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bin')
    ap.add_argument('results_dir')
    ap.add_argument('--recording-dir', help='Record Node folder (for the TTL .events file)')
    ap.add_argument('--ttl-line', type=int, default=None, help='TTL line to mark (1-based)')
    ap.add_argument('--ttl-ms', type=float, nargs=2, default=(-1.0, 5.0), metavar=('PRE', 'POST'))
    ap.add_argument('--jolt-x-noise', type=float, default=8.0)
    ap.add_argument('--jolt-min-ch', type=int, default=12)
    ap.add_argument('--merge-ms', type=float, default=10.0)
    ap.add_argument('--pad-ms', type=float, default=5.0)
    args = ap.parse_args()

    meta = json.load(open(os.path.splitext(args.bin)[0] + '.json'))
    fs, n_ch, first = meta['sample_rate_hz'], meta['n_channels'], meta['first_timestamp']
    x = np.memmap(args.bin, dtype='<i2', mode='r').reshape(-1, n_ch)
    for f in ('artifact_intervals.tsv', 'spikes_in_artifact.npy', 'artifact_by_unit.tsv'):
        if os.path.exists(os.path.join(args.results_dir, f)):
            sys.exit(f'{f} already exists in {args.results_dir}; not overwriting')

    rows = []
    if args.ttl_line is not None:
        e = ttl_edges(args.recording_dir, args.ttl_line) - first
        lo = np.clip(e + int(round(args.ttl_ms[0] * fs / 1000)), 0, len(x))
        hi = np.clip(e + int(round(args.ttl_ms[1] * fs / 1000)), 0, len(x))
        rows += [(f'ttl{args.ttl_line}', a, b) for a, b in merge(lo, hi) if b > a]
    rows += [('jolt', a, b) for a, b in find_jolts(x, fs, args.jolt_x_noise,
                                                   args.jolt_min_ch, args.merge_ms, args.pad_ms)]
    rows.sort(key=lambda r: r[1])

    with open(os.path.join(args.results_dir, 'artifact_intervals.tsv'), 'w') as f:
        f.write('kind\tstart_sample\tend_sample\tstart_oe_sample\tend_oe_sample\tstart_s\tend_s\n')
        for k, a, b in rows:
            f.write(f'{k}\t{a}\t{b}\t{a + first}\t{b + first}\t{a / fs:.5f}\t{b / fs:.5f}\n')

    st = np.load(os.path.join(args.results_dir, 'spike_times.npy')).astype(np.int64).ravel()
    sc = np.load(os.path.join(args.results_dir, 'spike_clusters.npy')).ravel()
    order = np.argsort(st, kind='stable')
    sorted_st = st[order]
    inside = np.zeros(len(st), bool)
    for _, a, b in rows:
        i0, i1 = np.searchsorted(sorted_st, [a, b])
        inside[order[i0:i1]] = True
    np.save(os.path.join(args.results_dir, 'spikes_in_artifact.npy'), inside)

    with open(os.path.join(args.results_dir, 'artifact_by_unit.tsv'), 'w') as f:
        f.write('cluster_id\tn_spikes\tn_in_artifact\tpct_in_artifact\n')
        for c in np.unique(sc):
            m = sc == c
            f.write(f'{c}\t{m.sum()}\t{inside[m].sum()}\t{100 * inside[m].mean():.2f}\n')

    kinds = {k: [r for r in rows if r[0] == k] for k in {r[0] for r in rows}}
    for k, r in sorted(kinds.items()):
        print(f'{k}: {len(r)} stretches, {sum(b - a for _, a, b in r) / fs:.2f} s')
    print(f'spikes inside a stretch: {inside.sum()} of {len(st)}')


if __name__ == '__main__':
    main()
