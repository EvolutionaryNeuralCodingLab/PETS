"""Convert an Open Ephys legacy recording (.continuous files) into a Kilosort-ready binary.

Python replacement for the MATLAB conversion used before (NSKToolbox, "ch1_32.bin").
On PV_106 its output was checked to be exactly this: raw int16 ADC counts, no scaling,
little-endian, interleaved sample by sample in CH1, CH2, ... CH32 order:

    s0_ch1 s0_ch2 ... s0_ch32 s1_ch1 ... s1_ch32 ...

so the probe files (Flex_Linear_new.prb, Flex_16X2_Nitzan.prb) index 0..31 = CH1..CH32.

What this script adds over a plain concatenation:
- Every record is placed by its own timestamp, so bin sample i is always OE sample
  first_timestamp + i. A gap between records (none in PV_210) is filled with zeros, never
  closed up, so spike times stay aligned with the TTL events.
- A last record that is stamped late and holds only zeros on every channel (OE 0.6 writes one
  when recording stops; 7 of 19 PV_210 blocks have it) is dropped.
- Headers, record sizes, sample rates and timestamps are checked on every channel before
  anything is written; the output is written to "<name>.partial" and renamed only when
  complete; an existing output file is never overwritten.
- Optional: --blank-ttl LINE replaces all channels from --blank-ms PRE POST (default -1 5 ms)
  around every edge of that TTL line by a straight line between the samples just before and
  just after (zeros would leave a step that the high-pass filter turns into a new artifact) (1-based, as in the OE GUI). Used for the LED driver's
  electrical artifact (PV_210: line 1, a 32 ms pulse every 60 s). Each blanked stretch is listed
  in the .json.
- A sidecar "<name>.json" records the source, channel order, µV per bit and the
  first_timestamp needed to put Kilosort's spike times back on the OE clock.

Needs only numpy. Example (on the server, in the kilosort4 env):

    python -m eye_tracking_system_tools.preprocessing.batch oe_to_kilosort_bin "<.../Record Node 106>" /media/E/NimrodL/ks/PV_210/block_012/ch1_32.bin --verify 200
    python -m eye_tracking_system_tools.preprocessing.batch oe_to_kilosort_bin "<...>" out.bin --max-seconds 300      # trial: first 5 minutes
"""
import argparse
import datetime
import json
import os
import re
import sys

import numpy as np

HEADER_BYTES = 1024
SAMPLES_PER_RECORD = 1024
REC_DTYPE = np.dtype([
    ('ts', '<i8'),
    ('n', '<u2'),
    ('rec', '<u2'),
    ('d', '>i2', SAMPLES_PER_RECORD),
    ('marker', 'u1', 10),
])
CHUNK_RECORDS = 512  # 512 records x 32 channels x 2 KB = 32 MB per chunk read


def parse_header(path):
    with open(path, 'rb') as f:
        text = f.read(HEADER_BYTES).decode('latin-1')
    fields = dict(re.findall(r"header\.(\w+)\s*=\s*'?([^';]*)'?;", text))
    return {
        'sampleRate': float(fields['sampleRate']),
        'bitVolts': float(fields['bitVolts']),
        'blockLength': int(fields.get('blockLength', SAMPLES_PER_RECORD)),
        'channel': fields.get('channel', ''),
    }


def find_channel_files(rec_dir, channels):
    files = {}
    for name in os.listdir(rec_dir):
        m = re.fullmatch(r'(.+)_CH(\d+)\.continuous', name)
        if m:
            files.setdefault(int(m.group(2)), []).append(name)
    out = []
    for ch in channels:
        names = files.get(ch, [])
        if len(names) != 1:
            sys.exit(f'CH{ch}: expected one *_CH{ch}.continuous file in {rec_dir}, found {names}')
        out.append(os.path.join(rec_dir, names[0]))
    return out


def open_records(path):
    size = os.path.getsize(path) - HEADER_BYTES
    if size % REC_DTYPE.itemsize:
        sys.exit(f'{path}: size is not a whole number of {REC_DTYPE.itemsize}-byte records')
    return np.memmap(path, dtype=REC_DTYPE, mode='r', offset=HEADER_BYTES)


def plan_layout(paths, maps):
    """Check every channel and decide where each record goes in the output."""
    headers = [parse_header(p) for p in paths]
    for key in ('sampleRate', 'bitVolts', 'blockLength'):
        vals = {h[key] for h in headers}
        if len(vals) != 1:
            sys.exit(f'channels disagree on {key}: {sorted(vals)}')
    if headers[0]['blockLength'] != SAMPLES_PER_RECORD:
        sys.exit(f"blockLength {headers[0]['blockLength']} is not {SAMPLES_PER_RECORD}")
    n_rec = {len(m) for m in maps}
    if len(n_rec) != 1:
        sys.exit(f'channels have different record counts: {sorted(n_rec)}')
    n_rec = n_rec.pop()

    ts = np.array(maps[0]['ts'])  # reads the timestamps of CH1; the others are checked while copying
    nsamp = np.array(maps[0]['n'])
    if np.any(nsamp != SAMPLES_PER_RECORD):
        bad = np.nonzero(nsamp != SAMPLES_PER_RECORD)[0]
        sys.exit(f'records with nsamples != {SAMPLES_PER_RECORD}: {bad[:10]}')
    step = np.diff(ts)
    if np.any(step < SAMPLES_PER_RECORD):
        bad = np.nonzero(step < SAMPLES_PER_RECORD)[0]
        sys.exit(f'records overlap or go backwards after record(s) {bad[:10]}')

    keep = n_rec
    dropped = []
    if n_rec >= 2 and step[-1] != SAMPLES_PER_RECORD:
        if all(not np.any(m['d'][n_rec - 1]) for m in maps):
            keep = n_rec - 1
            dropped.append({'record': int(n_rec - 1), 'timestamp': int(ts[-1]),
                            'why': f'stamped {int(step[-1] - SAMPLES_PER_RECORD)} samples late, all zeros'})
    gaps = [{'after_record': int(i), 'missing_samples': int(step[i] - SAMPLES_PER_RECORD)}
            for i in np.nonzero(step[:keep - 1] != SAMPLES_PER_RECORD)[0]]
    offsets = (ts[:keep] - ts[0]).astype(np.int64)  # output sample of each kept record
    return headers[0], ts, offsets, keep, dropped, gaps


def ttl_edges(rec_dir, line):
    """Timestamps (OE samples) of every edge of TTL line `line` (1-based, as in the OE GUI)."""
    names = [n for n in os.listdir(rec_dir) if n.endswith('.events') and n != 'messages.events']
    if len(names) != 1:
        sys.exit(f'expected one TTL .events file in {rec_dir}, found {names}')
    dt = np.dtype([('ts', '<i8'), ('sn', '<i2'), ('type', 'u1'), ('proc', 'u1'),
                   ('id', 'u1'), ('ch', 'u1'), ('rec', '<u2')])
    e = np.fromfile(os.path.join(rec_dir, names[0]), dtype=dt, offset=HEADER_BYTES)
    e = e[(e['type'] == 3) & (e['ch'] == line - 1)]
    return np.sort(e['ts'].astype(np.int64)), names[0]


def blank_windows(edges, first_ts, fs, pre_ms, post_ms, n_out):
    """Merged [start, end) output-sample windows around each edge."""
    a = edges - first_ts + int(round(pre_ms * fs / 1000))
    b = edges - first_ts + int(round(post_ms * fs / 1000))
    a, b = np.clip(a, 0, n_out), np.clip(b, 0, n_out)
    out = []
    for lo, hi in zip(a, b):
        if hi <= lo:
            continue
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], int(hi))
        else:
            out.append([int(lo), int(hi)])
    return out


def bridge(x, lo, hi):
    """Straight line, per channel, from sample lo-1 to sample hi (ends clipped to the data)."""
    a = x[max(lo - 1, 0)].astype(np.float64)
    b = x[min(hi, len(x) - 1)].astype(np.float64)
    w = (np.arange(lo, hi) - (lo - 1)) / (hi - lo + 1)
    return np.rint(a + (b - a) * w[:, None]).astype('<i2')


def convert(rec_dir, out_path, channels, max_seconds=None, verify=0, blank_ttl=None, blank_ms=(-1.0, 5.0)):
    if os.path.exists(out_path) or os.path.exists(out_path + '.partial'):
        sys.exit(f'{out_path} (or .partial) already exists; not overwriting')
    paths = find_channel_files(rec_dir, channels)
    maps = [open_records(p) for p in paths]
    hdr, ts, offsets, keep, dropped, gaps = plan_layout(paths, maps)
    fs = hdr['sampleRate']
    n_out = int(offsets[keep - 1] + SAMPLES_PER_RECORD)
    if max_seconds is not None:
        n_out = min(n_out, int(round(max_seconds * fs)))
        keep = int(np.searchsorted(offsets, n_out, side='left'))
    n_ch = len(paths)
    blanks, blank_info = [], None
    if blank_ttl is not None:
        edges, ev_name = ttl_edges(rec_dir, blank_ttl)
        blanks = blank_windows(edges, int(ts[0]), fs, blank_ms[0], blank_ms[1], n_out)
        blank_info = {'ttl_line_1based': blank_ttl, 'events_file': ev_name, 'n_edges': int(len(edges)),
                      'ms_around_edge': list(blank_ms), 'n_windows': len(blanks),
                      'blanked_samples': int(sum(b - a for a, b in blanks)),
                      'windows_samples': blanks}

    print(f'{len(paths)} channels, {keep} records, {n_out} samples ({n_out / fs / 60:.1f} min) -> {out_path}')
    for d in dropped:
        print(f"  dropping last record {d['record']}: {d['why']}")
    for g in gaps:
        print(f"  gap after record {g['after_record']}: {g['missing_samples']} samples filled with zeros")
    if blank_info:
        print(f"  blanking TTL line {blank_ttl}: {blank_info['n_edges']} edges, {len(blanks)} windows, "
              f"{blank_info['blanked_samples'] / fs:.2f} s bridged")

    tmp = out_path + '.partial'
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    written = 0
    with open(tmp, 'wb') as f:
        for r0 in range(0, keep, CHUNK_RECORDS):
            r1 = min(r0 + CHUNK_RECORDS, keep)
            s0 = int(offsets[r0])
            s1 = min(int(offsets[r1 - 1]) + SAMPLES_PER_RECORD, n_out)
            block = np.zeros((s1 - s0, n_ch), dtype='<i2')
            rel = offsets[r0:r1] - s0
            for j, m in enumerate(maps):
                chunk = m[r0:r1]
                if j and not np.array_equal(chunk['ts'], ts[r0:r1]):
                    sys.exit(f'{paths[j]}: timestamps differ from CH{channels[0]} in records {r0}-{r1}')
                d = chunk['d']
                for k in range(r1 - r0):
                    a = rel[k]
                    b = min(a + SAMPLES_PER_RECORD, s1 - s0)
                    block[a:b, j] = d[k, :b - a]
            if s0 > written:  # a gap before this chunk
                f.write(np.zeros((s0 - written, n_ch), dtype='<i2').tobytes())
            f.write(block.tobytes())
            written = s1
            if (r0 // CHUNK_RECORDS) % 20 == 0:
                print(f'  {100 * r1 / keep:5.1f}%', flush=True)
    if written != n_out or os.path.getsize(tmp) != n_out * n_ch * 2:
        sys.exit(f'wrote {written} samples, expected {n_out}; leaving {tmp} for inspection')
    if blanks:
        out = np.memmap(tmp, dtype='<i2', mode='r+').reshape(-1, n_ch)
        for lo, hi in blanks:
            out[lo:hi] = bridge(out, lo, hi)
        out.flush()
        del out
    os.rename(tmp, out_path)

    meta = {
        'source_dir': os.path.abspath(rec_dir),
        'channel_files': [os.path.basename(p) for p in paths],
        'channel_order': [f'CH{c}' for c in channels],
        'n_channels': n_ch,
        'n_samples': n_out,
        'dtype': 'int16 little-endian, interleaved (sample-major)',
        'sample_rate_hz': fs,
        'microvolts_per_bit': hdr['bitVolts'],
        'first_timestamp': int(ts[0]),
        'note': 'bin sample i = Open Ephys sample first_timestamp + i',
        'dropped_records': dropped,
        'gaps_zero_filled': gaps,
        'truncated_to_seconds': max_seconds,
        'blanked': blank_info,
        'converter': 'PETS preprocessing/batch/oe_to_kilosort_bin.py',
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    with open(os.path.splitext(out_path)[0] + '.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print('done')

    if verify:
        verify_output(out_path, maps, channels, ts, offsets[:keep], n_out, verify, blanks)


def verify_output(out_path, maps, channels, ts, offsets, n_out, n_checks, blanks=(), seed=0):
    """Compare random 1024-sample windows of the output with the .continuous files
    (outside blanked stretches; those must be straight bridges)."""
    out = np.memmap(out_path, dtype='<i2', mode='r').reshape(-1, len(maps))
    for lo, hi in blanks:
        if not np.array_equal(out[lo:hi], bridge(out, lo, hi)):
            sys.exit(f'blanked window {lo}-{hi} is not a straight bridge')
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(n_checks):
        r = int(rng.integers(len(offsets)))
        j = int(rng.integers(len(maps)))
        a = int(offsets[r])
        b = min(a + SAMPLES_PER_RECORD, n_out)
        want = maps[j]['d'][r][:b - a].astype('<i2')
        keep = np.ones(b - a, bool)
        for lo, hi in blanks:
            if hi > a and lo < b:
                keep[max(lo, a) - a:min(hi, b) - a] = False
        if not np.array_equal(out[a:b, j][keep], want[keep]):
            bad += 1
            print(f'  MISMATCH record {r} CH{channels[j]}')
    print(f'verify: {n_checks - bad}/{n_checks} random record windows identical to the source')
    if bad:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording_dir', help='folder with the *_CH<n>.continuous files (the Record Node folder)')
    ap.add_argument('out_bin', help='output .bin path (must not exist)')
    ap.add_argument('--channels', default='1-32', help="e.g. '1-32' (default) or '1,2,5-8'")
    ap.add_argument('--max-seconds', type=float, default=None, help='convert only the first N seconds')
    ap.add_argument('--verify', type=int, default=0, help='check N random windows against the source afterwards')
    ap.add_argument('--blank-ttl', type=int, default=None,
                    help='zero all channels around every edge of this TTL line (1-based, as in the OE GUI)')
    ap.add_argument('--blank-ms', type=float, nargs=2, default=(-1.0, 5.0), metavar=('PRE', 'POST'),
                    help='window around each edge in ms (default -1 5)')
    args = ap.parse_args()
    chans = []
    for part in args.channels.split(','):
        lo, _, hi = part.partition('-')
        chans += list(range(int(lo), int(hi or lo) + 1))
    convert(args.recording_dir, args.out_bin, chans, args.max_seconds, args.verify,
            args.blank_ttl, tuple(args.blank_ms))


if __name__ == '__main__':
    main()
