"""Open Ephys legacy recording (.continuous files) -> Kilosort-ready binary.

The binary is raw int16 ADC counts (no scaling), little-endian, interleaved sample by sample in
CH1, CH2, ... order:  s0_ch1 s0_ch2 ... s0_chN s1_ch1 ...  This is exactly the old MATLAB
(NSKToolbox) ``ch1_32.bin`` (checked sample for sample on PV_106, 2026-12-06), so probe files index
0..N-1 = CH1..CHN.

On top of a plain concatenation:
- every record is placed by its own timestamp: bin sample i is always OE sample first_timestamp + i.
  A gap between records is filled with zeros, never closed up;
- a last record stamped late that holds only zeros on every channel (OE 0.6 writes one when
  recording stops) is dropped;
- headers, record sizes, sample rates and timestamps are checked on every channel first; the output
  is written to ``<name>.partial`` and renamed only when complete; nothing is overwritten;
- optional bridging around every edge of one TTL line (the LED driver on PV_210): all channels from
  ``bridge_ms[0]`` to ``bridge_ms[1]`` ms around each edge become a straight line between the samples
  just before and after (zeros would leave a step that the high-pass filter turns into a new
  artifact);
- a sidecar ``<name>.json`` records source, channel order, uV per bit, first_timestamp, dropped
  records, gaps and bridged stretches.

Only numpy is needed, so it runs in the Kilosort environment.
"""
from __future__ import annotations

import datetime
import os
import re

import numpy as np

from ._common import (HEADER_BYTES, EphysError, bridge_rows, events_file, merge_intervals,
                      refuse_existing, ttl_edges, write_json)

SAMPLES_PER_RECORD = 1024
REC_DTYPE = np.dtype([
    ('ts', '<i8'),
    ('n', '<u2'),
    ('rec', '<u2'),
    ('d', '>i2', SAMPLES_PER_RECORD),
    ('marker', 'u1', 10),
])
CHUNK_RECORDS = 512  # 512 records x 32 channels x 2 KB = 32 MB per read


def parse_header(path: str) -> dict:
    with open(path, 'rb') as f:
        text = f.read(HEADER_BYTES).decode('latin-1')
    fields = dict(re.findall(r"header\.(\w+)\s*=\s*'?([^';]*)'?;", text))
    return {
        'sampleRate': float(fields['sampleRate']),
        'bitVolts': float(fields['bitVolts']),
        'blockLength': int(fields.get('blockLength', SAMPLES_PER_RECORD)),
        'channel': fields.get('channel', ''),
    }


def find_channel_files(rec_dir: str, channels) -> list[str]:
    files: dict[int, list[str]] = {}
    for name in os.listdir(rec_dir):
        m = re.fullmatch(r'(.+)_CH(\d+)\.continuous', name)
        if m:
            files.setdefault(int(m.group(2)), []).append(name)
    out = []
    for ch in channels:
        names = files.get(ch, [])
        if len(names) != 1:
            raise EphysError(f'CH{ch}: expected one *_CH{ch}.continuous file in {rec_dir}, found {names}')
        out.append(os.path.join(rec_dir, names[0]))
    return out


def open_records(path: str) -> np.memmap:
    size = os.path.getsize(path) - HEADER_BYTES
    if size % REC_DTYPE.itemsize:
        raise EphysError(f'{path}: size is not a whole number of {REC_DTYPE.itemsize}-byte records')
    return np.memmap(path, dtype=REC_DTYPE, mode='r', offset=HEADER_BYTES)


def plan_layout(paths, maps):
    """Check every channel and decide where each record goes in the output.

    Returns (header, timestamps, offsets, n_kept_records, dropped, gaps).
    """
    headers = [parse_header(p) for p in paths]
    for key in ('sampleRate', 'bitVolts', 'blockLength'):
        vals = {h[key] for h in headers}
        if len(vals) != 1:
            raise EphysError(f'channels disagree on {key}: {sorted(vals)}')
    if headers[0]['blockLength'] != SAMPLES_PER_RECORD:
        raise EphysError(f"blockLength {headers[0]['blockLength']} is not {SAMPLES_PER_RECORD}")
    n_rec = {len(m) for m in maps}
    if len(n_rec) != 1:
        raise EphysError(f'channels have different record counts: {sorted(n_rec)}')
    n_rec = n_rec.pop()
    if n_rec == 0:
        raise EphysError('no records')

    ts = np.array(maps[0]['ts'])  # the other channels are checked while copying
    nsamp = np.array(maps[0]['n'])
    if np.any(nsamp != SAMPLES_PER_RECORD):
        bad = np.nonzero(nsamp != SAMPLES_PER_RECORD)[0]
        raise EphysError(f'records with nsamples != {SAMPLES_PER_RECORD}: {bad[:10]}')
    step = np.diff(ts)
    if np.any(step < SAMPLES_PER_RECORD):
        bad = np.nonzero(step < SAMPLES_PER_RECORD)[0]
        raise EphysError(f'records overlap or go backwards after record(s) {bad[:10]}')

    keep = n_rec
    dropped = []
    if n_rec >= 2 and step[-1] != SAMPLES_PER_RECORD:
        if all(not np.any(m['d'][n_rec - 1]) for m in maps):
            keep = n_rec - 1
            dropped.append({'record': int(n_rec - 1), 'timestamp': int(ts[-1]),
                            'why': f'stamped {int(step[-1] - SAMPLES_PER_RECORD)} samples late, all zeros'})
    gaps = [{'after_record': int(i), 'missing_samples': int(step[i] - SAMPLES_PER_RECORD)}
            for i in np.nonzero(step[:keep - 1] != SAMPLES_PER_RECORD)[0]]
    offsets = (ts[:keep] - ts[0]).astype(np.int64)
    return headers[0], ts, offsets, keep, dropped, gaps


def bridge_windows(edges, first_ts, fs, pre_ms, post_ms, n_out) -> list[list[int]]:
    """Merged [start, end) output-sample windows around each TTL edge."""
    a = np.clip(edges - first_ts + int(round(pre_ms * fs / 1000)), 0, n_out)
    b = np.clip(edges - first_ts + int(round(post_ms * fs / 1000)), 0, n_out)
    return merge_intervals(a, b)


def convert(rec_dir: str, out_path: str, channels=range(1, 33), max_seconds: float | None = None,
            verify: int = 0, bridge_ttl: int | None = None, bridge_ms=(-1.0, 5.0), log=print) -> dict:
    """Write the binary and its .json; return the .json contents."""
    refuse_existing(out_path)
    channels = list(channels)
    paths = find_channel_files(rec_dir, channels)
    maps = [open_records(p) for p in paths]
    hdr, ts, offsets, keep, dropped, gaps = plan_layout(paths, maps)
    fs = hdr['sampleRate']
    n_out = int(offsets[keep - 1] + SAMPLES_PER_RECORD)
    if max_seconds is not None:
        n_out = min(n_out, int(round(max_seconds * fs)))
        keep = int(np.searchsorted(offsets, n_out, side='left'))
    n_ch = len(paths)

    bridges, bridge_info = [], None
    if bridge_ttl is not None:
        edges = ttl_edges(rec_dir, bridge_ttl)
        bridges = bridge_windows(edges, int(ts[0]), fs, bridge_ms[0], bridge_ms[1], n_out)
        bridge_info = {'ttl_line_1based': bridge_ttl, 'events_file': os.path.basename(events_file(rec_dir)),
                       'n_edges': int(len(edges)), 'ms_around_edge': list(bridge_ms),
                       'n_windows': len(bridges), 'blanked_samples': int(sum(b - a for a, b in bridges)),
                       'method': 'straight line between the samples just before and after',
                       'windows_samples': bridges}

    log(f'{n_ch} channels, {keep} records, {n_out} samples ({n_out / fs / 60:.1f} min) -> {out_path}')
    for d in dropped:
        log(f"  dropping last record {d['record']}: {d['why']}")
    for g in gaps:
        log(f"  gap after record {g['after_record']}: {g['missing_samples']} samples filled with zeros")
    if bridge_info:
        log(f"  bridging TTL line {bridge_ttl}: {bridge_info['n_edges']} edges, {len(bridges)} windows, "
            f"{bridge_info['blanked_samples'] / fs:.2f} s")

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
                    raise EphysError(f'{paths[j]}: timestamps differ from CH{channels[0]} in records {r0}-{r1}')
                d = chunk['d']
                for k in range(r1 - r0):
                    a = rel[k]
                    b = min(a + SAMPLES_PER_RECORD, s1 - s0)
                    block[a:b, j] = d[k, :b - a]
            if s0 > written:  # a gap before this chunk
                f.write(np.zeros((s0 - written, n_ch), dtype='<i2').tobytes())
            f.write(block.tobytes())
            written = s1
    if written != n_out or os.path.getsize(tmp) != n_out * n_ch * 2:
        raise EphysError(f'wrote {written} samples, expected {n_out}; leaving {tmp} for inspection')
    if bridges:
        out = np.memmap(tmp, dtype='<i2', mode='r+').reshape(-1, n_ch)
        for lo, hi in bridges:
            out[lo:hi] = bridge_rows(out, lo, hi)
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
        'blanked': bridge_info,
        'converter': 'eye_tracking_system_tools.ephys.oe_binary',
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    write_json(os.path.splitext(out_path)[0] + '.json', meta)
    if verify:
        verify_output(out_path, maps, channels, offsets[:keep], n_out, verify, bridges, log=log)
    return meta


def verify_output(out_path, maps, channels, offsets, n_out, n_checks, bridges=(), seed=0, log=print) -> None:
    """Random 1024-sample windows of the output must equal the .continuous files (outside bridged
    stretches; those must be straight bridges)."""
    out = np.memmap(out_path, dtype='<i2', mode='r').reshape(-1, len(maps))
    for lo, hi in bridges:
        if not np.array_equal(out[lo:hi], bridge_rows(out, lo, hi)):
            raise EphysError(f'bridged window {lo}-{hi} is not a straight bridge')
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(n_checks):
        r = int(rng.integers(len(offsets)))
        j = int(rng.integers(len(maps)))
        a = int(offsets[r])
        b = min(a + SAMPLES_PER_RECORD, n_out)
        if b <= a:
            continue
        want = maps[j]['d'][r][:b - a].astype('<i2')
        keep = np.ones(b - a, bool)
        for lo, hi in bridges:
            if hi > a and lo < b:
                keep[max(lo, a) - a:min(hi, b) - a] = False
        if not np.array_equal(out[a:b, j][keep], want[keep]):
            bad += 1
            log(f'  MISMATCH record {r} CH{channels[j]}')
    log(f'verify: {n_checks - bad}/{n_checks} random record windows identical to the source')
    if bad:
        raise EphysError(f'{bad} windows differ from the source')
