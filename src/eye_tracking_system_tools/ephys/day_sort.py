"""One Kilosort sort and one Phy curation per day, with the results split back into exact per-block files.

join     the blocks' binaries end to end into ``day.bin``. Between blocks a short junction (default
         100 ms) holds a straight line from the last sample of one block to the first of the next, so
         the high-pass filter sees no step. Writes ``day.json``, ``day_manifest.json`` (where each
         block sits: day_start, day_end; its own first_timestamp; its Record Node) and
         ``artifact_intervals.tsv`` (every block's stretches in day samples, plus the junctions).
         Checked: day.bin equals each block binary at the mapped place, byte for byte.
columns  after Kilosort: ``spikes_in_artifact.npy`` and extra Phy columns (``cluster_artifact_pct.tsv``,
         ``cluster_n_bNNN.tsv``) in the results folder. Kilosort's own files are not touched.
split    after curation in Phy: for each block, ``<Record Node>/spikeSorting/day_units_<tag>/`` with
         spike times in block samples and in OE samples, the day's unit ids and labels. Spikes inside
         a junction are dropped (counted). Checked: counts add up, and the raw signal at random spike
         positions is identical in the block binary and the day binary.

Rule: block sample = day sample - day_start; OE sample = block sample + first_timestamp.

A block folder for ``join`` holds ``ch1_32.bin`` + ``ch1_32.json`` (from ``oe_binary.convert``) and
``artifact_intervals.tsv`` (from ``artifacts``) beside them.
"""
from __future__ import annotations

import csv
import datetime
import os

import numpy as np

from ._common import EphysError, bridge_between, read_json, refuse_existing, write_json
from .artifacts import read_intervals, spikes_inside

CHUNK = 1 << 22  # samples per copy chunk
BIN_NAME = 'ch1_32.bin'
ARTIFACTS_NAME = 'artifact_intervals.tsv'


def block_name(r):
    return r['block']


def short(block):
    return 'n_' + block.replace('block_', 'b')


def day_bin_path(day_dir, manifest):
    p = os.path.join(day_dir, 'day.bin')
    return p if os.path.exists(p) else manifest['day_bin']


def block_bin_path(r):
    """The block binary in its Record Node's spikeSorting folder if it is there, else where it was joined from."""
    p = os.path.join(r['record_node'], 'spikeSorting', BIN_NAME)
    return p if os.path.exists(p) else r['block_bin']


# --------------------------------------------------------------------------------------- join
def join(block_dirs, out_dir, junction_ms=100.0, verify=200, bin_name=BIN_NAME, log=print) -> dict:
    day_bin = os.path.join(out_dir, 'day.bin')
    refuse_existing(day_bin)
    blocks = []
    for wd in block_dirs:
        wd = os.path.abspath(wd.rstrip('/'))
        bp = os.path.join(wd, bin_name)
        meta = read_json(os.path.splitext(bp)[0] + '.json')
        blocks.append(dict(block=os.path.basename(wd), dir=wd, bin=bp, meta=meta))
    if not blocks:
        raise EphysError('no blocks to join')
    for key in ('n_channels', 'sample_rate_hz', 'microvolts_per_bit'):
        vals = {b['meta'][key] for b in blocks}
        if len(vals) != 1:
            raise EphysError(f'blocks disagree on {key}: {vals}')
    n_ch = blocks[0]['meta']['n_channels']
    fs = blocks[0]['meta']['sample_rate_hz']
    uv = blocks[0]['meta']['microvolts_per_bit']
    pad = int(round(junction_ms * fs / 1000))
    os.makedirs(out_dir, exist_ok=True)

    rows, junctions, pos, prev_last = [], [], 0, None
    tmp = day_bin + '.partial'
    with open(tmp, 'wb') as f:
        for i, b in enumerate(blocks):
            x = np.memmap(b['bin'], dtype='<i2', mode='r').reshape(-1, n_ch)
            if len(x) != b['meta']['n_samples']:
                raise EphysError(f"{b['bin']}: {len(x)} samples, json says {b['meta']['n_samples']}")
            if prev_last is not None:
                f.write(bridge_between(prev_last, x[0], pad).tobytes())
                junctions.append(dict(day_start=pos, day_end=pos + pad, after=blocks[i - 1]['block'], before=b['block']))
                pos += pad
            start = pos
            for s in range(0, len(x), CHUNK):
                f.write(np.ascontiguousarray(x[s:s + CHUNK]).tobytes())
            pos += len(x)
            prev_last = np.array(x[-1])
            rows.append(dict(block=b['block'], day_start=start, day_end=pos, n_samples=len(x),
                             first_timestamp=b['meta']['first_timestamp'], record_node=b['meta']['source_dir'],
                             block_bin=b['bin'], block_dir=b['dir']))
            log(f"  {b['block']}: day samples {start}-{pos} ({len(x) / fs / 60:.1f} min)")
    if os.path.getsize(tmp) != pos * n_ch * 2:
        raise EphysError('day.bin has the wrong size')
    os.rename(tmp, day_bin)

    manifest = dict(created=datetime.datetime.now().isoformat(timespec='seconds'), day_bin=os.path.abspath(day_bin),
                    n_channels=n_ch, sample_rate_hz=fs, microvolts_per_bit=uv, n_samples=pos,
                    junction_samples=pad,
                    junction='straight line from the last sample of one block to the first of the next',
                    blocks=rows, junctions=junctions,
                    rule='block sample = day sample - day_start; OE sample = block sample + first_timestamp')
    write_json(os.path.join(out_dir, 'day_manifest.json'), manifest)
    write_json(os.path.join(out_dir, 'day.json'),
               dict(n_channels=n_ch, sample_rate_hz=fs, microvolts_per_bit=uv, n_samples=pos,
                    dtype='int16 little-endian, interleaved (sample-major)', note='day binary; see day_manifest.json'))

    with open(os.path.join(out_dir, ARTIFACTS_NAME), 'w') as f:
        f.write('kind\tblock\tstart_sample\tend_sample\tstart_block_sample\tend_block_sample\t'
                'start_oe_sample\tend_oe_sample\n')
        for r in rows:
            p = os.path.join(r['block_dir'], ARTIFACTS_NAME)
            if not os.path.exists(p):
                log(f"  note: no artifact table for {r['block']} ({p})")
                continue
            for a in read_intervals(p):
                s, e = int(a['start_sample']), int(a['end_sample'])
                f.write(f"{a['kind']}\t{r['block']}\t{s + r['day_start']}\t{e + r['day_start']}\t{s}\t{e}\t"
                        f"{s + r['first_timestamp']}\t{e + r['first_timestamp']}\n")
        for j in junctions:
            f.write(f"junction\t{j['after']}|{j['before']}\t{j['day_start']}\t{j['day_end']}\t\t\t\t\n")

    with open(os.path.join(out_dir, 'README.txt'), 'w') as f:
        f.write(README_DAY.format(blocks=', '.join(r['block'] for r in rows), date=datetime.date.today().isoformat(),
                                  junction_ms=junction_ms))
    verify_join(manifest, verify, log=log)
    return manifest


README_DAY = """Day sort: {blocks} sorted together ({date}).

day.bin            the blocks' ch1_32.bin files (LED edges already bridged) joined end to end, in this order;
                   between blocks a {junction_ms:g} ms junction holds a straight line (no step for the filter).
day_manifest.json  where each block sits in day.bin (day_start, day_end), its own first_timestamp (OE clock)
                   and its Record Node. block sample = day sample - day_start; OE sample = block sample + first_timestamp.
artifact_intervals.tsv  every block's LED and whole-probe jolt stretches in day samples, plus the junctions.
kilosort/          Kilosort 4 on day.bin (settings in kilosort/run_settings.json).
                   Extra Phy columns: artifact_pct, n_bNNN (spikes per block); spikes_in_artifact.npy per spike.

Curate kilosort/ in Phy (phy template-gui params.py). Then
  python -m eye_tracking_system_tools.ephys split --day-dir <this folder> --tag <date>
writes each block's units (same unit ids in every block, spike times in block samples and OE samples)
to <Record Node>/spikeSorting/day_units_<date>/. See docs/ephys_spike_sorting.md in PETS.
"""


def verify_join(manifest, n_checks=200, seed=0, log=print):
    n_ch = manifest['n_channels']
    day = np.memmap(manifest['day_bin'], dtype='<i2', mode='r').reshape(-1, n_ch)
    rng = np.random.default_rng(seed)
    for r in manifest['blocks']:
        x = np.memmap(r['block_bin'], dtype='<i2', mode='r').reshape(-1, n_ch)
        w = min(1024, len(x))
        starts = [0, len(x) - w] + list(rng.integers(0, len(x) - w + 1, n_checks))
        for s in starts:
            s = int(s)
            if not np.array_equal(day[r['day_start'] + s:r['day_start'] + s + w], x[s:s + w]):
                raise EphysError(f"MISMATCH {r['block']} at block sample {s}")
    for j in manifest['junctions']:
        a, e = j['day_start'], j['day_end']
        if not np.array_equal(day[a:e], bridge_between(day[a - 1], day[e], e - a)):
            raise EphysError(f'junction {a}-{e} is not a straight bridge')
    log(f"verify: day.bin equals every block binary at {n_checks + 2} places per block; "
        f"{len(manifest['junctions'])} junctions are straight bridges")


# ------------------------------------------------------------------------------------ helpers
def load_sort(results):
    st = np.load(os.path.join(results, 'spike_times.npy')).astype(np.int64).ravel()
    sc = np.load(os.path.join(results, 'spike_clusters.npy')).astype(np.int64).ravel()
    return st, sc


def block_of(st, manifest) -> np.ndarray:
    """Index of the block holding each spike, or -1 (junction or outside)."""
    starts = np.array([r['day_start'] for r in manifest['blocks']])
    ends = np.array([r['day_end'] for r in manifest['blocks']])
    k = np.searchsorted(starts, st, side='right') - 1
    ok = (k >= 0) & (st < ends[np.clip(k, 0, None)])
    return np.where(ok, k, -1)


def labels(results):
    """Unit labels: Phy's cluster_group.tsv if curated, else Kilosort's cluster_KSLabel.tsv."""
    for name in ('cluster_group.tsv', 'cluster_KSLabel.tsv'):
        p = os.path.join(results, name)
        if os.path.exists(p):
            with open(p) as f:
                rows = list(csv.reader(f, delimiter='\t'))[1:]
            return {int(r[0]): r[1] for r in rows if len(r) > 1}, name
    return {}, None


# ------------------------------------------------------------------------------------ columns
def columns(day_dir, results=None, log=print) -> dict:
    results = results or os.path.join(day_dir, 'kilosort')
    manifest = read_json(os.path.join(day_dir, 'day_manifest.json'))
    st, sc = load_sort(results)
    inside = spikes_inside(st, read_intervals(os.path.join(day_dir, ARTIFACTS_NAME)))
    np.save(os.path.join(results, 'spikes_in_artifact.npy'), inside)
    k = block_of(st, manifest)
    ids = np.unique(sc)
    with open(os.path.join(results, 'cluster_artifact_pct.tsv'), 'w') as f:
        f.write('cluster_id\tartifact_pct\n')
        for c in ids:
            f.write(f'{c}\t{100 * inside[sc == c].mean():.1f}\n')
    names = []
    for i, r in enumerate(manifest['blocks']):
        name = short(r['block'])
        names.append(name)
        with open(os.path.join(results, f'cluster_{name}.tsv'), 'w') as f:
            f.write(f'cluster_id\t{name}\n')
            for c in ids:
                f.write(f'{c}\t{int(((sc == c) & (k == i)).sum())}\n')
    log(f"{len(ids)} units; {int(inside.sum())} of {len(st)} spikes in artifact stretches; "
        f"columns: artifact_pct, {', '.join(names)}")
    return {'units': int(len(ids)), 'spikes': int(len(st)), 'in_artifact': int(inside.sum())}


# -------------------------------------------------------------------------------------- split
def split(day_dir, results=None, tag=None, dest_root=None, verify=300, log=print) -> dict:
    results = results or os.path.join(day_dir, 'kilosort')
    manifest = read_json(os.path.join(day_dir, 'day_manifest.json'))
    n_ch = manifest['n_channels']
    st, sc = load_sort(results)
    amp = np.load(os.path.join(results, 'amplitudes.npy')).ravel()
    intervals = [a for a in read_intervals(os.path.join(day_dir, ARTIFACTS_NAME)) if a['kind'] != 'junction']
    inside = spikes_inside(st, intervals)
    lab, lab_file = labels(results)
    tag = tag or datetime.date.today().isoformat()
    k = block_of(st, manifest)
    n_junction = int((k == -1).sum())

    dests = []
    for r in manifest['blocks']:
        root = os.path.join(dest_root, r['block']) if dest_root else os.path.join(r['record_node'], 'spikeSorting')
        d = os.path.join(root, f'day_units_{tag}')
        if os.path.exists(d) or os.path.exists(d + '.partial'):
            raise EphysError(f'{d} exists; use another tag')
        dests.append(d)

    day = np.memmap(day_bin_path(day_dir, manifest), dtype='<i2', mode='r').reshape(-1, n_ch)
    rng = np.random.default_rng(0)
    total, out = 0, {}
    for i, (r, d) in enumerate(zip(manifest['blocks'], dests)):
        m = k == i
        bst = st[m] - r['day_start']
        x = np.memmap(block_bin_path(r), dtype='<i2', mode='r').reshape(-1, n_ch)
        pick = rng.choice(len(bst), size=min(verify, len(bst)), replace=False) if len(bst) else []
        for j in pick:
            s = int(bst[j])
            a, b = max(0, s - 20), min(len(x), s + 20)
            if not np.array_equal(x[a:b], day[a + r['day_start']:b + r['day_start']]):
                raise EphysError(f"MISMATCH {r['block']} spike at block sample {s}")
        tmp = d + '.partial'
        os.makedirs(tmp)
        np.save(os.path.join(tmp, 'spike_times.npy'), bst)
        np.save(os.path.join(tmp, 'spike_times_oe.npy'), bst + r['first_timestamp'])
        np.save(os.path.join(tmp, 'spike_clusters.npy'), sc[m])
        np.save(os.path.join(tmp, 'amplitudes.npy'), amp[m])
        np.save(os.path.join(tmp, 'spikes_in_artifact.npy'), inside[m])
        with open(os.path.join(tmp, 'cluster_group.tsv'), 'w') as f:
            f.write('cluster_id\tgroup\n')
            for c in sorted(lab):
                f.write(f'{c}\t{lab[c]}\n')
        ids, counts = np.unique(sc[m], return_counts=True)
        with open(os.path.join(tmp, 'units_in_block.tsv'), 'w') as f:
            f.write('cluster_id\tgroup\tn_spikes\tn_in_artifact\n')
            for c, n in zip(ids, counts):
                f.write(f'{c}\t{lab.get(int(c), "")}\t{n}\t{int(inside[m][sc[m] == c].sum())}\n')
        with open(os.path.join(tmp, 'README.txt'), 'w') as f:
            f.write(README_SPLIT.format(block=r['block'], tag=tag, day_dir=os.path.abspath(day_dir),
                                        day_start=r['day_start'], day_end=r['day_end'], lab_file=lab_file,
                                        first_ts=r['first_timestamp'], n=len(bst), n_checks=len(pick),
                                        when=f'{datetime.datetime.now():%Y-%m-%d %H:%M}'))
        os.rename(tmp, d)
        total += len(bst)
        out[r['block']] = d
        log(f"  {r['block']}: {len(bst)} spikes, {len(ids)} units -> {d}")
    if total + n_junction != len(st):
        raise EphysError(f'spike count mismatch: {total} + {n_junction} != {len(st)}')
    log(f'split done: {total} spikes in blocks + {n_junction} in junctions = {len(st)}')
    return {'folders': out, 'spikes_in_blocks': total, 'spikes_in_junctions': n_junction}


README_SPLIT = """Units of {block} from the day sort ({tag}).

Sorted once for the whole day: {day_dir} (day.bin, kilosort/)
(block table: day_manifest.json there; this block = day samples {day_start}-{day_end}).
Labels from the day sort ({lab_file}). The same cluster_id is the same unit in every block.

spike_times.npy     samples in this block's binary (ch1_32.bin in ../)
spike_times_oe.npy  Open Ephys samples = spike_times + {first_ts} (this block's TTL clock)
spike_clusters.npy  unit id per spike;  amplitudes.npy  Kilosort amplitude per spike
spikes_in_artifact.npy  True inside an LED or whole-probe jolt stretch (drop or flag in analysis)
units_in_block.tsv  units present here, with their label and spike counts

{n} spikes in this block. Checked: the raw signal at {n_checks} random spike positions is
identical in this block's binary and in the day binary.
Made by eye_tracking_system_tools.ephys.day_sort.split, {when}.
"""
