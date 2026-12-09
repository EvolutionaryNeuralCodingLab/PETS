"""One Kilosort sort and one Phy curation per day, with results split back into exact per-block files.

Three steps (subcommands):

  join     Join per-block binaries (made by oe_to_kilosort_bin.py) end to end into one day binary.
           Between blocks, a short junction (default 100 ms) holds a straight line from the last
           sample of one block to the first of the next, so the high-pass filter sees no step.
           Writes, in --out-dir:
             day.bin, day.json             the binary and its description (read by run_kilosort4.py)
             day_manifest.json             one row per block: where it sits in the day binary
                                           (day_start, day_end), its own first_timestamp (its OE
                                           clock), its Record Node path and per-block binary
             artifact_intervals.tsv        each block's artifact stretches moved to day samples,
                                           plus every junction
           Check: day.bin equals each block binary at the mapped place, byte for byte.

  columns  After Kilosort ran on day.bin: writes spikes_in_artifact.npy and extra columns for Phy
           into the results folder (cluster_artifact_pct.tsv, cluster_n_<block>.tsv). Phy shows
           every cluster_<name>.tsv as a column. Kilosort's own files are not touched.

  split    After curation in Phy: for each block, writes <Record Node>/spikeSorting/day_units_<tag>/
             spike_times.npy       int64, samples in the block's own binary (ch1_32.bin)
             spike_times_oe.npy    int64, Open Ephys samples (the block's TTL clock)
             spike_clusters.npy    the day's unit ids (same id = same unit in every block)
             amplitudes.npy, spikes_in_artifact.npy
             cluster_group.tsv     the day's labels (Phy's cluster_group.tsv)
             units_in_block.tsv    unit id, label, spikes in this block
             README.txt
           Spikes inside a junction are dropped (counted in the README). An existing folder is
           never overwritten; re-curations go to a new tag. Checks: spike counts add up, and the
           raw signal at each block position equals the day binary at the day position.

    python -m eye_tracking_system_tools.preprocessing.batch day_sort join --out-dir DAY <block_work_dir> [<block_work_dir> ...]
    python -m eye_tracking_system_tools.preprocessing.batch day_sort columns --day-dir DAY --results DAY/kilosort
    python -m eye_tracking_system_tools.preprocessing.batch day_sort publish --day-dir DAY --dest <lab drive>/<animal>/<date>/spikeSorting_day
    python -m eye_tracking_system_tools.preprocessing.batch day_sort split --day-dir DAY --results DAY/kilosort [--tag 2026-12-07] [--dest-root DIR]

A block work dir holds ch1_32_ledblank.bin (+ .json) and kilosort_fix1/artifact_intervals.tsv,
as written by ks_pipeline.py.
"""
import argparse
import csv
import datetime
import json
import os
import re
import sys

import numpy as np

CHUNK = 1 << 22  # samples per copy chunk (4M x 32 ch x 2 B = 256 MB)


def day_bin_path(day_dir, manifest):
    p = os.path.join(day_dir, 'day.bin')
    return p if os.path.exists(p) else manifest['day_bin']


def block_bin_path(r):
    """The block's ch1_32.bin in its Record Node (identical copy), else the work-area binary."""
    p = os.path.join(r['record_node'], 'spikeSorting', 'ch1_32.bin')
    return p if os.path.exists(p) else r['block_bin']


def load_json(p):
    with open(p) as f:
        return json.load(f)


def bridge(a, b, n):
    """n samples on a straight line strictly between rows a and b (per channel)."""
    w = np.arange(1, n + 1) / (n + 1)
    return np.rint(a[None, :].astype(np.float64) + (b - a)[None, :].astype(np.float64) * w[:, None]).astype('<i2')


def read_intervals(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter='\t'))


# --------------------------------------------------------------------------------------- join
def cmd_join(args):
    out = args.out_dir
    day_bin = os.path.join(out, 'day.bin')
    if os.path.exists(day_bin) or os.path.exists(day_bin + '.partial'):
        sys.exit(f'{day_bin} exists; not overwriting')
    os.makedirs(out, exist_ok=True)
    blocks = []
    for wd in args.block_dirs:
        wd = wd.rstrip('/')
        bp = os.path.join(wd, args.bin_name)
        meta = load_json(os.path.splitext(bp)[0] + '.json')
        blocks.append(dict(block=os.path.basename(wd), work_dir=os.path.abspath(wd), bin=os.path.abspath(bp),
                           meta=meta))
    n_ch = {b['meta']['n_channels'] for b in blocks}
    fs = {b['meta']['sample_rate_hz'] for b in blocks}
    uv = {b['meta']['microvolts_per_bit'] for b in blocks}
    if len(n_ch) != 1 or len(fs) != 1 or len(uv) != 1:
        sys.exit(f'blocks disagree: channels {n_ch}, rates {fs}, uV/bit {uv}')
    n_ch, fs, uv = n_ch.pop(), fs.pop(), uv.pop()
    pad = int(round(args.junction_ms * fs / 1000))

    rows, junctions, pos = [], [], 0
    tmp = day_bin + '.partial'
    with open(tmp, 'wb') as f:
        prev_last = None
        for i, b in enumerate(blocks):
            x = np.memmap(b['bin'], dtype='<i2', mode='r').reshape(-1, n_ch)
            if len(x) != b['meta']['n_samples']:
                sys.exit(f"{b['bin']}: {len(x)} samples, json says {b['meta']['n_samples']}")
            if prev_last is not None:
                f.write(bridge(prev_last, np.array(x[0]), pad).tobytes())
                junctions.append((pos, pos + pad, blocks[i - 1]['block'], b['block']))
                pos += pad
            start = pos
            for s in range(0, len(x), CHUNK):
                f.write(np.ascontiguousarray(x[s:s + CHUNK]).tobytes())
            pos += len(x)
            prev_last = np.array(x[-1])
            rows.append(dict(block=b['block'], day_start=start, day_end=pos, n_samples=len(x),
                             first_timestamp=b['meta']['first_timestamp'],
                             record_node=b['meta']['source_dir'], block_bin=b['bin'],
                             block_work_dir=b['work_dir'], led_bridged=b['meta'].get('blanked')))
            print(f"  {b['block']}: day samples {start}-{pos} ({len(x) / fs / 60:.1f} min)", flush=True)
    if os.path.getsize(tmp) != pos * n_ch * 2:
        sys.exit('day.bin has the wrong size')
    os.rename(tmp, day_bin)

    for r in rows:
        r.pop('led_bridged', None)
    manifest = dict(created=datetime.datetime.now().isoformat(timespec='seconds'),
                    day_bin=os.path.abspath(day_bin), n_channels=n_ch, sample_rate_hz=fs,
                    microvolts_per_bit=uv, n_samples=pos, junction_samples=pad,
                    junction='straight line from the last sample of one block to the first of the next',
                    blocks=rows,
                    junctions=[dict(day_start=a, day_end=e, after=p, before=n) for a, e, p, n in junctions],
                    rule='block sample = day sample - day_start; OE sample = block sample + first_timestamp')
    with open(os.path.join(out, 'day_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(out, 'day.json'), 'w') as f:
        json.dump(dict(n_channels=n_ch, sample_rate_hz=fs, microvolts_per_bit=uv, n_samples=pos,
                       dtype='int16 little-endian, interleaved (sample-major)',
                       note='day binary; see day_manifest.json'), f, indent=2)

    # artifact stretches in day samples
    with open(os.path.join(out, 'artifact_intervals.tsv'), 'w') as f:
        f.write('kind\tblock\tstart_sample\tend_sample\tstart_block_sample\tend_block_sample\t'
                'start_oe_sample\tend_oe_sample\n')
        for r, b in zip(rows, blocks):
            p = os.path.join(b['work_dir'], args.results_name, 'artifact_intervals.tsv')
            if not os.path.exists(p):
                print(f'  note: no artifact table for {r["block"]} ({p})')
                continue
            for a in read_intervals(p):
                s, e = int(a['start_sample']), int(a['end_sample'])
                f.write(f"{a['kind']}\t{r['block']}\t{s + r['day_start']}\t{e + r['day_start']}\t{s}\t{e}\t"
                        f"{s + r['first_timestamp']}\t{e + r['first_timestamp']}\n")
        for a, e, p, n in junctions:
            f.write(f'junction\t{p}|{n}\t{a}\t{e}\t\t\t\t\n')

    with open(os.path.join(out, 'README.txt'), 'w') as f:
        f.write(f"""Day sort: {', '.join(r['block'] for r in rows)} sorted together ({datetime.date.today().isoformat()}).

day.bin            the blocks' ch1_32.bin files (LED edges already bridged) joined end to end, in this order;
                   between blocks a {args.junction_ms:g} ms junction holds a straight line (no step for the filter).
day_manifest.json  where each block sits in day.bin (day_start, day_end), its own first_timestamp (OE clock)
                   and its Record Node. block sample = day sample - day_start; OE sample = block sample + first_timestamp.
artifact_intervals.tsv  every block's LED and whole-probe jolt stretches in day samples, plus the junctions.
kilosort/          Kilosort 4.1.0 on day.bin, same settings as the per-block sorts (run_settings.json).
                   Extra Phy columns: artifact_pct, n_b0XX (spikes per block). spikes_in_artifact.npy per spike.

Curate kilosort/ in Phy (phy template-gui params.py). Then
  python -m eye_tracking_system_tools.preprocessing.batch day_sort split --day-dir <this folder> --results <this folder>/kilosort --tag <date>
writes each block's units (same unit ids in every block, spike times in block samples and OE samples)
to <Record Node>/spikeSorting/day_units_<date>/. Made by PETS preprocessing/batch/day_sort.py.
""")
    verify_join(manifest, n_ch, args.verify)


def verify_join(manifest, n_ch, n_checks, seed=0):
    day = np.memmap(manifest['day_bin'], dtype='<i2', mode='r').reshape(-1, n_ch)
    rng = np.random.default_rng(seed)
    for r in manifest['blocks']:
        x = np.memmap(r['block_bin'], dtype='<i2', mode='r').reshape(-1, n_ch)
        starts = [0, len(x) - 1024] + list(rng.integers(0, len(x) - 1024, n_checks))
        for s in starts:
            s = int(s)
            if not np.array_equal(day[r['day_start'] + s:r['day_start'] + s + 1024], x[s:s + 1024]):
                sys.exit(f"MISMATCH {r['block']} at block sample {s}")
    for j in manifest['junctions']:
        a, e = j['day_start'], j['day_end']
        if not np.array_equal(day[a:e], bridge(np.array(day[a - 1]), np.array(day[e]), e - a)):
            sys.exit(f'junction {a}-{e} is not a straight bridge')
    print(f"verify: day.bin equals every block binary at {n_checks + 2} places per block; "
          f"{len(manifest['junctions'])} junctions are straight bridges")


# ------------------------------------------------------------------------------------ helpers
def load_sort(results):
    st = np.load(os.path.join(results, 'spike_times.npy')).astype(np.int64).ravel()
    sc = np.load(os.path.join(results, 'spike_clusters.npy')).astype(np.int64).ravel()
    return st, sc


def block_of(st, manifest):
    """Index of the block holding each spike, or -1 (junction / outside)."""
    starts = np.array([r['day_start'] for r in manifest['blocks']])
    ends = np.array([r['day_end'] for r in manifest['blocks']])
    k = np.searchsorted(starts, st, side='right') - 1
    ok = (k >= 0) & (st < ends[np.clip(k, 0, None)])
    return np.where(ok, k, -1)


def in_intervals(st, intervals):
    order = np.argsort(st, kind='stable')
    s = st[order]
    inside = np.zeros(len(st), bool)
    for a in intervals:
        i0, i1 = np.searchsorted(s, [int(a['start_sample']), int(a['end_sample'])])
        inside[order[i0:i1]] = True
    return inside


def labels(results):
    for name in ('cluster_group.tsv', 'cluster_KSLabel.tsv'):
        p = os.path.join(results, name)
        if os.path.exists(p):
            rows = list(csv.reader(open(p), delimiter='\t'))[1:]
            return {int(r[0]): r[1] for r in rows if len(r) > 1}, name
    return {}, None


# ------------------------------------------------------------------------------------ columns
def cmd_columns(args):
    manifest = load_json(os.path.join(args.day_dir, 'day_manifest.json'))
    st, sc = load_sort(args.results)
    intervals = read_intervals(os.path.join(args.day_dir, 'artifact_intervals.tsv'))
    inside = in_intervals(st, intervals)
    np.save(os.path.join(args.results, 'spikes_in_artifact.npy'), inside)
    k = block_of(st, manifest)
    ids = np.unique(sc)
    with open(os.path.join(args.results, 'cluster_artifact_pct.tsv'), 'w') as f:
        f.write('cluster_id\tartifact_pct\n')
        for c in ids:
            m = sc == c
            f.write(f'{c}\t{100 * inside[m].mean():.1f}\n')
    for i, r in enumerate(manifest['blocks']):
        name = 'n_' + r['block'].replace('block_', 'b')
        with open(os.path.join(args.results, f'cluster_{name}.tsv'), 'w') as f:
            f.write(f'cluster_id\t{name}\n')
            for c in ids:
                f.write(f'{c}\t{int(((sc == c) & (k == i)).sum())}\n')
    print(f'{len(ids)} units; {inside.sum()} of {len(st)} spikes in artifact stretches; '
          f'columns: artifact_pct, ' + ', '.join('n_' + r['block'].replace('block_', 'b') for r in manifest['blocks']))


# ------------------------------------------------------------------------------------ publish
def cmd_publish(args):
    """Copy the day folder (day.bin, json files, artifact table, kilosort/) to its final place."""
    import shutil
    src, dest = args.day_dir.rstrip('/'), args.dest.rstrip('/')
    tmp = dest + '.partial'
    if os.path.exists(dest) or os.path.exists(tmp):
        sys.exit(f'{dest} (or .partial) exists; not touching it')
    os.makedirs(os.path.join(tmp, 'kilosort'))
    pairs = []
    for name in ('day.bin', 'day.json', 'day_manifest.json', 'artifact_intervals.tsv', 'README.txt'):
        if os.path.exists(os.path.join(src, name)):
            pairs.append((os.path.join(src, name), os.path.join(tmp, name)))
    ks = os.path.join(src, 'kilosort')
    pairs += [(os.path.join(ks, n), os.path.join(tmp, 'kilosort', n)) for n in sorted(os.listdir(ks))
              if os.path.isfile(os.path.join(ks, n))]
    for a, b in pairs:
        shutil.copyfile(a, b)
        if os.path.basename(a) != 'params.py' and os.path.getsize(a) != os.path.getsize(b):
            sys.exit(f'size mismatch: {b}')
    p = os.path.join(tmp, 'kilosort', 'params.py')
    t = open(p).read()
    t2 = re.sub(r"^dat_path\s*=.*$", "dat_path = ['../day.bin']", t, flags=re.M)
    if t2 == t:
        sys.exit('params.py has no dat_path line')
    open(p, 'w').write(t2)
    os.rename(tmp, dest)
    print(f'copied {len(pairs)} files to {dest}')


# -------------------------------------------------------------------------------------- split
def cmd_split(args):
    manifest = load_json(os.path.join(args.day_dir, 'day_manifest.json'))
    n_ch = manifest['n_channels']
    st, sc = load_sort(args.results)
    amp = np.load(os.path.join(args.results, 'amplitudes.npy')).ravel()
    intervals = read_intervals(os.path.join(args.day_dir, 'artifact_intervals.tsv'))
    inside = in_intervals(st, [a for a in intervals if a['kind'] != 'junction'])
    lab, lab_file = labels(args.results)
    tag = args.tag or datetime.date.today().isoformat()
    k = block_of(st, manifest)
    n_junction = int((k == -1).sum())

    dests = []
    for r in manifest['blocks']:
        root = os.path.join(args.dest_root, r['block']) if args.dest_root else os.path.join(r['record_node'], 'spikeSorting')
        d = os.path.join(root, f'day_units_{tag}')
        if os.path.exists(d) or os.path.exists(d + '.partial'):
            sys.exit(f'{d} exists; use another --tag')
        dests.append(d)

    day = np.memmap(day_bin_path(args.day_dir, manifest), dtype='<i2', mode='r').reshape(-1, n_ch)
    rng = np.random.default_rng(0)
    total = 0
    for i, (r, d) in enumerate(zip(manifest['blocks'], dests)):
        m = k == i
        bst = st[m] - r['day_start']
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
        # the block's own binary must hold the same signal as the day binary at every mapped spike
        x = np.memmap(block_bin_path(r), dtype='<i2', mode='r').reshape(-1, n_ch)
        pick = rng.choice(len(bst), size=min(args.verify, len(bst)), replace=False) if len(bst) else []
        for j in pick:
            s = int(bst[j])
            if not np.array_equal(x[max(0, s - 20):s + 20], day[max(0, s - 20) + r['day_start']:s + 20 + r['day_start']]):
                sys.exit(f"MISMATCH {r['block']} spike at block sample {s}")
        with open(os.path.join(tmp, 'README.txt'), 'w') as f:
            f.write(f"""Units of {r['block']} from the day sort ({tag}).

Sorted once for the whole day: {os.path.abspath(args.day_dir)} (day.bin, kilosort/)
(block table: day_manifest.json there; this block = day samples {r['day_start']}-{r['day_end']}).
Labels from the curated day sort ({lab_file}). The same cluster_id is the same unit in every block.

spike_times.npy     samples in this block's binary (ch1_32.bin in ../)
spike_times_oe.npy  Open Ephys samples = spike_times + {r['first_timestamp']} (this block's TTL clock)
spike_clusters.npy  unit id per spike;  amplitudes.npy  Kilosort amplitude per spike
spikes_in_artifact.npy  True inside an LED or whole-probe jolt stretch (drop or flag in analysis)
units_in_block.tsv  units present here, with their label and spike counts

{len(bst)} spikes in this block. Checked: the raw signal at {len(pick)} random spike positions is
identical in this block's binary and in the day binary.
Made by PETS preprocessing/batch/day_sort.py split, {datetime.datetime.now():%Y-%m-%d %H:%M}.
""")
        os.rename(tmp, d)
        total += len(bst)
        print(f"  {r['block']}: {len(bst)} spikes, {len(ids)} units -> {d}", flush=True)
    if total + n_junction != len(st):
        sys.exit(f'spike count mismatch: {total} + {n_junction} != {len(st)}')
    print(f'split done: {total} spikes in blocks + {n_junction} in junctions = {len(st)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    j = sub.add_parser('join')
    j.add_argument('block_dirs', nargs='+')
    j.add_argument('--out-dir', required=True)
    j.add_argument('--bin-name', default='ch1_32_ledblank.bin')
    j.add_argument('--results-name', default='kilosort_fix1', help='per-block folder holding artifact_intervals.tsv')
    j.add_argument('--junction-ms', type=float, default=100.0)
    j.add_argument('--verify', type=int, default=200)
    c = sub.add_parser('columns')
    c.add_argument('--day-dir', required=True)
    c.add_argument('--results', required=True)
    s = sub.add_parser('split')
    s.add_argument('--day-dir', required=True)
    s.add_argument('--results', required=True)
    s.add_argument('--tag', default=None)
    s.add_argument('--dest-root', default=None, help='write here (one folder per block) instead of the Record Nodes')
    s.add_argument('--verify', type=int, default=300)
    pb = sub.add_parser('publish')
    pb.add_argument('--day-dir', required=True)
    pb.add_argument('--dest', required=True)
    args = ap.parse_args()
    {'join': cmd_join, 'columns': cmd_columns, 'split': cmd_split, 'publish': cmd_publish}[args.cmd](args)


if __name__ == '__main__':
    main()
