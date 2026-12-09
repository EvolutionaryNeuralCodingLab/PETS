"""Spike-sort Open Ephys blocks end to end on the compute server ("fix1" recipe, PV_210 day 3).

Per Record Node folder:
1. oe_to_kilosort_bin.py  -> <work>/<block>/ch1_32_ledblank.bin (+ .json), LED TTL edges bridged
2. run_kilosort4.py       -> <work>/<block>/kilosort_fix1 (GUI backup settings + 3 changes)
3. mark_artifacts.py      -> artifact_intervals.tsv, spikes_in_artifact.npy, artifact_by_unit.tsv
4. README.txt describing what was done, with this block's numbers
5. copy to "<Record Node>/spikeSorting/":  ch1_32.bin, ch1_32.json, README.txt, kilosort/
   (params.py there points to ../ch1_32.bin, so Phy opens it in place). Written to
   spikeSorting.partial first and renamed when complete; an existing spikeSorting is never touched.

Steps already done in <work> are reused. Work happens on local disk (fast); only step 5 writes to
the lab drive.

    python -m eye_tracking_system_tools.preprocessing.batch ks_pipeline --work /media/E/NimrodL/ks/PV_210 --probe tools/Flex_Linear_new.prb \
        "<.../block_012/.../Record Node 106>" "<.../block_013/.../Record Node 106>" ...
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KS_CHANGES = {'min_template_size': 10, 'nt': 61, 'artifact_threshold': 3600}
TTL_LINE = 1          # LED_driver on PV_210
TTL_MS = (-1.0, 5.0)  # bridged / marked window around each edge


def run(cmd, log):
    print('  $', ' '.join(cmd), flush=True)
    with open(log, 'a') as f:
        f.write(f'\n$ {" ".join(cmd)}\n')
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f'failed ({r.returncode}); see {log}')


def block_name(rec_dir):
    m = re.search(r'(block_\d+)', rec_dir)
    return m.group(1) if m else os.path.basename(os.path.dirname(os.path.dirname(rec_dir)))


def summary(res):
    import csv
    sc = np.load(os.path.join(res, 'spike_clusters.npy'))
    lab = {int(r[0]): r[1] for r in list(csv.reader(open(os.path.join(res, 'cluster_KSLabel.tsv')), delimiter='\t'))[1:]}
    art = np.load(os.path.join(res, 'spikes_in_artifact.npy'))
    return {'units': int(len(np.unique(sc))), 'good': sum(v == 'good' for v in lab.values()),
            'spikes': int(len(sc)), 'spikes_in_artifact': int(art.sum())}


def readme(block, rec_dir, meta, res, s, art_counts):
    b = meta.get('blanked') or {}
    return f"""Spike sorting of {block} (Kilosort 4.1.0), {datetime.date.today().isoformat()}

Source: {rec_dir}
Made with PETS preprocessing/batch/ks_pipeline.py on the compute server (RTX 4090).

1. Binary (ch1_32.bin): raw int16 ADC counts from 104_RhythmData_CH1..CH32.continuous,
   little-endian, interleaved, CH1..CH32 order (same format as the old MATLAB ch1_32.bin).
   {meta['microvolts_per_bit']} uV per count, {meta['sample_rate_hz']:.0f} Hz, {meta['n_samples']} samples ({meta['n_samples'] / meta['sample_rate_hz'] / 60:.1f} min).
   Bin sample i = Open Ephys sample {meta['first_timestamp']} + i (first_timestamp in ch1_32.json).
   Dropped records: {len(meta['dropped_records'])}; gaps zero-filled: {len(meta['gaps_zero_filled'])}.
   LED driver artifact: around every edge of TTL line {b.get('ttl_line_1based')} ({b.get('n_edges')} edges), from
   {b.get('ms_around_edge', [None, None])[0]} to +{b.get('ms_around_edge', [None, None])[1]} ms, all channels were replaced by a straight line between
   the samples just before and after ({b.get('blanked_samples', 0) / meta['sample_rate_hz']:.2f} s in all; list in ch1_32.json).
   The LED pulse gives a ~410 uV jolt on 8-15 channels; left in, it split the strongest units
   (block_012 test, 2026-12-06). The raw .continuous files are unchanged.

2. Kilosort 4.1.0, probe Flex_Linear_new.prb (32 sites, one column, 25 um apart; index 0 = CH1).
   Settings: the Kilosort GUI backup of 2025-12-28 (Th_universal 6, Th_learned 7, nblocks 1,
   highpass 300 Hz, ...) with three changes:
     min_template_size 2 -> 10 um  (2 um made every template single-channel at 25 um spacing)
     nt 41 -> 61 samples (3 ms; room for wider reptile spikes)
     artifact_threshold inf -> 3600 counts (~700 uV): 3 s batches holding a whole-probe
       movement-like jolt are zeroed by Kilosort. Their drift estimate reads about -676 um;
       that is harmless (the batch is empty), but it inflates "mean abs. drift".
   Full list: kilosort/run_settings.json.

3. Artifact marking (nothing in Kilosort's output was changed):
   kilosort/artifact_intervals.tsv - every LED edge window (ttl{TTL_LINE}) and every whole-probe jolt
     (>= 12 channels above 8x their own noise at once, after 300 Hz high-pass; padded 5 ms)
     in bin samples, Open Ephys samples and seconds. {art_counts}
   kilosort/spikes_in_artifact.npy - True for each spike inside a stretch (order of spike_times.npy)
   kilosort/artifact_by_unit.tsv   - per unit, spikes inside stretches
   Drop or flag these spikes in analysis.

Result: {s['units']} units, {s['good']} labelled good by Kilosort, {s['spikes']} spikes,
{s['spikes_in_artifact']} of them inside artifact stretches. Not curated yet (open kilosort/ in Phy).
"""


def copy_out(work_block, res, rec_dir, text):
    dest = os.path.join(rec_dir, 'spikeSorting')
    tmp = dest + '.partial'
    if os.path.exists(dest) or os.path.exists(tmp):
        sys.exit(f'{dest} (or .partial) already exists; not touching it')
    os.makedirs(os.path.join(tmp, 'kilosort'))
    shutil.copyfile(os.path.join(work_block, 'ch1_32_ledblank.bin'), os.path.join(tmp, 'ch1_32.bin'))
    shutil.copyfile(os.path.join(work_block, 'ch1_32_ledblank.json'), os.path.join(tmp, 'ch1_32.json'))
    for name in sorted(os.listdir(res)):
        src = os.path.join(res, name)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(tmp, 'kilosort', name))
    p = os.path.join(tmp, 'kilosort', 'params.py')
    s = open(p).read()
    s2 = re.sub(r"^dat_path\s*=.*$", "dat_path = ['../ch1_32.bin']", s, flags=re.M)
    if s2 == s:
        sys.exit('params.py has no dat_path line')
    open(p, 'w').write(s2)
    open(os.path.join(tmp, 'README.txt'), 'w').write(text)
    # check sizes before making it final
    for a, b in [(os.path.join(work_block, 'ch1_32_ledblank.bin'), os.path.join(tmp, 'ch1_32.bin'))] + \
            [(os.path.join(res, n), os.path.join(tmp, 'kilosort', n)) for n in os.listdir(res)
             if os.path.isfile(os.path.join(res, n)) and n != 'params.py']:
        if os.path.getsize(a) != os.path.getsize(b):
            sys.exit(f'size mismatch after copy: {b}')
    os.rename(tmp, dest)
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('record_nodes', nargs='+')
    ap.add_argument('--work', required=True)
    ap.add_argument('--probe', required=True)
    ap.add_argument('--no-copy', action='store_true', help='stop before writing to the lab drive')
    args = ap.parse_args()
    py = sys.executable
    t_all = time.time()
    for i, rec in enumerate(args.record_nodes, 1):
        rec = rec.rstrip('/')
        block = block_name(rec)
        wb = os.path.join(args.work, block)
        os.makedirs(wb, exist_ok=True)
        log = os.path.join(wb, 'pipeline.log')
        bin_path = os.path.join(wb, 'ch1_32_ledblank.bin')
        res = os.path.join(wb, 'kilosort_fix1')
        t0 = time.time()
        print(f'[{i}/{len(args.record_nodes)}] {block}  {datetime.datetime.now():%H:%M}', flush=True)
        if not os.path.exists(bin_path):
            run([py, '-I', os.path.join(HERE, 'oe_to_kilosort_bin.py'), rec, bin_path, '--verify', '300',
                 '--blank-ttl', str(TTL_LINE), '--blank-ms', *map(str, TTL_MS)], log)
        if not os.path.exists(os.path.join(res, 'spike_times.npy')):
            sets = sum([['--set', f'{k}={v}'] for k, v in KS_CHANGES.items()], [])
            run([py, '-I', os.path.join(HERE, 'run_kilosort4.py'), bin_path, args.probe, res, *sets], log)
        if not os.path.exists(os.path.join(res, 'artifact_intervals.tsv')):
            run([py, '-I', os.path.join(HERE, 'mark_artifacts.py'), bin_path, res, '--recording-dir', rec,
                 '--ttl-line', str(TTL_LINE), '--ttl-ms', *map(str, TTL_MS)], log)
        meta = json.load(open(os.path.splitext(bin_path)[0] + '.json'))
        s = summary(res)
        kinds = {}
        for line in open(os.path.join(res, 'artifact_intervals.tsv')).read().splitlines()[1:]:
            k = line.split('\t')[0]
            kinds[k] = kinds.get(k, 0) + 1
        text = readme(block, rec, meta, res, s, ', '.join(f'{v} {k}' for k, v in sorted(kinds.items())) + ' stretches.')
        open(os.path.join(wb, 'README.txt'), 'w').write(text)
        print(f'  {s["units"]} units, {s["good"]} good, {s["spikes_in_artifact"]}/{s["spikes"]} spikes in artifacts', flush=True)
        if not args.no_copy:
            dest = copy_out(wb, res, rec, text)
            print(f'  copied to {dest}', flush=True)
        print(f'  {block} done in {(time.time() - t0) / 60:.1f} min (total {(time.time() - t_all) / 60:.1f} min)', flush=True)
    print('all done')


if __name__ == '__main__':
    main()
