"""The day driver: every block of one recording day, from Open Ephys files to a published day sort.

For each block (``<lab_root>/<animal>/<date>/block_NNN`` with a Record Node under ``oe_files``):
  1. ``ch1_32.bin`` with the LED edges bridged (``oe_binary.convert``),
  2. ``artifact_intervals.tsv`` beside it (``artifacts``),
  3. optionally its own Kilosort sort (``per_block_sort``),
  4. published to ``<Record Node>/spikeSorting/`` (binary, json, artifact table, README, kilosort/).
Then the day: join -> Kilosort -> Phy columns -> published to ``<lab_root>/<animal>/<date>/spikeSorting_day``.

Work happens in ``<work_root>/<animal>/<date>/`` on the fast disk. Every step whose output is already
there is skipped, so a run that stopped can be started again. Nothing published is overwritten: a
destination that exists is left alone if its binary is identical, and is an error otherwise.
Afterwards ``clean`` checks every published copy and clears the work area.
"""
from __future__ import annotations

import datetime
import glob
import os

from . import artifacts, day_sort, kilosort_run, oe_binary, publish
from ._common import EphysError, md5, parse_channels, read_json
from .probes import probe_path

BIN = 'ch1_32.bin'


def find_blocks(cfg, date, only=None):
    """[(block name, Record Node dir)] for the day, in block order. Blocks without one are reported."""
    day = os.path.join(cfg['lab_root'], cfg['animal'], date)
    if not os.path.isdir(day):
        raise EphysError(f'no such day folder: {day}')
    out = []
    for b in sorted(glob.glob(os.path.join(day, 'block_*'))):
        name = os.path.basename(b)
        if only and name not in only:
            continue
        nodes = sorted(glob.glob(os.path.join(b, cfg['record_node_glob'])))
        if len(nodes) != 1:
            out.append((name, None if not nodes else nodes))
        else:
            out.append((name, nodes[0]))
    return out


def work_dir(cfg, date, *parts):
    return os.path.join(cfg['work_root'], cfg['animal'], date, *parts)


def block_readme(block, meta, n_art, sorted_info, cfg):
    b = meta.get('blanked') or {}
    fs = meta['sample_rate_hz']
    led = (f"LED driver artifact: around every edge of TTL line {b.get('ttl_line_1based')} ({b.get('n_edges')} edges),\n"
           f"   {b.get('ms_around_edge')} ms, all channels were replaced by a straight line between the samples just\n"
           f"   before and after ({b.get('blanked_samples', 0) / fs:.2f} s in all; windows in ch1_32.json).\n"
           f"   The raw .continuous files are unchanged.") if b else 'No TTL line was bridged.'
    ks = (f"kilosort/: this block sorted on its own (preset {cfg['preset']}; kilosort/run_settings.json).\n"
          f"   {sorted_info}") if sorted_info else \
        'This block was sorted with the rest of its day: see ../../../spikeSorting_day (day_units_<tag>/ after the split).'
    return f"""Spike sorting input for {block}, {datetime.date.today().isoformat()}

Source: {meta['source_dir']}
Made with eye_tracking_system_tools.ephys (PETS); see docs/ephys_spike_sorting.md.

ch1_32.bin   raw int16 ADC counts from CH1..CH32 .continuous, little-endian, interleaved, CH1..CH32 order
             (same format as the old MATLAB ch1_32.bin). {meta['microvolts_per_bit']} uV per count, {fs:.0f} Hz,
             {meta['n_samples']} samples ({meta['n_samples'] / fs / 60:.1f} min).
             Bin sample i = Open Ephys sample {meta['first_timestamp']} + i (first_timestamp in ch1_32.json).
             Dropped records: {len(meta['dropped_records'])}; gaps zero-filled: {len(meta['gaps_zero_filled'])}.
             {led}
artifact_intervals.tsv  {n_art} stretches to flag (LED edge windows ttlN; whole-probe jolts), in bin samples,
             Open Ephys samples and seconds. Nothing in any sort is changed by them.
{ks}
"""


def _publish_or_skip(pairs, dest, work_root, dat_path, readme, log):
    if os.path.exists(dest):
        b = os.path.join(dest, BIN)
        src = next((a for a, rel in pairs if rel == BIN), None)
        if src and os.path.exists(b) and os.path.getsize(b) == os.path.getsize(src) and md5(b) == md5(src):
            log(f'  {dest} already published with the same binary; left as it is')
            publish.record(work_root, [(a, os.path.join(dest, rel)) for a, rel in pairs
                                       if os.path.exists(os.path.join(dest, rel))])
            return dest
        raise EphysError(f'{dest} exists and differs from this run; not touching it')
    return publish.publish_tree(pairs, dest, work_root=work_root, dat_path=dat_path, readme=readme, log=log)


def run_block(cfg, date, block, rec_dir, per_block_sort=False, log=print) -> dict:
    wd = work_dir(cfg, date, block)
    os.makedirs(wd, exist_ok=True)
    bp = os.path.join(wd, BIN)
    if os.path.exists(bp) and os.path.exists(os.path.splitext(bp)[0] + '.json'):
        log(f'{block}: binary already made')
        meta = read_json(os.path.splitext(bp)[0] + '.json')
    else:
        meta = oe_binary.convert(rec_dir, bp, channels=parse_channels(cfg['channels']), verify=cfg['verify'],
                                 bridge_ttl=cfg['led_ttl_line'], bridge_ms=tuple(cfg['led_ms']), log=log)
    ap = os.path.join(wd, day_sort.ARTIFACTS_NAME)
    if os.path.exists(ap):
        rows = artifacts.read_intervals(ap)
    else:
        rows, _ = artifacts.block_intervals(bp, rec_dir, cfg['led_ttl_line'], tuple(cfg['led_ms']), cfg['jolts'])
        artifacts.write_intervals(ap, rows, meta['first_timestamp'], meta['sample_rate_hz'])
        log(f'{block}: {len(rows)} artifact stretches')
    sorted_info = None
    pairs = [(bp, BIN), (os.path.splitext(bp)[0] + '.json', 'ch1_32.json'), (ap, day_sort.ARTIFACTS_NAME)]
    if per_block_sort:
        res = os.path.join(wd, 'kilosort')
        _sort(cfg, bp, res, log)
        artifacts.flag_spikes(res, artifacts.read_intervals(ap))
        s = kilosort_run.summary(res)
        sorted_info = f"{s['units']} units, {s['good']} labelled good by Kilosort, {s['spikes']} spikes. Not curated."
        pairs += publish.tree_pairs(res, 'kilosort')
    readme = block_readme(block, meta, len(rows), sorted_info, cfg)
    dest = os.path.join(rec_dir, 'spikeSorting')
    _publish_or_skip(pairs, dest, work_dir(cfg, date), '../ch1_32.bin' if per_block_sort else None, readme, log)
    return {'block': block, 'work_dir': wd, 'published': dest}


def _sort(cfg, bin_path, res, log):
    if os.path.exists(os.path.join(res, 'spike_times.npy')):
        log(f'  {res}: already sorted')
        return
    if os.path.exists(res):
        raise EphysError(f'{res} holds an unfinished sort; move it aside and run again')
    kilosort_run.run_sort(bin_path, probe_path(cfg['probe']), res, cfg['preset'], cfg['changes'], log=log)


def run_day(cfg, date, only=None, per_block_sort=False, day_sort_too=True, log=print) -> dict:
    blocks = find_blocks(cfg, date, only)
    bad = [(b, n) for b, n in blocks if not isinstance(n, str)]
    for b, n in bad:
        log(f'{b}: skipped, Record Nodes found: {n or "none"} (expected one under {cfg["record_node_glob"]})')
    done = [run_block(cfg, date, b, n, per_block_sort, log) for b, n in blocks if isinstance(n, str)]
    if not done:
        raise EphysError('no block could be processed')
    out = {'blocks': done, 'skipped': [b for b, _ in bad]}
    if not day_sort_too:
        return out
    dd = work_dir(cfg, date, 'day')
    if os.path.exists(os.path.join(dd, 'day_manifest.json')):
        joined = [r['block'] for r in read_json(os.path.join(dd, 'day_manifest.json'))['blocks']]
        if joined != [d['block'] for d in done]:
            raise EphysError(f'{dd} was joined from {joined}; move it aside to join a different set')
        log('day: already joined')
    else:
        day_sort.join([d['work_dir'] for d in done], dd, cfg['junction_ms'], cfg['verify'], log=log)
    res = os.path.join(dd, 'kilosort')
    _sort(cfg, os.path.join(dd, 'day.bin'), res, log)
    day_sort.columns(dd, res, log=log)
    s = kilosort_run.summary(res)
    names = ['day.bin', 'day.json', 'day_manifest.json', day_sort.ARTIFACTS_NAME]
    pairs = [(os.path.join(dd, n), n) for n in names] + publish.tree_pairs(res, 'kilosort')
    readme = open(os.path.join(dd, 'README.txt')).read() + (
        f"\nResult: {s['units']} units, {s['good']} labelled good by Kilosort, {s['spikes']} spikes. Not curated yet.\n")
    dest = os.path.join(cfg['lab_root'], cfg['animal'], date, 'spikeSorting_day')
    if os.path.exists(dest):
        raise EphysError(f'{dest} exists; not touching it (publish by hand to a new name if this is a re-sort)')
    publish.publish_tree([(a, rel) for a, rel in pairs], dest, work_root=work_dir(cfg, date),
                         dat_path='../day.bin', readme=readme, log=log)
    out.update(day_dir=dd, published=dest, summary=s)
    log(f"day sort: {s['units']} units, {s['good']} good, {s['spikes']} spikes -> {dest}")
    log(f"to clear the work area after checking: python -m eye_tracking_system_tools.ephys clean "
        f"--work {work_dir(cfg, date)} --evidence-dir {dest}/work_evidence_{datetime.date.today().isoformat()}")
    return out
