"""Command line: python -m eye_tracking_system_tools.ephys <command> ...

  day      every block of a day: binaries, artifact tables, day sort, published (the usual command)
  convert  one Record Node -> ch1_32.bin (+ .json)
  artifacts  one binary -> artifact_intervals.tsv (and flags, given a Kilosort folder)
  sort     Kilosort on one binary with a preset
  join | columns | split   the day-sort steps one by one
  clean    check published copies, keep small evidence, clear the work area (--yes to delete)
  presets  list the Kilosort presets and how they differ from the GUI backup
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from ._common import EphysError, parse_channels


def _changes(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition('=')
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m eye_tracking_system_tools.ephys', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('day', help='all blocks of one day')
    p.add_argument('--config', required=True)
    p.add_argument('--date', required=True, help='day folder name, e.g. 2026_12_03')
    p.add_argument('--blocks', nargs='*', help='only these blocks (block_012 ...)')
    p.add_argument('--per-block-sort', action='store_true', help='also sort each block on its own')
    p.add_argument('--no-day-sort', action='store_true', help='stop after the blocks are published')
    p.add_argument('--lab-root')
    p.add_argument('--work-root')

    p = sub.add_parser('convert')
    p.add_argument('rec_dir')
    p.add_argument('out')
    p.add_argument('--channels', default='1-32')
    p.add_argument('--bridge-ttl', type=int)
    p.add_argument('--bridge-ms', type=float, nargs=2, default=(-1.0, 5.0))
    p.add_argument('--max-seconds', type=float)
    p.add_argument('--verify', type=int, default=200)

    p = sub.add_parser('artifacts')
    p.add_argument('bin')
    p.add_argument('--rec-dir')
    p.add_argument('--ttl-line', type=int)
    p.add_argument('--ttl-ms', type=float, nargs=2, default=(-1.0, 5.0))
    p.add_argument('--jolt', action='append', help='key=value change to the jolt settings')
    p.add_argument('--results', help='Kilosort folder: also write spikes_in_artifact.npy and artifact_by_unit.tsv')

    p = sub.add_parser('sort')
    p.add_argument('bin')
    p.add_argument('results')
    p.add_argument('--probe', default='Flex_Linear_new.prb')
    p.add_argument('--preset')
    p.add_argument('--set', action='append', help='key=value (JSON value) change from the preset')

    p = sub.add_parser('join')
    p.add_argument('block_dirs', nargs='+')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--junction-ms', type=float, default=100.0)
    p.add_argument('--verify', type=int, default=200)

    p = sub.add_parser('columns')
    p.add_argument('--day-dir', required=True)
    p.add_argument('--results')

    p = sub.add_parser('split')
    p.add_argument('--day-dir', required=True)
    p.add_argument('--results', help='default: <day-dir>/kilosort')
    p.add_argument('--tag', help='default: today')
    p.add_argument('--dest-root', help='write here (one folder per block) instead of the Record Nodes')
    p.add_argument('--verify', type=int, default=300)

    p = sub.add_parser('clean')
    p.add_argument('--work', required=True, help='the work area of one day (<work_root>/<animal>/<date>)')
    p.add_argument('--evidence-dir', help='copy the small unpublished files here first')
    p.add_argument('--yes', action='store_true', help='really copy and delete (default: dry run)')

    sub.add_parser('presets')

    a = ap.parse_args(argv)
    try:
        if a.cmd == 'day':
            from . import batch, config
            cfg = config.load(a.config, lab_root=a.lab_root, work_root=a.work_root)
            batch.run_day(cfg, a.date, a.blocks, a.per_block_sort, not a.no_day_sort)
        elif a.cmd == 'convert':
            from .oe_binary import convert
            convert(a.rec_dir, a.out, parse_channels(a.channels), a.max_seconds, a.verify, a.bridge_ttl,
                    tuple(a.bridge_ms))
        elif a.cmd == 'artifacts':
            from . import artifacts
            rows, meta = artifacts.block_intervals(a.bin, a.rec_dir, a.ttl_line, tuple(a.ttl_ms), _changes(a.jolt))
            out = os.path.join(os.path.dirname(os.path.abspath(a.bin)), 'artifact_intervals.tsv')
            if os.path.exists(out):
                raise EphysError(f'{out} exists; not overwriting')
            artifacts.write_intervals(out, rows, meta['first_timestamp'], meta['sample_rate_hz'])
            print(f'{len(rows)} stretches -> {out}')
            if a.results:
                n = artifacts.flag_spikes(a.results, rows)
                print(f'{n} spikes inside them')
        elif a.cmd == 'sort':
            from .kilosort_run import DEFAULT_PRESET, run_sort
            from .probes import probe_path
            run_sort(a.bin, probe_path(a.probe), a.results, a.preset or DEFAULT_PRESET, _changes(a.set))
        elif a.cmd == 'join':
            from .day_sort import join
            join(a.block_dirs, a.out_dir, a.junction_ms, a.verify)
        elif a.cmd == 'columns':
            from .day_sort import columns
            columns(a.day_dir, a.results)
        elif a.cmd == 'split':
            from .day_sort import split
            split(a.day_dir, a.results, a.tag, a.dest_root, a.verify)
        elif a.cmd == 'clean':
            from .publish import clean
            clean(a.work, a.evidence_dir, a.yes)
        elif a.cmd == 'presets':
            from .kilosort_run import DEFAULT_PRESET, GUI_BACKUP_2025_12_28, PRESETS
            for name, s in PRESETS.items():
                diff = {k: v for k, v in s.items() if GUI_BACKUP_2025_12_28.get(k) != v}
                print(f"{name}{' (default)' if name == DEFAULT_PRESET else ''}: {diff or 'the GUI backup as it is'}")
    except EphysError as e:
        print(f'stopped: {e}', file=sys.stderr)
        return 1
    return 0
