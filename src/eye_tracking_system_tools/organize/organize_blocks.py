"""Unsorted recordings -> block folders, by their time signatures. A dry run unless ``apply`` is called.

A new block needs an EP session of at least ``min_minutes`` and both eye folders of the same trial,
complete, with frame counts equal to the rising edges on the EP eye TTL lines. Arena and IMU are
added when one starts within ``match_window_s`` of the EP start (nearest first).

Running again is safe and is how blocks are completed later:
- an existing block gets a part it lacks (an eye folder, arena, IMU) when that part shows up in Unsorted;
  nothing already inside a block is moved, renamed or replaced;
- new blocks are numbered after the highest existing block number, in time order;
- an unsorted item whose name (EP, eyes, IMU) or start time (arena) is already in a block is reported
  as a duplicate and left where it is;
- everything not placed stays in Unsorted, with the reason.

Destination: ``<animal_root>/<YYYY_MM_DD>/block_NNN/{oe_files/<session>, eye_videos/LE/<trial>,
eye_videos/RE/<trial>, arena_videos, imu/<Recording_*.csv>, analysis}``.
``apply`` moves (renames, same drive only) and writes a log: one row per move,
``[src, dst, [files, bytes] before, [files, bytes] after, ok]``. Every block it moved files into
gets an empty ``analysis/`` folder if it has none, where the preprocessing steps write.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re
from dataclasses import dataclass, field

from . import sources
from .sources import Item

REQUIRED = ('ep', 'left_eye', 'right_eye')
DEFAULTS = {'eye_ttl_lines': {}, 'min_minutes': 2.0, 'match_window_s': [-5, 120], 'frame_tolerance': 0,
            'log_dir': 'organize_logs', 'first_block': 1, 'imu_skip': []}
SIDE = {'left_eye': 'LE', 'right_eye': 'RE'}


class OrganizeError(RuntimeError):
    pass


def load_config(path, animal_root=None):
    import yaml
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    cfg = {**DEFAULTS, **raw.get('organize', raw)}
    if animal_root:
        cfg['animal_root'] = animal_root
    if not cfg.get('animal_root'):
        raise OrganizeError(f'{path}: no animal_root')
    missing = [k for k in REQUIRED if k not in cfg.get('unsorted', {})]
    if missing:
        raise OrganizeError(f'{path}: unsorted folders missing for {missing}')
    return cfg


@dataclass
class Row:
    action: str          # move | hold | leave
    kind: str
    src: str
    dst: str | None = None
    block: str | None = None
    note: str = ''


@dataclass
class Plan:
    rows: list = field(default_factory=list)
    new_blocks: list = field(default_factory=list)
    completed: list = field(default_factory=list)
    existing: list = field(default_factory=list)

    def moves(self):
        return [r for r in self.rows if r.action == 'move']


# ------------------------------------------------------------------------------- existing blocks
def scan_existing(root, ttl_lines):
    blocks = []
    for day in sorted(glob.glob(os.path.join(root, '[0-9][0-9][0-9][0-9]_[0-9][0-9]_[0-9][0-9]'))):
        for b in sorted(glob.glob(os.path.join(day, 'block_[0-9]*'))):
            m = re.fullmatch(r'block_(\d+)', os.path.basename(b))
            if not m:
                continue
            oe = os.path.join(b, 'oe_files')
            eps = sources.scan_ep(oe, ttl_lines, read_events=False) if os.path.isdir(oe) else []
            parts = {'ep': eps[0] if len(eps) == 1 else None}
            for kind, side in SIDE.items():
                d = os.path.join(b, 'eye_videos', side)
                parts[kind] = sorted(os.listdir(d)) if os.path.isdir(d) else []
            ai = os.path.join(b, 'arena_videos', 'info.yaml')
            parts['arena'] = None
            if os.path.exists(ai):
                import yaml
                with open(ai) as f:
                    st = (yaml.safe_load(f) or {}).get('start_time')
                parts['arena'] = str(st)
            elif os.path.isdir(os.path.join(b, 'arena_videos')):
                parts['arena'] = '(present)'
            d = os.path.join(b, 'imu')
            parts['imu'] = sorted(os.listdir(d)) if os.path.isdir(d) else []
            blocks.append(dict(number=int(m[1]), name=os.path.basename(b), date=os.path.basename(day), path=b,
                               sessions=sorted(os.listdir(oe)) if os.path.isdir(oe) else [], **parts))
    return blocks


# ------------------------------------------------------------------------------------- matching
def _nearest(ep: Item, items, window):
    lo, hi = window
    best = None
    for it in items:
        if it.start is None:
            continue
        d = (it.start - ep.start).total_seconds()
        if lo <= d <= hi and (best is None or abs(d) < abs(best[0])):
            best = (d, it)
    return best


def _eye_check(ep: Item, eye: Item, kind, tol):
    want = ep.info.get('eye_frames', {}).get(kind)
    have = eye.info.get('frames')
    if want is None:
        return None, 'frames not checked (no eye TTL line count)'
    if have is None or abs(want - have) > tol:
        return 'stop', f'{SIDE[kind]} has {have} frames, EP eye line has {want} rising edges'
    return None, f'{SIDE[kind]} frames = TTL edges ({have})'


def plan(cfg, log=print) -> Plan:
    root = cfg['animal_root']
    lines = cfg.get('eye_ttl_lines') or {}
    win = tuple(cfg['match_window_s'])
    found = {}
    for kind, rel in cfg['unsorted'].items():
        folder = rel if os.path.isabs(rel) else os.path.join(root, rel)
        if not os.path.isdir(folder):
            raise OrganizeError(f'unsorted folder for {kind} not found: {folder}')
        if kind == 'ep':
            found[kind] = sources.scan_ep(folder, lines)
        elif kind == 'imu':
            found[kind] = sources.scan_imu(folder, skip=tuple(cfg.get('imu_skip') or ()))
        else:
            found[kind] = sources.SCANNERS[kind](folder)
    imu_other = [i for i in found.get('imu', []) if i.kind == 'imu_other']
    found['imu'] = [i for i in found.get('imu', []) if i.kind == 'imu']
    existing = scan_existing(root, lines)
    P = Plan(existing=existing)
    used = set()

    def leave(it, why):
        P.rows.append(Row('leave', it.kind, it.path, note=why))
        used.add(it.path)

    # duplicates of what is already in blocks
    have = {'ep': {s: b['name'] for b in existing for s in b['sessions']},
            'left_eye': {t: b['name'] for b in existing for t in b['left_eye']},
            'right_eye': {t: b['name'] for b in existing for t in b['right_eye']},
            'imu': {f: b['name'] for b in existing for f in b['imu']},
            'arena': {}}
    for b in existing:
        if b['arena'] and b['arena'] != '(present)':
            try:
                have['arena'][dt.datetime.strptime(b['arena'], '%d/%m/%Y %H:%M:%S')] = b['name']
            except ValueError:
                pass
    blocks_by_name = {b['name']: b for b in existing}
    for kind, items in found.items():
        for it in items:
            key = it.start if kind == 'arena' else it.name
            if key not in have.get(kind, {}):
                continue
            b = blocks_by_name[have[kind][key]]
            there = {'ep': ('oe_files', it.name), 'left_eye': ('eye_videos', 'LE', it.name),
                     'right_eye': ('eye_videos', 'RE', it.name), 'imu': ('imu', it.name),
                     'arena': ('arena_videos',)}[kind]
            if sources.size_of(it.path) == sources.size_of(os.path.join(b['path'], *there)):
                leave(it, f"already in {b['name']}, same size (a duplicate; left as it is)")
            else:
                P.rows.append(Row('hold', kind, it.path, note=f"same name as in {b['name']} but a different size"))
                used.add(it.path)

    def free(kind):
        return [i for i in found.get(kind, []) if i.path not in used]

    def attach_optional(ep, block_name, dest, need_arena=True, need_imu=True, hold=False):
        for kind, sub in (('arena', None), ('imu', 'imu')):
            if kind not in found or not (need_arena if kind == 'arena' else need_imu):
                continue
            hit = _nearest(ep, [i for i in free(kind) if not any(p[0] == 'stop' for p in i.problems)], win)
            if not hit:
                continue
            d, it = hit
            if kind == 'arena' and it.trial and ep.trial and it.trial != ep.trial and \
                    not ep.trial.endswith(it.trial):
                leave(it, f'starts {d:+.0f} s from {ep.trial} but its notes say {it.trial!r}; not placed')
                continue
            dst = None if hold else (os.path.join(dest, 'arena_videos') if kind == 'arena'
                                     else os.path.join(dest, sub, it.name))
            note = f'starts {d:+.0f} s from EP' + ''.join(f'; {p[1]}' for p in it.problems)
            if hold:
                P.rows.append(Row('hold', kind, it.path, note=f'goes with {ep.trial} ({note}), which waits'))
            else:
                P.rows.append(Row('move', kind, it.path, dst, block_name, note))
            used.add(it.path)

    # complete existing blocks
    for b in existing:
        ep = b['ep']
        if ep is None:
            continue
        added = []
        for kind in ('left_eye', 'right_eye'):
            if kind in found and not b[kind]:
                eye = next((i for i in free(kind) if i.trial == ep.trial), None)
                if eye and not any(p[0] == 'stop' for p in eye.problems):
                    if lines and 'eye_frames' not in ep.info:
                        rn = sources.record_node(ep.path)
                        ep.info['eye_frames'] = sources.eye_edge_counts(rn, lines) if rn else {}
                    level, note = _eye_check(ep, eye, kind, cfg['frame_tolerance'])
                    if level != 'stop':
                        P.rows.append(Row('move', kind, eye.path, os.path.join(b['path'], 'eye_videos', SIDE[kind], eye.name),
                                          b['name'], note))
                        used.add(eye.path)
                        added.append(kind)
        n0 = len(P.rows)
        attach_optional(ep, b['name'], b['path'], need_arena=b['arena'] is None,
                        need_imu=not any(f.startswith('Recording_') for f in b['imu']))
        added += [r.kind for r in P.rows[n0:] if r.action == 'move']
        if added:
            P.completed.append((b['name'], added))

    # new blocks
    number = max([b['number'] for b in existing] + [cfg['first_block'] - 1]) + 1
    for ep in sorted(free('ep'), key=lambda i: i.start):
        stops = [p[1] for p in ep.problems if p[0] == 'stop']
        if stops:
            P.rows.append(Row('hold', 'ep', ep.path, note='; '.join(stops)))
            used.add(ep.path)
            continue
        if ep.minutes is not None and ep.minutes < cfg['min_minutes']:
            leave(ep, f'{ep.minutes:.1f} min, shorter than {cfg["min_minutes"]:g} (a test?)')
            continue
        eyes, why = {}, []
        for kind in ('left_eye', 'right_eye'):
            eye = next((i for i in free(kind) if i.trial == ep.trial), None)
            if eye is None:
                why.append(f'no {SIDE[kind]} folder {ep.trial}')
                continue
            stop = [p[1] for p in eye.problems if p[0] == 'stop']
            level, note = _eye_check(ep, eye, kind, cfg['frame_tolerance']) if not stop else ('stop', '; '.join(stop))
            if level == 'stop':
                why.append(f'{SIDE[kind]}: {note}')
            eyes[kind] = (eye, note)
        if why:
            P.rows.append(Row('hold', 'ep', ep.path, note=f'{ep.trial}: ' + '; '.join(why) + ' (waits for a later run)'))
            used.add(ep.path)
            for kind, (eye, _) in eyes.items():
                P.rows.append(Row('hold', kind, eye.path, note=f'goes with {ep.trial}, which waits'))
                used.add(eye.path)
            attach_optional(ep, None, None, hold=True)
            continue
        name = f'block_{number:03d}'
        dest = os.path.join(root, ep.start.strftime('%Y_%m_%d'), name)
        if os.path.exists(dest):
            raise OrganizeError(f'{dest} exists but was not seen as a block; look at it first')
        number += 1
        P.new_blocks.append((name, ep.trial, ep.start, ep.minutes))
        P.rows.append(Row('move', 'ep', ep.path, os.path.join(dest, 'oe_files', ep.name), name, f'{ep.minutes:.1f} min'))
        used.add(ep.path)
        for kind, (eye, note) in eyes.items():
            P.rows.append(Row('move', kind, eye.path, os.path.join(dest, 'eye_videos', SIDE[kind], eye.name), name, note))
            used.add(eye.path)
        attach_optional(ep, name, dest)

    # whatever is left
    for kind, items in found.items():
        for it in items:
            if it.path in used:
                continue
            if it.trial and re.search(r't0$', it.trial):
                leave(it, 'trial 0 (a test recording)')
            else:
                stop = '; '.join(p[1] for p in it.problems)
                leave(it, 'no EP session matches' + (f' ({stop})' if stop else ''))
    for it in imu_other:
        leave(it, 'reference point / full log: not placed automatically')
    return P


# ---------------------------------------------------------------------------------------- report
def report(P: Plan, root, out=print):
    rel = lambda p: os.path.relpath(p, root) if p else ''
    out(f'Existing blocks: {len(P.existing)}' + (f" ({P.existing[0]['name']} .. {P.existing[-1]['name']})" if P.existing else ''))
    out(f'\nNew blocks: {len(P.new_blocks)}')
    for name, trial, start, minutes in P.new_blocks:
        out(f'  {name}  {trial}  {start:%Y-%m-%d %H:%M:%S}  {minutes:.1f} min')
    out(f'\nExisting blocks completed: {len(P.completed)}')
    for name, kinds in P.completed:
        out(f'  {name}: + {", ".join(kinds)}')
    out(f'\nMoves: {len(P.moves())}')
    for r in P.moves():
        out(f'  [{r.block}] {r.kind:9s} {rel(r.src)}  ->  {rel(r.dst)}   ({r.note})')
    held = [r for r in P.rows if r.action == 'hold']
    out(f'\nHeld, needs a look: {len(held)}')
    for r in held:
        out(f'  {r.kind:9s} {rel(r.src)}: {r.note}')
    left = [r for r in P.rows if r.action == 'leave']
    out(f'\nLeft in Unsorted: {len(left)}')
    for r in left:
        out(f'  {r.kind:9s} {rel(r.src)}: {r.note}')


# ----------------------------------------------------------------------------------------- apply
def _block_dir(dst, animal_root):
    """<animal_root>/<day>/block_NNN for a destination inside a block, else None."""
    parts = os.path.relpath(dst, animal_root).split(os.sep)
    if len(parts) >= 3 and parts[1].startswith('block_'):
        return os.path.join(animal_root, parts[0], parts[1])
    return None


def apply(P: Plan, cfg, log=print) -> str:
    moves = P.moves()
    if not moves:
        log('nothing to move')
        return ''
    for r in moves:
        if not os.path.exists(r.src):
            raise OrganizeError(f'source is gone: {r.src}')
        if os.path.exists(r.dst):
            raise OrganizeError(f'destination exists: {r.dst}')
        top = os.path.dirname(r.dst)
        while not os.path.exists(top):
            top = os.path.dirname(top)
        if os.stat(top).st_dev != os.stat(r.src).st_dev:
            raise OrganizeError(f'{r.src} and {r.dst} are on different drives; this tool only renames')
    d = cfg['log_dir'] if os.path.isabs(cfg['log_dir']) else os.path.join(cfg['animal_root'], cfg['log_dir'])
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f'moves_{dt.datetime.now():%Y-%m-%d_%H%M%S}.json')
    done = []
    for r in moves:
        before = list(sources.size_of(r.src))
        os.makedirs(os.path.dirname(r.dst), exist_ok=True)
        os.rename(r.src, r.dst)
        after = list(sources.size_of(r.dst))
        done.append([r.src, r.dst, before, after, before == after])
        with open(path, 'w') as f:
            json.dump(done, f, indent=1)
        log(f"  {'ok ' if before == after else 'DIFFERENT'} {r.src} -> {r.dst}")
    made = []
    for b in sorted({_block_dir(r.dst, cfg['animal_root']) for r in moves} - {None}):
        a = os.path.join(b, 'analysis')
        if not os.path.isdir(a):
            os.makedirs(a)
            made.append(a)
    if made:
        log(f'  made {len(made)} analysis/ folder(s)')
    bad = [m for m in done if not m[4]]
    log(f'{len(done)} moves, {len(bad)} with a different size after; log: {path}')
    if bad:
        raise OrganizeError(f'{len(bad)} moves changed size; see {path}')
    return path
