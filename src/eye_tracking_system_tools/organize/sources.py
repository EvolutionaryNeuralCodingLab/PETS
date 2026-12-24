"""What each kind of unsorted recording is, and when it ran (read only; nothing here writes).

Kinds and their time signatures:
- ``ep``     Open Ephys session folder ``<trial>[_]YYYY-MM-DD_HH-MM-SS``: start from the name (wall clock),
             length from the CH1 .continuous size, and the rising-edge count on each eye TTL line.
- ``left_eye`` / ``right_eye``  camera folder ``<trial>`` with ``<trial>_info.json`` (frames_recorded,
             framerate) and ``<trial>_timestamps.csv``. The camera clock is not a wall clock, so an eye
             folder is matched to EP by trial name, and its frame count must equal the EP TTL count.
- ``arena``  PreyTouch block folder ``<YYYYMMDD>/blockN``: start from ``info.yaml`` start_time
             (dd/mm/YYYY HH:MM:SS), end from the last line of ``block.log``; ``notes`` often names the trial.
- ``imu``    ``Recording_YY_MM_DD_HH_MM_SS.csv``, in the IMU folder or any subfolder (minus ``imu_skip``):
             start from the name, length from the Unix Time column.
             ``Reference_Point_*`` and ``Full_Data_*`` files are listed as ``imu_other`` and never placed.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

EP_NAME = re.compile(r'^(?P<trial>.*?)_?(?P<ts>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$')
IMU_NAME = re.compile(r'^(?P<kind>Recording|Reference_Point|Full_Data)_(?P<ts>\d{2}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})\.csv$')
CONT_RECORD = 2070
EVENT_DTYPE = np.dtype([('ts', '<i8'), ('sn', '<i2'), ('type', 'u1'), ('proc', 'u1'),
                        ('id', 'u1'), ('ch', 'u1'), ('rec', '<u2')])


@dataclass
class Item:
    kind: str
    name: str
    path: str
    start: dt.datetime | None = None
    end: dt.datetime | None = None
    trial: str | None = None
    info: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)

    @property
    def minutes(self):
        return (self.end - self.start).total_seconds() / 60 if self.start and self.end else None


def size_of(path):
    """(files, bytes) under a file or folder."""
    if os.path.isfile(path):
        return 1, os.path.getsize(path)
    n = b = 0
    for root, _, files in os.walk(path):
        for f in files:
            n += 1
            b += os.path.getsize(os.path.join(root, f))
    return n, b


# ------------------------------------------------------------------------------------------ EP
def record_node(session_dir):
    nodes = sorted(glob.glob(os.path.join(session_dir, 'Record Node *')))
    return nodes[0] if len(nodes) == 1 else None


def eye_edge_counts(rec_dir, lines: dict) -> dict:
    names = [n for n in os.listdir(rec_dir) if n.endswith('.events') and n != 'messages.events']
    if len(names) != 1:
        return {}
    e = np.fromfile(os.path.join(rec_dir, names[0]), dtype=EVENT_DTYPE, offset=1024)
    e = e[(e['type'] == 3) & (e['id'] == 1)]
    return {side: int((e['ch'] == line - 1).sum()) for side, line in lines.items()}


def scan_ep(folder, ttl_lines=None, fs_default=20000.0, read_events=True) -> list[Item]:
    out = []
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        m = EP_NAME.match(name)
        if not os.path.isdir(p) or not m:
            continue
        it = Item('ep', name, p, start=dt.datetime.strptime(m['ts'], '%Y-%m-%d_%H-%M-%S'), trial=m['trial'])
        out.append(it)
        rn = record_node(p)
        if rn is None:
            it.problems.append(('stop', 'not exactly one Record Node'))
            continue
        it.info['record_node'] = os.path.basename(rn)
        ch1 = glob.glob(os.path.join(rn, '*CH1.continuous'))
        if len(ch1) != 1:
            it.problems.append(('stop', 'no CH1.continuous'))
            continue
        hdr = open(ch1[0], 'rb').read(1024).decode('latin-1')
        fm = re.search(r'header\.sampleRate\s*=\s*([\d.]+)', hdr)
        fs = float(fm.group(1)) if fm else fs_default
        n = (os.path.getsize(ch1[0]) - 1024) // CONT_RECORD * 1024
        it.end = it.start + dt.timedelta(seconds=n / fs)
        if ttl_lines and read_events:
            it.info['eye_frames'] = eye_edge_counts(rn, ttl_lines)
    return out


# ----------------------------------------------------------------------------------------- eyes
def scan_eye(folder, kind) -> list[Item]:
    out = []
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if not os.path.isdir(p):
            continue
        it = Item(kind, name, p, trial=name)
        out.append(it)
        info = os.path.join(p, f'{name}_info.json')
        if not os.path.exists(info):
            it.problems.append(('stop', f'incomplete: no {name}_info.json ({len(os.listdir(p))} files)'))
            continue
        if not os.path.exists(os.path.join(p, f'{name}_timestamps.csv')):
            it.problems.append(('stop', f'incomplete: no {name}_timestamps.csv'))
        if not glob.glob(os.path.join(p, f'{name}*.h264')) and not glob.glob(os.path.join(p, f'{name}*.mp4')):
            it.problems.append(('stop', 'no video file'))
        with open(info) as f:
            j = json.load(f)
        it.info['frames'] = int(j.get('frames_recorded', -1))
        it.info['fps'] = float(j.get('framerate', 0) or 0)
        if it.info['fps']:
            it.info['minutes'] = it.info['frames'] / it.info['fps'] / 60
    return out


# ---------------------------------------------------------------------------------------- arena
def _log_time(line):
    try:
        return dt.datetime.strptime(line[:19], '%Y-%m-%d %H:%M:%S')
    except ValueError:
        return None


def scan_arena(folder) -> list[Item]:
    import yaml
    out = []
    for p in sorted(glob.glob(os.path.join(folder, '*', 'block*'))):
        if not os.path.isdir(p):
            continue
        name = os.path.relpath(p, folder)
        it = Item('arena', name, p)
        out.append(it)
        iy = os.path.join(p, 'info.yaml')
        if not os.path.exists(iy):
            it.problems.append(('stop', 'no info.yaml'))
            continue
        with open(iy) as f:
            info = yaml.safe_load(f) or {}
        try:
            it.start = dt.datetime.strptime(str(info.get('start_time')), '%d/%m/%Y %H:%M:%S')
        except ValueError:
            it.problems.append(('stop', f"start_time not readable: {info.get('start_time')!r}"))
        it.trial = (str(info.get('notes') or '').strip() or None)
        log = os.path.join(p, 'block.log')
        if os.path.exists(log):
            with open(log, 'rb') as f:
                f.seek(max(0, os.path.getsize(log) - 20000))
                times = [t for t in (_log_time(l.decode('utf-8', 'replace')) for l in f.read().splitlines()) if t]
            it.end = times[-1] if times else None
        it.info['has_videos'] = bool(glob.glob(os.path.join(p, 'videos', '*.mp4')))
    return out


# ------------------------------------------------------------------------------------------ IMU
def _unix_first_last(path):
    with open(path, 'rb') as f:
        f.readline()
        first = f.readline()
        f.seek(max(0, os.path.getsize(path) - 4000))
        lines = f.read().splitlines()
    last = lines[-1] if lines else b''
    try:
        return float(first.split(b',')[1]), float(last.split(b',')[1])
    except (IndexError, ValueError):
        return None, None


def scan_imu(folder, skip=()) -> list[Item]:
    """IMU files in ``folder`` and every subfolder below it, except subfolders named in ``skip``
    (e.g. another animal's logs) and hidden ones. Files at the top come first; a later file with
    the same name as one already seen is a copy, and is never placed."""
    out, seen = [], {}
    for d, subs, files in os.walk(folder):
        subs[:] = sorted(s for s in subs if s not in skip and not s.startswith('.'))
        out += _imu_items(d, files, seen, folder)
    return out


def _imu_items(d, files, seen, top):
    out = []
    for name in sorted(files):
        m = IMU_NAME.match(name)
        p = os.path.join(d, name)
        if not m or not os.path.isfile(p):
            continue
        start = dt.datetime.strptime(m['ts'], '%y_%m_%d_%H_%M_%S')
        it = Item('imu' if m['kind'] == 'Recording' else 'imu_other', name, p, start=start)
        out.append(it)
        if name in seen:
            it.problems.append(('stop', f'a copy of {os.path.relpath(seen[name], top)}'))
            continue
        seen[name] = p
        a, b = _unix_first_last(p)
        if a is None:
            it.problems.append(('note', 'no Unix Time rows'))
            it.end = start
            continue
        it.end = start + dt.timedelta(seconds=max(0.0, b - a))
        lag = (dt.datetime.fromtimestamp(a) - start).total_seconds()
        if abs(lag) > 120:
            it.problems.append(('note', f'first row is {lag / 60:+.1f} min from the time in its name'))
    return out


SCANNERS = {'ep': scan_ep, 'left_eye': lambda f: scan_eye(f, 'left_eye'),
            'right_eye': lambda f: scan_eye(f, 'right_eye'), 'arena': scan_arena, 'imu': scan_imu}
