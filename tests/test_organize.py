"""eye_tracking_system_tools.organize on a small synthetic Unsorted tree."""
import datetime as dt
import json
import os

import numpy as np
import pytest

from eye_tracking_system_tools.organize import organize_blocks as ob
from eye_tracking_system_tools.organize import sources

T0 = dt.datetime(2026, 12, 6, 15, 0, 0)


def make_ep(root, trial, start, minutes, le_frames, re_frames):
    name = f"{trial}_{start:%Y-%m-%d_%H-%M-%S}"
    rn = root / 'Unsorted' / 'EP' / name / 'Record Node 101'
    rn.mkdir(parents=True)
    ch1 = rn / '100_RhythmData_CH1.continuous'
    with open(ch1, 'wb') as f:
        f.write(b'header.sampleRate = 20000;\n'.ljust(1024, b' '))
    n_rec = int(minutes * 60 * 20000 / 1024)
    os.truncate(ch1, 1024 + n_rec * 2070)
    ev = np.zeros(2 * (le_frames + re_frames), dtype=sources.EVENT_DTYPE)
    ev['type'] = 3
    ev['ch'] = [7] * (2 * le_frames) + [6] * (2 * re_frames)
    ev['id'] = [1, 0] * (le_frames + re_frames)
    with open(rn / '100_RhythmData.events', 'wb') as f:
        f.write(b' ' * 1024)
        f.write(ev.tobytes())
    (rn / 'messages.events').write_text('')
    return name


def make_eye(root, cam, trial, frames, complete=True):
    d = root / 'Unsorted' / cam / trial
    d.mkdir(parents=True)
    (d / f'{trial}.h264').write_bytes(b'v')
    if complete:
        (d / f'{trial}_info.json').write_text(json.dumps({'frames_recorded': frames, 'framerate': 60.0}))
        (d / f'{trial}_timestamps.csv').write_text('time_sec\n')


def make_arena(root, day, block, start, notes=''):
    d = root / 'Unsorted' / 'Arena' / day / block
    (d / 'videos').mkdir(parents=True)
    (d / 'videos' / 'top.mp4').write_bytes(b'v')
    (d / 'info.yaml').write_text(f"start_time: {start:%d/%m/%Y %H:%M:%S}\nnotes: '{notes}'\n")
    (d / 'block.log').write_text(f'{start:%Y-%m-%d %H:%M:%S}.1 - x\n{start + dt.timedelta(minutes=20):%Y-%m-%d %H:%M:%S}.1 - x\n')


def make_imu(root, start, minutes=10):
    name = f"Recording_{start:%y_%m_%d_%H_%M_%S}.csv"
    t = start.timestamp() + 10
    (root / 'Unsorted' / 'IMU').mkdir(parents=True, exist_ok=True)
    (root / 'Unsorted' / 'IMU' / name).write_text(f'TTL (#),Unix Time,Roll\n1,{t},0\n2,{t + minutes * 60},0\n')
    return name


@pytest.fixture
def cfg(tmp_path):
    for k in ('EP', 'LE_cam', 'RE_cam', 'Arena', 'IMU'):
        (tmp_path / 'Unsorted' / k).mkdir(parents=True, exist_ok=True)
    return {**ob.DEFAULTS, 'animal_root': str(tmp_path),
            'unsorted': {'ep': 'Unsorted/EP', 'left_eye': 'Unsorted/LE_cam', 'right_eye': 'Unsorted/RE_cam',
                         'arena': 'Unsorted/Arena', 'imu': 'Unsorted/IMU'},
            'eye_ttl_lines': {'left_eye': 8, 'right_eye': 7}}


def quiet(*a):
    pass


def test_new_blocks_hold_and_leave(tmp_path, cfg):
    ep1 = make_ep(tmp_path, 'X_d5t1', T0, 20, 100, 101)
    make_eye(tmp_path, 'LE_cam', 'X_d5t1', 100)
    make_eye(tmp_path, 'RE_cam', 'X_d5t1', 101)
    make_arena(tmp_path, '20261206', 'block3', T0 + dt.timedelta(seconds=10), notes='d5t1')
    imu = make_imu(tmp_path, T0 + dt.timedelta(seconds=20))
    make_ep(tmp_path, 'X_d5t2', T0 + dt.timedelta(hours=1), 20, 50, 50)     # RE incomplete -> held
    make_eye(tmp_path, 'LE_cam', 'X_d5t2', 50)
    make_eye(tmp_path, 'RE_cam', 'X_d5t2', 50, complete=False)
    make_ep(tmp_path, 'X_d5t3', T0 + dt.timedelta(hours=2), 20, 70, 70)     # LE frame count wrong -> held
    make_eye(tmp_path, 'LE_cam', 'X_d5t3', 69)
    make_eye(tmp_path, 'RE_cam', 'X_d5t3', 70)
    make_ep(tmp_path, 'X_d5t4', T0 + dt.timedelta(hours=3), 1, 5, 5)        # short -> left
    make_eye(tmp_path, 'LE_cam', 'X_d5t0', 5)                               # test -> left

    P = ob.plan(cfg, log=quiet)
    assert [b[0] for b in P.new_blocks] == ['block_001']
    dest = tmp_path / '2026_12_06' / 'block_001'
    got = {os.path.relpath(r.dst, dest) for r in P.moves()}
    assert got == {f'oe_files/{ep1}', 'eye_videos/LE/X_d5t1', 'eye_videos/RE/X_d5t1', 'arena_videos', f'imu/{imu}'}
    held = {os.path.basename(r.src): r.note for r in P.rows if r.action == 'hold'}
    assert any('incomplete' in n for k, n in held.items() if 'd5t2' in k)
    assert any('rising edges' in n for k, n in held.items() if 'd5t3' in k)
    left = {os.path.basename(r.src): r.note for r in P.rows if r.action == 'leave'}
    assert any('shorter' in n for k, n in left.items() if 'd5t4' in k)
    assert 'trial 0' in left['X_d5t0']

    log_path = ob.apply(P, cfg, log=quiet)
    rows = json.load(open(log_path))
    assert len(rows) == 5 and all(r[4] for r in rows)
    assert (dest / 'arena_videos' / 'info.yaml').exists()
    assert (dest / 'analysis').is_dir() and not any((dest / 'analysis').iterdir())
    assert not (tmp_path / 'Unsorted' / 'analysis').exists()

    # second run: the held trial is completed in Unsorted, the arena of block_001 is not offered again
    (tmp_path / 'Unsorted' / 'RE_cam' / 'X_d5t2' / 'X_d5t2_info.json').write_text(json.dumps({'frames_recorded': 50, 'framerate': 60}))
    (tmp_path / 'Unsorted' / 'RE_cam' / 'X_d5t2' / 'X_d5t2_timestamps.csv').write_text('time_sec\n')
    P2 = ob.plan(cfg, log=quiet)
    assert [b[0] for b in P2.new_blocks] == ['block_002']
    assert all('block_001' not in (r.dst or '') for r in P2.moves())


def test_rerun_completes_existing_block_and_flags_duplicates(tmp_path, cfg):
    make_ep(tmp_path, 'X_d5t1', T0, 20, 10, 10)
    make_eye(tmp_path, 'LE_cam', 'X_d5t1', 10)
    make_eye(tmp_path, 'RE_cam', 'X_d5t1', 10)
    ob.apply(ob.plan(cfg, log=quiet), cfg, log=quiet)
    block = tmp_path / '2026_12_06' / 'block_001'
    assert not (block / 'arena_videos').exists()

    make_arena(tmp_path, '20261206', 'block1', T0 + dt.timedelta(seconds=8))   # arrives later
    make_eye(tmp_path, 'LE_cam', 'X_d5t1', 10)                                   # a second copy
    P = ob.plan(cfg, log=quiet)
    assert P.completed == [('block_001', ['arena'])]
    assert [os.path.relpath(r.dst, block) for r in P.moves()] == ['arena_videos']
    dup = [r for r in P.rows if r.kind == 'left_eye']
    assert dup[0].action == 'leave' and 'duplicate' in dup[0].note
    ob.apply(P, cfg, log=quiet)
    assert (block / 'arena_videos' / 'info.yaml').exists()


def test_arena_notes_naming_another_trial_is_not_placed(tmp_path, cfg):
    make_ep(tmp_path, 'X_d5t1', T0, 20, 10, 10)
    make_eye(tmp_path, 'LE_cam', 'X_d5t1', 10)
    make_eye(tmp_path, 'RE_cam', 'X_d5t1', 10)
    make_arena(tmp_path, '20261206', 'block1', T0 + dt.timedelta(seconds=8), notes='d5t9')
    P = ob.plan(cfg, log=quiet)
    assert 'arena' not in {r.kind for r in P.moves()}
    assert any(r.kind == 'arena' and 'notes say' in r.note for r in P.rows)


def test_apply_refuses_existing_destination(tmp_path, cfg):
    make_ep(tmp_path, 'X_d5t1', T0, 20, 10, 10)
    make_eye(tmp_path, 'LE_cam', 'X_d5t1', 10)
    make_eye(tmp_path, 'RE_cam', 'X_d5t1', 10)
    P = ob.plan(cfg, log=quiet)
    os.makedirs(P.moves()[1].dst)
    with pytest.raises(ob.OrganizeError, match='destination exists'):
        ob.apply(P, cfg, log=quiet)
    assert os.path.exists(P.moves()[0].src)   # nothing moved


def test_imu_in_subfolders_skip_and_copies(tmp_path, cfg):
    ep1 = make_ep(tmp_path, 'X_d5t1', T0, 20, 100, 101)
    make_eye(tmp_path, 'LE_cam', 'X_d5t1', 100)
    make_eye(tmp_path, 'RE_cam', 'X_d5t1', 101)
    imu = make_imu(tmp_path, T0 + dt.timedelta(seconds=20))
    top = tmp_path / 'Unsorted' / 'IMU'
    (top / 'logs' / 'day5').mkdir(parents=True)
    os.replace(top / imu, top / 'logs' / 'day5' / imu)                     # the match sits two levels down
    (top / 'logs' / imu).write_text((top / 'logs' / 'day5' / imu).read_text())   # and a copy one level up
    (top / 'other_animal').mkdir()
    (top / 'other_animal' / f"Recording_{T0 + dt.timedelta(seconds=5):%y_%m_%d_%H_%M_%S}.csv").write_text(
        (top / 'logs' / imu).read_text())                                   # closer start, but skipped
    P = ob.plan({**cfg, 'imu_skip': ['other_animal']}, log=quiet)
    imu_moves = [r for r in P.moves() if r.kind == 'imu']
    assert [os.path.relpath(r.src, top) for r in imu_moves] == [f'logs/{imu}']
    left = [r for r in P.rows if r.action == 'leave' and r.kind == 'imu']
    assert any('a copy of' in r.note for r in left)
    assert not any('other_animal' in r.src for r in P.rows)
