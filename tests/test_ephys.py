"""eye_tracking_system_tools.ephys on small synthetic Open Ephys recordings (no Kilosort needed)."""
import os

import numpy as np
import pytest

from eye_tracking_system_tools.ephys import (_common, artifacts, batch, config, day_sort, kilosort_run, oe_binary,
                                             publish)

FS = 20000.0
UV = 0.195
N = oe_binary.SAMPLES_PER_RECORD


def write_recording(rec_dir, data, first_ts=1000, gap_after=None, gap=0, late_zero=False, ttl=(), ttl_line=1):
    """Open Ephys legacy files for `data` (samples x channels, int16); returns the record timestamps."""
    os.makedirs(rec_dir, exist_ok=True)
    n_rec = len(data) // N
    ts = first_ts + np.arange(n_rec, dtype=np.int64) * N
    if gap_after is not None:
        ts[gap_after + 1:] += gap
    rows = n_rec + (1 if late_zero else 0)
    for c in range(data.shape[1]):
        hdr = (f"header.format = 'Open Ephys Data Format';\nheader.sampleRate = {int(FS)};\n"
               f"header.bitVolts = {UV};\nheader.blockLength = {N};\nheader.channel = 'CH{c + 1}';\n").encode()
        rec = np.zeros(rows, dtype=oe_binary.REC_DTYPE)
        rec['ts'][:n_rec] = ts
        rec['n'] = N
        rec['d'][:n_rec] = data[:n_rec * N, c].reshape(n_rec, N)
        if late_zero:
            rec['ts'][-1] = ts[-1] + N + 777
        with open(os.path.join(rec_dir, f'100_CH{c + 1}.continuous'), 'wb') as f:
            f.write(hdr.ljust(1024, b' '))
            f.write(rec.tobytes())
    ev = np.zeros(len(ttl), dtype=_common.EVENT_DTYPE)
    ev['ts'] = ttl
    ev['type'] = _common.TTL_EVENT
    ev['ch'] = ttl_line - 1
    with open(os.path.join(rec_dir, 'all_channels.events'), 'wb') as f:
        f.write(b' ' * 1024)
        f.write(ev.tobytes())
    return ts


def noise(n_samples, n_ch, seed=0, scale=50):
    return np.random.default_rng(seed).normal(0, scale, (n_samples, n_ch)).astype('<i2')


def read_bin(path, n_ch):
    return np.fromfile(path, dtype='<i2').reshape(-1, n_ch)


# ------------------------------------------------------------------------------------ convert
def test_convert_exact_and_drops_late_zero_record(tmp_path):
    x = noise(20 * N, 4)
    write_recording(tmp_path / 'rec', x, first_ts=996352, late_zero=True)
    out = tmp_path / 'out' / 'ch1_32.bin'
    meta = oe_binary.convert(str(tmp_path / 'rec'), str(out), channels=range(1, 5), verify=20, log=lambda *a: None)
    assert np.array_equal(read_bin(out, 4), x)
    assert meta['first_timestamp'] == 996352
    assert meta['n_samples'] == 20 * N
    assert len(meta['dropped_records']) == 1 and meta['gaps_zero_filled'] == []
    assert meta['microvolts_per_bit'] == UV


def test_convert_fills_gap_with_zeros(tmp_path):
    x = noise(10 * N, 2, seed=1)
    write_recording(tmp_path / 'rec', x, gap_after=4, gap=300)
    out = tmp_path / 'b.bin'
    meta = oe_binary.convert(str(tmp_path / 'rec'), str(out), channels=[1, 2], verify=10, log=lambda *a: None)
    y = read_bin(out, 2)
    assert len(y) == 10 * N + 300
    assert np.array_equal(y[:5 * N], x[:5 * N])
    assert not y[5 * N:5 * N + 300].any()
    assert np.array_equal(y[5 * N + 300:], x[5 * N:])
    assert meta['gaps_zero_filled'] == [{'after_record': 4, 'missing_samples': 300}]


def test_convert_bridges_ttl_edges_and_refuses_overwrite(tmp_path):
    x = noise(10 * N, 3, seed=2)
    first = 5000
    edge = first + 4000
    write_recording(tmp_path / 'rec', x, first_ts=first, ttl=[edge])
    out = tmp_path / 'b.bin'
    meta = oe_binary.convert(str(tmp_path / 'rec'), str(out), channels=[1, 2, 3], verify=10, bridge_ttl=1,
                             bridge_ms=(-1.0, 5.0), log=lambda *a: None)
    y = read_bin(out, 3)
    lo, hi = 4000 - 20, 4000 + 100
    assert meta['blanked']['windows_samples'] == [[lo, hi]]
    w = np.arange(1, hi - lo + 1) / (hi - lo + 1)
    want = np.rint(x[lo - 1][None].astype(float) + (x[hi] - x[lo - 1])[None].astype(float) * w[:, None])
    assert np.array_equal(y[lo:hi], want.astype('<i2'))
    assert np.array_equal(y[:lo], x[:lo]) and np.array_equal(y[hi:], x[hi:])
    with pytest.raises(_common.EphysError):
        oe_binary.convert(str(tmp_path / 'rec'), str(out), channels=[1, 2, 3], log=lambda *a: None)


def test_convert_needs_every_channel(tmp_path):
    write_recording(tmp_path / 'rec', noise(2 * N, 2))
    with pytest.raises(_common.EphysError, match='CH3'):
        oe_binary.convert(str(tmp_path / 'rec'), str(tmp_path / 'b.bin'), channels=[1, 2, 3], log=lambda *a: None)


# ---------------------------------------------------------------------------------- artifacts
def test_jolts_and_ttl_intervals(tmp_path):
    n_ch = 16
    x = noise(int(10 * FS), n_ch, seed=3, scale=20)
    t = int(4 * FS)
    x[t:t + 10] += 2000  # whole-probe step
    x[int(7 * FS):int(7 * FS) + 10, :3] += 2000  # only 3 channels: a spike-like event, not a jolt
    first = 100
    x = x[:(len(x) // N) * N]
    write_recording(tmp_path / 'rec', x, first_ts=first, ttl=[first + 50000, first + 50640])
    bp = tmp_path / 'blk' / 'ch1_32.bin'
    oe_binary.convert(str(tmp_path / 'rec'), str(bp), channels=range(1, n_ch + 1), log=lambda *a: None)
    rows, meta = artifacts.block_intervals(str(bp), ttl_line=1)
    kinds = [r[0] for r in rows]
    assert kinds.count('ttl1') == 2
    jolts = [r for r in rows if r[0] == 'jolt']
    assert len(jolts) == 1 and jolts[0][1] < t < jolts[0][2] < t + 1000
    p = tmp_path / 'blk' / 'artifact_intervals.tsv'
    artifacts.write_intervals(str(p), rows, meta['first_timestamp'], FS)
    back = artifacts.read_intervals(str(p))
    assert int(back[0]['start_oe_sample']) == int(back[0]['start_sample']) + first
    st = np.array([t + 5, int(7 * FS), 10])
    assert artifacts.spikes_inside(st, back).tolist() == [True, False, False]


def test_merge_intervals():
    assert _common.merge_intervals([0, 5, 30], [10, 12, 40], gap=0) == [[0, 12], [30, 40]]
    assert _common.merge_intervals([0, 30], [10, 40], gap=20) == [[0, 40]]


# ----------------------------------------------------------------------------------- day sort
def make_block(root, name, n_rec, first_ts, seed, n_ch=4, ttl=()):
    rec = root / 'rec' / name
    x = noise(n_rec * N, n_ch, seed=seed)
    write_recording(rec, x, first_ts=first_ts, ttl=ttl)
    wd = root / 'work' / name
    meta = oe_binary.convert(str(rec), str(wd / 'ch1_32.bin'), channels=range(1, n_ch + 1), log=lambda *a: None)
    rows = [('ttl1', 100, 200)]
    artifacts.write_intervals(str(wd / 'artifact_intervals.tsv'), rows, meta['first_timestamp'], FS)
    return wd, x


def fake_results(res, spike_times, clusters, labels=None):
    os.makedirs(res, exist_ok=True)
    np.save(os.path.join(res, 'spike_times.npy'), np.asarray(spike_times, dtype=np.uint64))
    np.save(os.path.join(res, 'spike_clusters.npy'), np.asarray(clusters, dtype=np.int32))
    np.save(os.path.join(res, 'amplitudes.npy'), np.ones(len(spike_times), np.float32))
    with open(os.path.join(res, 'params.py'), 'w') as f:
        f.write("dat_path = ['/somewhere/day.bin']\nn_channels_dat = 4\n")
    with open(os.path.join(res, 'cluster_KSLabel.tsv'), 'w') as f:
        f.write('cluster_id\tKSLabel\n')
        for c in sorted(set(clusters)):
            f.write(f"{c}\t{(labels or {}).get(c, 'mua')}\n")


def test_join_columns_split_round_trip(tmp_path):
    a, xa = make_block(tmp_path, 'block_001', 8, 1000, 4)
    b, xb = make_block(tmp_path, 'block_002', 6, 996352, 5)
    day = tmp_path / 'day'
    m = day_sort.join([str(a), str(b)], str(day), junction_ms=10, verify=5, log=lambda *a: None)
    pad = 200
    assert m['junction_samples'] == pad
    assert m['blocks'][1]['day_start'] == len(xa) + pad
    d = read_bin(day / 'day.bin', 4)
    assert np.array_equal(d[:len(xa)], xa) and np.array_equal(d[len(xa) + pad:], xb)
    iv = artifacts.read_intervals(str(day / 'artifact_intervals.tsv'))
    assert [r['kind'] for r in iv] == ['ttl1', 'ttl1', 'junction']
    assert int(iv[1]['start_sample']) == 100 + len(xa) + pad
    assert int(iv[1]['start_oe_sample']) == 100 + 996352

    s0 = len(xa) + pad
    st = [150, 3000, len(xa) + 50, s0 + 10, s0 + 150, s0 + 4000]   # one in the junction
    sc = [1, 2, 1, 1, 2, 2]
    res = day / 'kilosort'
    fake_results(str(res), st, sc, {1: 'good'})
    out = day_sort.columns(str(day), log=lambda *a: None)
    assert out['in_artifact'] == 3  # two LED windows + the junction spike
    assert (res / 'cluster_n_b001.tsv').read_text().splitlines()[1:] == ['1\t1', '2\t1']

    split = day_sort.split(str(day), tag='t1', dest_root=str(tmp_path / 'units'), verify=10, log=lambda *a: None)
    assert split['spikes_in_blocks'] == 5 and split['spikes_in_junctions'] == 1
    u2 = tmp_path / 'units' / 'block_002' / 'day_units_t1'
    assert np.load(u2 / 'spike_times.npy').tolist() == [10, 150, 4000]
    assert np.load(u2 / 'spike_times_oe.npy').tolist() == [996362, 996502, 1000352]
    assert np.load(u2 / 'spikes_in_artifact.npy').tolist() == [False, True, False]
    assert 'good' in (u2 / 'cluster_group.tsv').read_text()
    with pytest.raises(_common.EphysError):
        day_sort.split(str(day), tag='t1', dest_root=str(tmp_path / 'units'), log=lambda *a: None)


def test_join_refuses_mixed_rates(tmp_path):
    a, _ = make_block(tmp_path, 'block_001', 3, 0, 1)
    b, _ = make_block(tmp_path, 'block_002', 3, 0, 2, n_ch=2)
    with pytest.raises(_common.EphysError, match='n_channels'):
        day_sort.join([str(a), str(b)], str(tmp_path / 'day'), log=lambda *a: None)


# ------------------------------------------------------------------------------ publish/clean
def test_publish_and_clean(tmp_path):
    work = tmp_path / 'work'
    (work / 'ks').mkdir(parents=True)
    (work / 'big.bin').write_bytes(b'x' * 100)
    (work / 'ks' / 'params.py').write_text("dat_path = ['/w/big.bin']\n")
    (work / 'ks' / 'a.npy').write_bytes(b'abc')
    (work / 'scratch.bin').write_bytes(b'y' * 50)
    (work / 'note.txt').write_text('test evidence')
    dest = tmp_path / 'lab' / 'pub'
    pairs = [(str(work / 'big.bin'), 'big.bin')] + publish.tree_pairs(str(work / 'ks'), 'kilosort')
    publish.publish_tree(pairs, str(dest), work_root=str(work), dat_path='../big.bin', readme='hi', log=lambda *a: None)
    assert "dat_path = ['../big.bin']" in (dest / 'kilosort' / 'params.py').read_text()
    with pytest.raises(_common.EphysError):
        publish.publish_tree(pairs, str(dest), log=lambda *a: None)

    r = publish.clean(str(work), str(tmp_path / 'lab' / 'evidence'), yes=False, log=lambda *a: None)
    assert work.exists() and not (tmp_path / 'lab' / 'evidence').exists()
    assert [os.path.basename(p) for p in r['unpublished_binaries']] == ['scratch.bin']

    (dest / 'kilosort' / 'a.npy').write_bytes(b'abd')  # a published copy that changed
    with pytest.raises(_common.EphysError):
        publish.clean(str(work), yes=True, log=lambda *a: None)
    assert work.exists()
    (dest / 'kilosort' / 'a.npy').write_bytes(b'abc')

    publish.clean(str(work), str(tmp_path / 'lab' / 'evidence'), yes=True, log=lambda *a: None)
    assert not work.exists()
    assert (tmp_path / 'lab' / 'evidence' / 'note.txt').read_text() == 'test evidence'
    assert not (tmp_path / 'lab' / 'evidence' / 'scratch.bin').exists()


# ---------------------------------------------------------------------------- presets, config
def test_presets():
    s = kilosort_run.settings_for('lizard_linear_v1', {'Th_learned': 8}, n_channels=16, fs=30000)
    assert (s['min_template_size'], s['nt'], s['artifact_threshold']) == (10, 61, 3600)
    assert (s['Th_learned'], s['n_chan_bin'], s['fs']) == (8, 16, 30000.0)
    assert kilosort_run.settings_for('gui_backup_2025_12_28')['min_template_size'] == 2.0
    with pytest.raises(_common.EphysError):
        kilosort_run.settings_for('lizard_linear_v1', {'no_such_setting': 1})
    with pytest.raises(_common.EphysError):
        kilosort_run.settings_for('nope')


def test_shipped_config_and_probe():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = config.load(os.path.join(root, 'configs', 'ephys_PV_210.yaml'))
    assert cfg['animal'] == 'PV_210' and cfg['led_ttl_line'] == 1
    from eye_tracking_system_tools.ephys.probes import probe_path
    assert os.path.exists(probe_path(cfg['probe']))


# ------------------------------------------------------------------------------------- batch
def test_run_day_end_to_end_and_rerun(tmp_path, monkeypatch):
    lab = tmp_path / 'lab'
    date = '2026_01_01'
    for i, (name, first) in enumerate([('block_001', 1000), ('block_002', 50000)]):
        node = lab / 'PV_X' / date / name / 'oe_files' / 'sess' / 'Record Node 101'
        write_recording(node, noise(6 * N, 4, seed=i), first_ts=first, ttl=[first + 2000])
    (lab / 'PV_X' / date / 'block_003').mkdir()  # no Record Node: reported and skipped
    cfg = {**config.DEFAULTS, 'animal': 'PV_X', 'lab_root': str(lab), 'work_root': str(tmp_path / 'work'),
           'channels': '1-4', 'led_ttl_line': 1, 'verify': 5}

    def fake_sort(bin_path, probe, res, preset, changes, log=print):
        n = os.path.getsize(bin_path) // 8
        fake_results(res, [10, n // 2, n - 10], [0, 1, 0])
    monkeypatch.setattr(kilosort_run, 'run_sort', fake_sort)
    logs = []
    out = batch.run_day(cfg, date, log=logs.append)
    assert out['skipped'] == ['block_003']
    for name in ('block_001', 'block_002'):
        ss = lab / 'PV_X' / date / name / 'oe_files' / 'sess' / 'Record Node 101' / 'spikeSorting'
        assert {'ch1_32.bin', 'ch1_32.json', 'artifact_intervals.tsv', 'README.txt'} <= set(os.listdir(ss))
    pub = lab / 'PV_X' / date / 'spikeSorting_day'
    assert "dat_path = ['../day.bin']" in (pub / 'kilosort' / 'params.py').read_text()
    assert (pub / 'kilosort' / 'cluster_n_b002.tsv').exists()

    # a second run makes nothing new and stops at the published day folder
    with pytest.raises(_common.EphysError, match='spikeSorting_day'):
        batch.run_day(cfg, date, log=logs.append)
    assert any('already published with the same binary' in str(m) for m in logs)

    publish.clean(str(tmp_path / 'work' / 'PV_X' / date), yes=True, log=lambda *a: None)
    assert not (tmp_path / 'work' / 'PV_X' / date).exists()
