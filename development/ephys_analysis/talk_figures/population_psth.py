"""Saccade-triggered population rate (7 curated MUA units summed), PV_210 2026-12-03.

Figures, for a window of +/-W s:
  saccade_types_pmW.png      binocular, left-only, right-only on one axis (all blocks with saccades)
  head_movement_pmW.png      the same three types, each split head moving vs head still (blocks with usable IMU)
Head moving = |gyro| > 5 deg/s in any IMU row within 50 ms of the saccade. IMU row k = arena frame k.
Reads only; writes to OUT.   usage: python population_psth.py OUT W
"""
import csv, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DAY = '/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03'
TAG = 'day_units_2026-12-07'
OUT, W = sys.argv[1], float(sys.argv[2])
FS = 20000.0; GYRO_TH = 5.0; PAD = 50 * FS / 1000; BIN = 0.01
edges = np.arange(-W, W + BIN / 2, BIN); centers = edges[:-1] + BIN / 2
TYPES = [('bino', 'binocular', 'k'), ('L', 'left eye only (contralateral)', 'C0'), ('R', 'right eye only (ipsilateral)', 'C3')]
tag = f'pm{W:g}s'


def smooth(x, sd=2):
    k = np.exp(-0.5 * (np.arange(-4 * sd, 4 * sd + 1) / sd) ** 2); k /= k.sum(); p = 4 * sd
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, p, mode='reflect'), k, 'same')[p:-p], -1, x)


def imu_on_oe(bdir):
    imus = sorted(glob.glob(f'{bdir}/imu/Recording_*.csv'))
    ar = glob.glob(f'{bdir}/arena_videos/videos/frames_timestamps/top_*.csv')
    if not imus or len(ar) != 1:
        return None
    n_ar = sum(1 for _ in open(ar[0])) - 1
    s = os.path.basename(ar[0])[4:-4]
    f = f'{bdir}/imu/Recording_{s[2:4]}_{s[4:6]}_{s[6:8]}_{s[9:11]}_{s[11:13]}_{s[13:15]}.csv'
    if not os.path.exists(f):
        return None
    g = np.array([[float(v) for v in r['Gyro Vec'].strip('()').split(',')] for r in csv.DictReader(open(f))])
    if abs(len(g) - n_ar) > 1:
        return None
    f2o = {}
    for r in csv.DictReader(open(f'{bdir}/analysis/final_sync_df.csv')):
        if r['Arena_frame'] and float(r['Arena_frame']) >= 0:
            f2o.setdefault(int(float(r['Arena_frame'])), float(r['Arena_TTL']))
    k = np.array([i for i in range(min(len(g), n_ar)) if i in f2o])
    return np.array([f2o[i] for i in k]), np.linalg.norm(g[k], axis=1)


by_type = {k: [] for k, _, _ in TYPES}          # all saccades
by_head = {}                                    # (type, 'head'|'still') -> counts, IMU blocks only
blocks_all, blocks_imu = [], []
for bdir in sorted(glob.glob(f'{DAY}/block_*')):
    b = os.path.basename(bdir)
    sf = f'{bdir}/analysis/saccades/saccade_events.csv'
    sp = glob.glob(f'{bdir}/oe_files/*/Record Node */spikeSorting/{TAG}')
    if not os.path.exists(sf) or len(sp) != 1:
        continue
    sp = sp[0]
    st = np.load(f'{sp}/spike_times.npy'); sc = np.load(f'{sp}/spike_clusters.npy'); art = np.load(f'{sp}/spikes_in_artifact.npy')
    lab = dict(l.split('\t') for l in open(f'{sp}/cluster_group.tsv').read().split('\n')[1:] if l.strip())
    units = sorted(int(k) for k, v in lab.items() if v == 'mua')
    t = np.sort(st[np.isin(sc, units) & ~art]).astype(float)       # all MUA spikes pooled
    imu = imu_on_oe(bdir)
    blocks_all.append(b)
    if imu is not None:
        blocks_imu.append(b); mov_t = imu[0][imu[1] > GYRO_TH]
    for r in csv.DictReader(open(sf)):
        if r['bad_detections'] == 'True' or (r['concurrency'] == 'concurrent' and r['eye'] != 'L'):
            continue                                                 # one event per binocular pair
        k = 'bino' if r['concurrency'] == 'concurrent' else r['eye']
        on, off = float(r['saccade_start_timestamp']), float(r['saccade_end_timestamp'])
        i0, i1 = np.searchsorted(t, [on - W * FS, on + W * FS])
        h = np.histogram((t[i0:i1] - on) / FS, edges)[0]
        by_type[k].append(h)
        if imu is not None and imu[0][0] <= on and off <= imu[0][-1]:
            a, z = np.searchsorted(mov_t, [on - PAD, off + PAD])
            by_head.setdefault((k, 'head' if z > a else 'still'), []).append(h)


def curve(c):
    c = np.array(c) / BIN
    return smooth(c.mean(0)), smooth(c).std(0) / np.sqrt(len(c))


note = f'7 MUA units summed; LED/jolt spikes dropped; 10 ms bins, 20 ms Gaussian smoothing; band = SEM'

fig, ax = plt.subplots(figsize=(8, 4.2))
for k, name, col in TYPES:
    m, e = curve(by_type[k])
    ax.plot(centers, m, color=col, lw=1.3, label=f'{name} (n={len(by_type[k])})')
    ax.fill_between(centers, m - e, m + e, color=col, alpha=.2, lw=0)
ax.axvline(0, color='0.5', lw=.6, ls='--')
ax.set_xlabel('time from saccade onset (s)'); ax.set_ylabel('population rate (spikes/s)')
ax.set_title(f'PV_210 2026-12-03, saccade-triggered population rate\nblocks {", ".join(x[-3:] for x in blocks_all)}\n{note}', fontsize=8)
ax.legend(frameon=False, fontsize=8); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{OUT}/saccade_types_{tag}.png', dpi=150); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, (k, name, _) in zip(axs, TYPES):
    for h, col, hn in (('still', 'C0', 'head still'), ('head', 'C3', 'head moving')):
        c = by_head.get((k, h), [])
        m, e = curve(c)
        ax.plot(centers, m, color=col, lw=1.2, label=f'{hn} (n={len(c)})')
        ax.fill_between(centers, m - e, m + e, color=col, alpha=.2, lw=0)
    ax.axvline(0, color='0.5', lw=.6, ls='--'); ax.set_title(name, fontsize=10)
    ax.set_xlabel('time from saccade onset (s)'); ax.legend(frameon=False, fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
axs[0].set_ylabel('population rate (spikes/s)')
fig.suptitle(f'Head moving = gyro > {GYRO_TH:g} °/s within 50 ms of the saccade; blocks {", ".join(x[-3:] for x in blocks_imu)} '
             f'(019: IMU does not line up with the arena frames); {note}', fontsize=8)
fig.tight_layout(); fig.savefig(f'{OUT}/head_movement_{tag}.png', dpi=150); plt.close(fig)

json.dump(dict(window_s=W, blocks_all=blocks_all, blocks_imu=blocks_imu,
               n_by_type={k: len(v) for k, v in by_type.items()},
               n_by_head={f'{k}_{h}': len(v) for (k, h), v in by_head.items()}),
          open(f'{OUT}/summary_{tag}.json', 'w'), indent=1)
print(tag, {k: len(v) for k, v in by_type.items()}, {f'{k}_{h}': len(v) for (k, h), v in by_head.items()})
