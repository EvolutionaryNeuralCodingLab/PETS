"""Run Kilosort 4 with a named settings preset. Every setting used is written to run_settings.json.

Presets
-------
``gui_backup_2025_12_28``: the Kilosort GUI settings backup of 2025-12-28 (lab drive,
``frm illustratorPC/kilosort_setings_backup``), every value applied. (The old KilosortForloop.py
listed nt=41 and x_centers=10 but only ever applied n_chan_bin, fs and nblocks.)

``lizard_linear_v1`` (default; PV_210, 2026-12-06): the backup with three changes, chosen on
PV_210 block_012 (evidence in ``<date>/spikeSorting_day/tests_2026-12-06`` on the lab drive):
- min_template_size 2 -> 10 um: universal templates are 1x..5x this size; at 2 um and 25 um contact
  spacing every template was single-channel (19 units on CH8, junk units).
- nt 41 -> 61 samples (3 ms at 20 kHz): room for wider reptile spikes.
- artifact_threshold inf -> 3600 counts (~700 uV at 0.195 uV/count): Kilosort zeroes each 3 s batch
  that holds a whole-probe movement jolt. Their drift estimate then reads about -676 um, which is
  harmless (the batch is empty) but inflates the reported "mean abs. drift".
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from ._common import EphysError, read_json

GUI_BACKUP_2025_12_28 = {
    'n_chan_bin': 32, 'fs': 20000.0, 'batch_size': 60000, 'nblocks': 1,
    'Th_universal': 6.0, 'Th_learned': 7.0, 'tmin': 0.0, 'tmax': np.inf,
    'nt': 41, 'shift': None, 'scale': None, 'artifact_threshold': np.inf, 'nskip': 25,
    'whitening_range': 32, 'highpass_cutoff': 300.0, 'binning_depth': 5.0, 'sig_interp': 20.0,
    'drift_smoothing': [0.5, 0.5, 0.5], 'nt0min': None, 'dmin': None, 'dminx': 10.0,
    'min_template_size': 2.0, 'template_sizes': 5, 'nearest_chans': 10, 'nearest_templates': 100,
    'max_channel_distance': 32.0, 'max_peels': 100, 'templates_from_data': True, 'n_templates': 6,
    'n_pcs': 6, 'Th_single_ch': 6.0, 'acg_threshold': 0.2, 'ccg_threshold': 0.25,
    'cluster_neighbors': 10, 'cluster_downsampling': 1, 'max_cluster_subset': 25000,
    'x_centers': None, 'duplicate_spike_ms': 0.25, 'position_limit': 100.0,
}

PRESETS = {
    'gui_backup_2025_12_28': dict(GUI_BACKUP_2025_12_28),
    'lizard_linear_v1': {**GUI_BACKUP_2025_12_28, 'min_template_size': 10, 'nt': 61, 'artifact_threshold': 3600},
}
DEFAULT_PRESET = 'lizard_linear_v1'


def settings_for(preset: str = DEFAULT_PRESET, changes: dict | None = None, n_channels=None, fs=None) -> dict:
    if preset not in PRESETS:
        raise EphysError(f'unknown preset {preset}; known: {sorted(PRESETS)}')
    s = {**PRESETS[preset], **(changes or {})}
    unknown = set(changes or {}) - set(PRESETS[preset])
    if unknown:
        raise EphysError(f'unknown settings: {sorted(unknown)}')
    if n_channels is not None:
        s['n_chan_bin'] = n_channels
    if fs is not None:
        s['fs'] = float(fs)
    return s


def _jsonable(v):
    return str(v) if isinstance(v, float) and np.isinf(v) else v


def run_sort(bin_path: str, probe_path: str, results_dir: str, preset: str = DEFAULT_PRESET,
             changes: dict | None = None, log=print) -> dict:
    """Run Kilosort on one binary (its .json gives channels and rate). Returns the settings used."""
    from kilosort import DEFAULT_SETTINGS, run_kilosort
    from kilosort.io import load_probe

    if os.path.exists(results_dir):
        raise EphysError(f'{results_dir} already exists; not overwriting')
    meta_path = os.path.splitext(bin_path)[0] + '.json'
    meta = read_json(meta_path) if os.path.exists(meta_path) else {}
    s = settings_for(preset, changes, meta.get('n_channels'), meta.get('sample_rate_hz'))
    unknown = set(s) - set(DEFAULT_SETTINGS)
    if unknown:
        raise EphysError(f'settings this Kilosort does not know: {sorted(unknown)}')
    for k, v in (changes or {}).items():
        log(f'setting {k}: {PRESETS[preset][k]} -> {v}')
    t0 = time.time()
    run_kilosort(settings=dict(s), probe=load_probe(probe_path), filename=bin_path, results_dir=results_dir)
    with open(os.path.join(results_dir, 'run_settings.json'), 'w') as f:
        json.dump({'preset': preset, 'changed_from_preset': changes or {},
                   'settings': {k: _jsonable(v) for k, v in s.items()},
                   'probe': os.path.abspath(probe_path), 'binary': os.path.abspath(bin_path),
                   'minutes': round((time.time() - t0) / 60, 2)}, f, indent=2)
    log(f'kilosort finished in {(time.time() - t0) / 60:.1f} min -> {results_dir}')
    return s


def summary(results_dir: str) -> dict:
    import csv
    sc = np.load(os.path.join(results_dir, 'spike_clusters.npy'))
    p = os.path.join(results_dir, 'cluster_KSLabel.tsv')
    lab = {int(r[0]): r[1] for r in list(csv.reader(open(p), delimiter='\t'))[1:]} if os.path.exists(p) else {}
    return {'units': int(len(np.unique(sc))), 'good': sum(v == 'good' for v in lab.values()), 'spikes': int(len(sc))}
