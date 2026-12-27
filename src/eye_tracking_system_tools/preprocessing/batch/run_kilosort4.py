"""Run Kilosort 4 on one binary made by oe_to_kilosort_bin.py.

Settings are the Kilosort GUI backup of 2025-12-28 (kilosort_setings_backup/2025_12_28,
"frm illustratorPC" on the lab drive): every value in it is applied, unlike the old
KilosortForloop.py, which only applied n_chan_bin, fs and nblocks.

    python -m eye_tracking_system_tools.preprocessing.batch run_kilosort4 <ch1_32.bin> <probe.prb> [results_dir] [--set key=value ...]

results_dir defaults to "kilosort" beside the binary and must not exist yet.
--set changes one setting from the backup (value read as JSON, e.g. --set nt=61);
every change is written to run_settings.json.
"""
import json
import os
import sys
import time

import numpy as np

# GUI backup 2025-12-28 ("main" + "extra"); values equal to Kilosort 4.1.0 defaults are kept
# so the full set used is written down with the results.
SETTINGS = {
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


def main():
    from kilosort import DEFAULT_SETTINGS, run_kilosort
    from kilosort.io import load_probe

    args, changes = [], {}
    argv = sys.argv[1:]
    while argv:
        a = argv.pop(0)
        if a == '--set':
            k, _, v = argv.pop(0).partition('=')
            if k not in SETTINGS:
                sys.exit(f'unknown setting {k}')
            changes[k] = json.loads(v)
        else:
            args.append(a)
    bin_path, probe_path = args[0], args[1]
    results = args[2] if len(args) > 2 else os.path.join(os.path.dirname(bin_path), 'kilosort')
    settings = {**SETTINGS, **changes}
    for k, v in changes.items():
        print(f'setting {k}: {SETTINGS[k]} -> {v}')
    if os.path.exists(results):
        sys.exit(f'{results} already exists; not overwriting')
    unknown = set(SETTINGS) - set(DEFAULT_SETTINGS)
    if unknown:
        sys.exit(f'settings this Kilosort does not know: {sorted(unknown)}')
    side = os.path.splitext(bin_path)[0] + '.json'
    if os.path.exists(side):
        meta = json.load(open(side))
        assert meta['n_channels'] == settings['n_chan_bin'] and meta['sample_rate_hz'] == settings['fs'], meta

    probe = load_probe(probe_path)
    t0 = time.time()
    run_kilosort(settings=dict(settings), probe=probe, filename=bin_path, results_dir=results)
    with open(os.path.join(results, 'run_settings.json'), 'w') as f:
        json.dump({'settings': {k: (str(v) if isinstance(v, float) and np.isinf(v) else v)
                                for k, v in settings.items()},
                   'changed_from_backup': changes,
                   'probe': os.path.abspath(probe_path), 'binary': os.path.abspath(bin_path),
                   'minutes': round((time.time() - t0) / 60, 2)}, f, indent=2)
    print(f'finished in {(time.time() - t0) / 60:.1f} min -> {results}')


if __name__ == '__main__':
    main()
