"""The run config: which blocks, where results go, and each analysis's settings.

Every analysis key has a default here; a config only says what differs. Unknown keys are refused,
so a typo can't silently fall back to a default. Template: ``configs/ephys_analysis_PV_210.yaml``.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .blocks import AnalysisError

TOP = {
    "experiments_root": None,   # required
    "animal": None,             # required
    "blocks": None,             # required: {date: [block ids]}
    "results_root": None,       # default <experiments_root>/<animal>/_analysis/ephys_analysis
    "tag": "run",
    "n_channels": 32,
    "lfp_fs": 1000,
    "arena_camera": "top",
    "workers": 1,               # blocks whose LFP cache is built in parallel
}

SACCADES = {
    "pair_onset": "earliest",       # earliest | L | R
    "pair_requires_both": True,
    "strike_exclusion_ms": 10000,   # drop saccades this close to a strike (None = keep all)
}

ANALYSES = {
    "saccade_lfp": {
        "channels": [17, 18],
        "band": [1, 40],            # Hz; [null, hi] = low-pass; null = unfiltered
        "filter_order": 3,
        "windows_s": [1, 5],
        "baseline_ms": [-300, -100],
        "reject_sd": 5,
        "sizes": ["large", "all"],  # large = top_frac by size within block and group
        "top_frac": 0.30,
        "groups": ["concurrent", "mono_L", "mono_R"],
        "channel_pick": False,      # score every channel (LP 40 Hz, all events) and plot it
        **SACCADES,
    },
    "saccade_psth": {
        "sort_tag": None,           # required: the curated sort's folder name in spikeSorting/
        "unit_labels": ["mua"],
        "windows_s": [1, 5],
        "bin_s": 0.01,
        "smooth_sd_bins": 2,
        "head_split": True,
        "head_moving_dps": 5.0,     # head moving = |gyro| above this within pad_ms of the saccade
        "head_pad_ms": 50,
        "imu_require_full": True,   # leave out blocks whose IMU doesn't cover the arena video
        "groups": ["concurrent", "mono_L", "mono_R"],
        "pair_onset": "L",
        "pair_requires_both": False,
        "strike_exclusion_ms": None,
    },
    "spectral_states": {
        "channels": [17, 18],
        "timeline_block": None,     # block id for the state-definition figure (default: first)
        "state": {},                # spectral.StateParams overrides
        "main": {"win_ms": 2000, "step_ms": 1000},
        "controls": {"win_ms": 500, "step_ms": 250, "margin_ms": 300, "still_dps": 5.0,
                     "moving_dps": 20.0},
        "references": ["raw", "car"],
        "car_exclude": [7, 8, 25],
        "imu_require_full": False,
        "pair_onset": "earliest",
        "pair_requires_both": True,
    },
    "bug_saccade_lfp": {
        "channels": [17],
        "top_frac": 0.30,           # large = top 30% of the block, all groups together
        "band": [0.5, 40],
        "pre_ms": 5000,
        "post_ms": 20000,
        "iti_ms": 5000,             # spectrogram baseline: this long before the bug appeared
        "mean_spec_baseline_ms": [-5000, -1000],   # baseline of the spectrogram of the mean LFP
        "nperseg": 1000,
        "step": 100,
        "fmin": 2,
        "fmax": 150,
        "zoom": {"pre_ms": 2000, "post_ms": 1000, "nperseg": 250, "step": 10, "min_bug_lead_ms": 2000},
        "catch_trials": True,
        "pair_onset": "earliest",
        "pair_requires_both": True,
    },
    "peri_event_rate": {
        "table": "synced",          # synced (saccade_synced.csv) | events (saccade_events.csv)
        "eye": "R",
        "window_ms": 5000,
        "bin_ms": 250,
        "locks": ["trial_start", "strike"],
    },
}


def _merge(defaults: dict, given: dict, where: str) -> dict:
    unknown = set(given) - set(defaults)
    if unknown:
        raise AnalysisError(f"{where}: unknown keys {sorted(unknown)}")
    out = copy.deepcopy(defaults)
    for k, v in given.items():
        if isinstance(out.get(k), dict) and isinstance(v, dict) and out[k]:
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def load(path, **overrides) -> dict:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    analyses = raw.pop("analyses", {}) or {}
    cfg = _merge(TOP, raw, str(path))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    for k in ("experiments_root", "animal", "blocks"):
        if not cfg.get(k):
            raise AnalysisError(f"{path}: '{k}' is required")
    cfg["analyses"] = {}
    for name, given in analyses.items():
        if name not in ANALYSES:
            raise AnalysisError(f"{path}: unknown analysis '{name}' (known: {sorted(ANALYSES)})")
        cfg["analyses"][name] = _merge(ANALYSES[name], given or {}, f"{path}: {name}")
    return cfg
