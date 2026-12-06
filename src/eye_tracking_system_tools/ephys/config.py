"""Settings for one animal's spike sorting, from a YAML or JSON file (see configs/ephys_PV_210.yaml)."""
from __future__ import annotations

import os

from ._common import EphysError, read_json
from .kilosort_run import DEFAULT_PRESET

DEFAULTS = {
    'channels': '1-32',
    'probe': 'Flex_Linear_new.prb',
    'record_node_glob': 'oe_files/*/Record Node *',
    'led_ttl_line': None,          # TTL line (1-based) of the LED driver; None = no bridging
    'led_ms': [-1.0, 5.0],         # bridged window around each edge
    'preset': DEFAULT_PRESET,
    'changes': {},                 # Kilosort settings changed from the preset
    'jolts': {},                   # changes to artifacts.JOLT_DEFAULTS
    'junction_ms': 100.0,
    'verify': 200,
}
REQUIRED = ('animal', 'lab_root', 'work_root')


def load(path: str, **overrides) -> dict:
    if path.endswith(('.yaml', '.yml')):
        import yaml
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    else:
        raw = read_json(path)
    raw = raw.get('ephys', raw)
    cfg = {**DEFAULTS, **raw, **{k: v for k, v in overrides.items() if v is not None}}
    missing = [k for k in REQUIRED if not cfg.get(k)]
    if missing:
        raise EphysError(f'{path}: missing {missing}')
    unknown = set(cfg) - set(DEFAULTS) - set(REQUIRED)
    if unknown:
        raise EphysError(f'{path}: unknown keys {sorted(unknown)}')
    cfg['lab_root'] = os.path.expanduser(cfg['lab_root'])
    cfg['work_root'] = os.path.expanduser(cfg['work_root'])
    return cfg
