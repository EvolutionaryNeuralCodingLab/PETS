"""Fingerprint of what the old saccade detector gives on the two sample blocks.

Used by ``test_old_saccade_detector_unchanged.py``. The fingerprint holds counts
and hashes only, so no recording data is stored in the repository.

To save it, with the full tables beside it for looking at (keep those out of git)::

    python tests/old_detector_fingerprint.py --tables outputs/old_detector_baseline

An existing fingerprint is never replaced: move it aside first, and say why.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from eye_tracking_system_tools.analysis import saccade_events, saccade_export

REPO = Path(__file__).resolve().parents[1]
FINGERPRINT = REPO / "tests" / "data" / "old_saccade_detector_fingerprint.json"
SAMPLE_DATA = Path(os.environ.get("PETS_SAMPLE_DATA", Path.home() / "sample_data"))

# animal -> (block folder under SAMPLE_DATA, block number)
BLOCKS = {
    "PV_288": ("PV_288/2026_06_15/block_011", "011"),
    "PV_143": ("PV_143/2025_11_08/block_001", "001"),
}

# The paper's settings, written out so that a changed default is noticed too.
SETTINGS = {
    "saccade": {
        "speed_threshold_deg_per_frame": 0.8,
        "directional_delta_threshold_deg": 90.0,
        "min_subsaccade_samples": 2,
        "min_net_disp_deg": 0.5,
        "speed_profile": True,
    },
    "binocular": {"sync_diff_ms": 34.0},
}


def block_path(animal: str) -> Path:
    return SAMPLE_DATA / BLOCKS[animal][0]


def imported_from_this_folder() -> bool:
    """PETS may be installed from another checkout; the test must not check that one."""
    return all(
        Path(m.__file__).resolve().is_relative_to(REPO)
        for m in (saccade_events, saccade_export)
    )


def detect(animal: str, params: dict | None = SETTINGS):
    with contextlib.redirect_stdout(io.StringIO()):
        return saccade_export.detect_block_saccades(
            block_path(animal), animal, BLOCKS[animal][1], params
        )


def _float_bytes(values) -> bytes:
    a = np.asarray(values, dtype="<f8").copy()
    a[np.isnan(a)] = np.nan  # one bit pattern for every NaN
    return a.tobytes()


def column_hash(col: pd.Series) -> str:
    """Exact: any change in any value, or in the order of rows, changes it."""
    h = hashlib.sha256()
    if col.dtype.kind == "f":
        h.update(_float_bytes(col))
    else:
        for v in col:
            if isinstance(v, np.ndarray):
                h.update(f"array{len(v)}:".encode())
                h.update(_float_bytes(v))
            else:
                h.update(("nan" if pd.isna(v) else str(v)).encode() + b";")
    return h.hexdigest()[:16]


def _file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def fingerprint(animal: str, result) -> dict:
    ev = result.all_saccades
    inputs = {}
    for side in ("left", "right"):
        p = Path(result.csv_meta[f"{side}_csv"])
        inputs[p.name] = _file_hash(p)
    return {
        "inputs": inputs,
        "events": len(ev),
        "left": int((ev["eye"] == "L").sum()),
        "right": int((ev["eye"] == "R").sum()),
        "pairs": len(result.synced) // 2,
        "columns": {c: column_hash(ev[c]) for c in ev.columns},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", type=Path, help="also save the full event tables here")
    args = ap.parse_args()
    if not imported_from_this_folder():
        raise SystemExit(f"PETS is imported from {saccade_export.__file__}, not {REPO}")
    if FINGERPRINT.exists():
        raise SystemExit(f"{FINGERPRINT} exists and is not replaced")
    out = {"settings": SETTINGS, "blocks": {}}
    for animal in BLOCKS:
        result = detect(animal)
        out["blocks"][animal] = fingerprint(animal, result)
        if args.tables:
            args.tables.mkdir(parents=True, exist_ok=True)
            result.all_saccades.to_pickle(args.tables / f"{animal}.pkl")
        print(animal, out["blocks"][animal]["events"])
    FINGERPRINT.parent.mkdir(parents=True, exist_ok=True)
    FINGERPRINT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
