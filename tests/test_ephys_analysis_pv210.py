"""Regression: the ephys_analysis package reproduces the 2026-12-07 progress report on PV_210 day 3.

Needs the lab drive and the LFP caches (built by ``--cache-only``), so it is skipped elsewhere.
It takes several minutes; run it on purpose:

    PETS_PV210=1 pytest -q tests/test_ephys_analysis_pv210.py

References are the report outputs stored on the lab drive, in
``PV_210/_analysis/progress_report_2026-12-07/``.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(os.environ.get("PETS_EXPERIMENTS_ROOT", "/Volumes/Data/Nimrod/experiments"))
REF = ROOT / "PV_210/_analysis/progress_report_2026-12-07"
CONFIG = Path(__file__).resolve().parents[1] / "configs/ephys_analysis_PV_210.yaml"

pytestmark = pytest.mark.skipif(
    not (os.environ.get("PETS_PV210") and REF.is_dir()),
    reason="set PETS_PV210=1 with the lab drive mounted to run the PV_210 regression",
)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    from eye_tracking_system_tools.ephys_analysis.run import main

    out = tmp_path_factory.mktemp("ephys_analysis")
    rc = main(["--config", str(CONFIG), "--results-root", str(out), "--tag", "regression"])
    assert not rc
    return {p.parent.name: p for p in out.glob("*/*_regression")}


def _json(p):
    return json.loads(Path(p).read_text())


def test_saccade_lfp_counts_and_events(results):
    d = results["saccade_lfp"]
    new = _json(d / "summary.json")
    for f, suf in (("summary.json", "_large"), ("summary_all.json", "_all")):
        for k, v in _json(REF / "lfp/saccade_types_bp1_40" / f).items():
            assert new[k + suf] == v, k
    a = pd.read_csv(REF / "lfp/saccade_filter_tuning/events_used.csv")
    b = pd.read_csv(d / "events_used.csv")
    for c in b.columns:
        assert (a[c].astype(str) == b[c].astype(str)).all() if b[c].dtype == object else np.allclose(a[c], b[c]), c
    a = pd.read_csv(REF / "lfp/saccade_filter_tuning/channel_pick.csv")
    b = pd.read_csv(d / "channel_pick.csv")
    assert np.allclose(a.values, b.values, atol=6e-4)          # the report rounded to 3 decimals


def test_saccade_psth_counts(results):
    d = results["saccade_psth"]
    new = _json(d / "summary.json")
    for w in (1, 5):
        ref = _json(REF / f"spikes/summary_pm{w}s.json")
        assert new["blocks_imu"] == ref["blocks_imu"]
        # the report named the groups bino / L / R; the package calls them concurrent / mono_L / mono_R
        ren = lambda k: ("concurrent" + k[4:]) if k.startswith("bino") else "mono_" + k
        assert new[f"n_by_type_pm{w}s"] == {ren(k): v for k, v in ref["n_by_type"].items()}
        assert new[f"n_by_head_pm{w}s"] == {ren(k): v for k, v in ref["n_by_head"].items()}


def test_spectral_bands(results):
    d = results["spectral_states"]
    a = pd.read_csv(REF / "spectral/bands.csv")
    b = pd.read_csv(d / "bands.csv")
    blocks = [c for c in a.columns if c.startswith("block_")]
    m = a.merge(b, on=["state", "ch", "band"], suffixes=("_ref", ""))
    assert len(m) == len(a)
    for c in ["mean_db", *blocks]:
        assert np.allclose(m[c + "_ref"], m[c], atol=0.006), c   # the report rounded to 2 decimals
    a = pd.read_csv(REF / "spectral/epochs_summary.csv", dtype={"block": str})
    b = pd.read_csv(d / "epochs_summary.csv", dtype={"block": str})
    m = a.merge(b, on=["block", "state_def", "state"], suffixes=("_ref", ""))
    assert len(m) == len(a)
    for c in ("epochs", "seconds", "windows"):
        assert (m[c + "_ref"] == m[c]).all(), c


def test_spectral_controls(results):
    d = results["spectral_states"]
    for ref, new in (("head_check", "controls_raw"), ("head_check_car", "controls_car")):
        a = pd.read_csv(REF / "spectral" / ref / "bands_ch17.csv")
        b = pd.read_csv(d / new / "bands.csv")
        m = a.merge(b[b["ch"] == 17], on=["state", "windows", "band"], suffixes=("_ref", ""))
        assert len(m) == len(a), ref
        for c in ("mean_db", "min_db", "max_db", "p"):
            assert np.allclose(m[c + "_ref"], m[c], equal_nan=True), (ref, c)


def test_bug_saccade_events(results):
    d = results["bug_saccade_lfp"]
    for f in ("events_used_ch17.csv", "catch_trials_events_ch17.csv"):
        a = pd.read_csv(REF / "bug_appearance_lfp" / f)
        b = pd.read_csv(d / f)
        assert list(a.columns) == list(b.columns) and len(a) == len(b), f
        for c in a.columns:
            if a[c].dtype == object:
                assert (a[c].fillna("").astype(str) == b[c].fillna("").astype(str)).all(), (f, c)
            else:
                assert np.allclose(a[c], b[c], equal_nan=True), (f, c)


def test_peri_event_rate(results):
    d = results["peri_event_rate"]
    s = _json(d / "summary.json")
    assert s == {"trial_start": 177, "strike": 11}
