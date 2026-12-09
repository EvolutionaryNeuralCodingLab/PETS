"""Synthetic checks for eye_tracking_system_tools.ephys_analysis (no lab data needed).

A regression check against the PV_210 day-3 talk numbers is in
tests/test_ephys_analysis_pv210.py and runs only when the lab drive is mounted.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.ephys_analysis import config as C
from eye_tracking_system_tools.ephys_analysis import events as E
from eye_tracking_system_tools.ephys_analysis import imu as I
from eye_tracking_system_tools.ephys_analysis import lfp as L
from eye_tracking_system_tools.ephys_analysis import peri_event as P
from eye_tracking_system_tools.ephys_analysis import spectral as S
from eye_tracking_system_tools.ephys_analysis.blocks import AnalysisError, Block, run_dir
from eye_tracking_system_tools.ephys_analysis.manifest import Run


# ----------------------------------------------------------------------------- helpers

def _block(tmp_path, animal="A1", date="2030_01_01", bid="001") -> Block:
    b = Block(tmp_path, animal, date, bid)
    (b.analysis / "saccades").mkdir(parents=True)
    return b


def _saccade_table(b: Block, rows):
    cols = ["Main", "eye", "concurrency", "saccade_on_ms", "saccade_off_ms", "magnitude_raw_angular",
            "bad_detections"]
    pd.DataFrame(rows, columns=cols).to_csv(b.saccade_csv, index=False)


def _write_continuous(path: Path, x_counts: np.ndarray, ts0: int = 1000, bitvolts=0.195, skip=()):
    rec = L.REC
    n = len(x_counts) // 1024
    hdr = (f"header.format = 'Open Ephys Data Format'; header.bitVolts = {bitvolts};").ljust(1024).encode("latin1")
    r = np.zeros(n, dtype=rec)
    r["ts"] = ts0 + np.arange(n) * 1024
    r["n"] = 1024
    r["x"] = x_counts[:n * 1024].reshape(n, 1024)
    keep = np.array([i not in skip for i in range(n)])
    with open(path, "wb") as f:
        f.write(hdr)
        r[keep].tofile(f)


# ----------------------------------------------------------------------------- events

def test_saccade_events_pairs_and_monocular(tmp_path):
    b = _block(tmp_path)
    _saccade_table(b, [
        [1, "L", "concurrent", 100.0, 150.0, 10.0, False],
        [1, "R", "concurrent", 104.0, 160.0, 20.0, False],
        [2, "L", "concurrent", 500.0, 540.0, 5.0, False],
        [2, "R", "concurrent", 498.0, 530.0, 7.0, True],     # bad: pair loses a partner
        [None, "L", "monocular", 300.0, 320.0, 3.0, False],
        [None, "R", "monocular", 700.0, 720.0, 4.0, False],
    ])
    ev = E.saccade_events(b)
    assert list(ev["group"]) == ["concurrent", "mono_L", "mono_R"]
    first = ev.iloc[0]
    assert (first.on_ms, first.off_ms, first["size"]) == (100.0, 160.0, 15.0)
    ev_l = E.saccade_events(b, pair_onset="L", pair_requires_both=False)
    assert list(ev_l["on_ms"]) == [100.0, 300.0, 500.0, 700.0]
    ev_r = E.saccade_events(b, pair_onset="R", pair_requires_both=False)
    assert 498.0 not in set(ev_r["on_ms"])                   # the bad row is gone


def test_exclude_near_and_mark_large():
    ev = pd.DataFrame({"on_ms": [0, 5000, 20000, 30000.0], "size": [1, 2, 3, 4.0],
                       "group": ["a", "a", "a", "b"]})
    kept = E.exclude_near(ev, np.array([10000.0]), 5000)
    assert list(kept["on_ms"]) == [0.0, 20000.0, 30000.0]     # 5000 is exactly 5000 away: dropped
    big = E.mark_large(ev, 1 / 3, by=("group",))
    assert list(big["large"]) == [False, False, True, True]


# ----------------------------------------------------------------------------- LFP

def test_read_continuous_places_records_and_marks_gaps(tmp_path):
    x = (np.arange(4 * 1024) % 100).astype(">i2")
    p = tmp_path / "100_CH1.continuous"
    _write_continuous(p, x, skip=(2,))
    y = L.read_continuous(p)
    assert y.shape == (4 * 1024,)
    assert np.isnan(y[2048:3072]).all()
    np.testing.assert_allclose(y[:2048], x[:2048].astype(np.float32) * np.float32(0.195))
    np.testing.assert_allclose(y[3072:], x[3072:].astype(np.float32) * np.float32(0.195))


def test_cache_one_sample_per_ms_and_never_overwritten(tmp_path):
    b = Block(tmp_path, "A1", "2030_01_01", "001")
    rn = b.path / "oe_files" / "sess" / "Record Node 101"
    rn.mkdir(parents=True)
    fs = 20000
    t = np.arange(10 * 1024) / fs
    for ch in (1, 2):
        sig = (1000 * np.sin(2 * np.pi * 5 * t) * ch).astype(">i2")
        _write_continuous(rn / f"100_CH{ch}.continuous", sig, bitvolts=1.0)
    p = L.build_cache(b, n_channels=2, fs=1000, log=lambda *_: None)
    x, ok = L.load(b, 2, 1000)
    assert x.shape == (2, 512) and ok.all()
    # 5 Hz sine survives the decimation (amplitude within 2%, away from the edges)
    assert abs(np.abs(x[0, 100:400]).max() - 1000) < 20
    m = p.stat().st_mtime_ns
    L.build_cache(b, n_channels=2, fs=1000)
    assert p.stat().st_mtime_ns == m
    assert json.loads(p.with_suffix(".json").read_text())["fs"] == 1000


# ----------------------------------------------------------------------------- peri-event

def test_epochs_recover_an_impulse_exactly():
    n = 10000
    x = np.zeros(n, np.float32)
    on = np.array([2000.0, 5000.4, 8000.0])
    for k in np.round(on).astype(int):
        x[k + 50] = 7.0                                      # a deflection 50 ms after each onset
    ok = np.ones(n, bool)
    ok[7900:7950] = False                                     # the third window touches a gap
    tr = P.epochs(x, ok, on, 500, baseline_ms=None)
    assert tr.shape == (2, 1001)
    m, e = P.mean_sem(tr)
    assert m[500 + 50] == 7.0 and np.count_nonzero(m) == 1 and e.max() == 0


def test_epochs_baseline_and_rejection():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (2, 20000)).astype(np.float32) + 100.0
    tr = P.epochs(x, np.ones(20000, bool), [3000.0, 6000.0, 9000.0], 1000, (-300, -100))
    assert tr.shape == (3, 2, 2001)
    t = np.arange(-1000, 1001)
    assert np.allclose(tr[..., (t >= -300) & (t < -100)].mean(-1), 0, atol=1e-4)
    noisy = np.vstack([rng.normal(0, 1, (10, 50)), rng.normal(0, 20, (1, 50))])
    assert len(P.reject_by_sd(noisy, 5)) == 10


def test_psth_counts_exact_bins():
    fs = 20000.0
    on = np.array([100000.0, 300000.0])
    spikes = np.sort(np.r_[on + 0.0005 * fs, on + 0.0155 * fs, on - 0.0105 * fs])   # +0.5 ms, +15.5 ms, -10.5 ms
    c, centres = P.psth_counts(spikes, on, 0.05, 0.01, fs)
    assert c.shape == (2, 10)
    assert list(np.nonzero(c[0])[0]) == [3, 5, 6]            # bins [-20,-10), [0,10), [10,20) ms
    m, e = P.rate_curve(c, 0.01, sd_bins=0.0001)
    assert np.isclose(m.sum(), 3 / 0.01)


def test_event_rate_around():
    r, c = P.event_rate_around(np.array([100.0, 1100.0, 1200.0]), np.array([1000.0]), 500, 250)
    assert r.shape == (1, 4) and np.isclose(r[0].sum() * 0.25, 2)


# ----------------------------------------------------------------------------- spectral

def test_runs_and_window_psd_scale():
    assert S.runs(np.array([0, 1, 1, 1, 0, 1, 0], bool), 1) == [(1, 4)]
    fs, n = 1000, 60000
    t = np.arange(n) / fs
    x = np.vstack([np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 40 * t)]).astype(np.float32) * 10
    sp = S.SpectrumParams(win_ms=2000, step_ms=1000)
    psd, nwin, _, _ = S.window_spectra(x, [(0, 600)], 100, np.ones(2) * 100, sp, ("all",))
    f = S.freqs(2000)
    assert nwin["all"] == 59
    # Parseval: integrated one-sided PSD = variance (10**2 / 2) of each sine
    assert np.allclose(psd["all"].sum(1) * (f[1] - f[0]), 50, rtol=0.02)
    assert f[np.argmax(psd["all"][0])] == 10 and f[np.argmax(psd["all"][1])] == 40


def test_clean_and_still_window_sets():
    fs, n = 1000, 20000
    x = np.random.default_rng(1).normal(0, 1, (1, n)).astype(np.float32)
    sp = S.SpectrumParams(win_ms=500, step_ms=250, margin_ms=300, still_dps=5)
    busy = S.busy_mask(n, [(10000, 10050)])
    head = np.zeros(n, np.float32)
    head[15000:15020] = 50
    hmax = S.head_window_max(head, 500, 300)
    psd, nwin, mov, _ = S.window_spectra(x, [(0, 200)], 100, np.ones(1) * 10, sp, ("all", "clean", "still"),
                                         busy, hmax, head)
    assert nwin["all"] == 79
    assert nwin["clean"] < nwin["all"] and nwin["still"] < nwin["clean"]
    assert 0 < mov < 0.1


def test_head_speed_per_ms_fills_forward():
    h = I.head_speed_per_ms(np.array([0.0, 16.7, 33.3]), np.array([1.0, 2.0, 3.0]), 60)
    assert h[0] == 1 and h[16] == 1 and h[17] == 2 and h[49] == 3 and np.isnan(h[51])


# ----------------------------------------------------------------------------- config, runs

def test_config_defaults_and_typos(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("experiments_root: /x\nanimal: A\nblocks: {'2030_01_01': ['001']}\n"
                 "analyses:\n  saccade_lfp: {channels: [3]}\n")
    cfg = C.load(p)
    assert cfg["analyses"]["saccade_lfp"]["channels"] == [3]
    assert cfg["analyses"]["saccade_lfp"]["band"] == [1, 40]
    p.write_text(p.read_text() + "  saccade_psth: {sort_tagg: x}\n")
    with pytest.raises(AnalysisError, match="sort_tagg"):
        C.load(p)


def test_run_folder_is_never_overwritten(tmp_path):
    cfg = {"experiments_root": str(tmp_path), "animal": "A", "results_root": None}
    d = run_dir(cfg, "saccade_lfp", "t", date="2030-01-01")
    assert d == tmp_path / "A" / "_analysis" / "ephys_analysis" / "saccade_lfp" / "2030-01-01_t"
    r = Run(d, "saccade_lfp", cfg, {"x": 1})
    r.path("a.txt").write_text("1")
    r.count(n=3)
    out = r.finish("hello")
    m = json.loads((out / "run_manifest.json").read_text())
    assert m["counts"]["n"] == 3 and "a.txt" in m["outputs"] and m["git"]["commit"]
    with pytest.raises(AnalysisError):
        run_dir(cfg, "saccade_lfp", "t", date="2030-01-01")
    with pytest.raises(FileExistsError):
        Run(d, "saccade_lfp", cfg, {})
