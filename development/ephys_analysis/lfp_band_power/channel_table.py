"""A characteristics table for every recorded channel: which look like local field potential and
which look like noise that grows with movement (a possible EMG reference). Preliminary, 2026-12-21.

Per channel and block, then the median over blocks:
- rsd_uv: robust SD of the raw 1 kHz signal (1.4826 x MAD).
- lf_db, hg_db: power 1-30 Hz and 80-200 Hz (Welch, 2 s), dB re 1 uV^2.
- hg_minus_lf_db: how much of the power sits in high frequencies.
- line50_db: power at 50 Hz over the mean of 45-48 and 52-55 Hz.
- r_lf_median: median correlation of this channel's 1-30 Hz signal with every other channel's.
- r_hg_head: Spearman correlation of 80-200 Hz power with head angular speed, both in 1 s bins
  (blocks with a full IMU only). High = noise that grows with movement.
- sacc_hg_jump_db: 80-200 Hz power 0-100 ms after saccade onset, dB re -600..-300 ms.

Run: python development/ephys_analysis/lfp_band_power/channel_table.py --config <yaml> --out <dir>
Reads only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.stats import spearmanr

from eye_tracking_system_tools.ephys_analysis import events as E
from eye_tracking_system_tools.ephys_analysis import imu as I
from eye_tracking_system_tools.ephys_analysis import lfp as L
from eye_tracking_system_tools.ephys_analysis.blocks import blocks_from_config


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("lfp_fs", 1000)
    cfg.setdefault("n_channels", 32)
    fs, nch = cfg["lfp_fs"], cfg["n_channels"]
    sos_lf = butter(3, [1, 30], btype="band", fs=fs, output="sos")
    sos_hg = butter(3, [80, 200], btype="band", fs=fs, output="sos")
    rows = []
    for b in blocks_from_config(cfg):
        x, ok = L.load(b, nch, fs)
        n = x.shape[1]
        x = np.where(ok[None], x, 0).astype(np.float64)
        rsd = L.robust_sd(x, ok)
        lf = sosfiltfilt(sos_lf, x, axis=1)[:, ok][:, ::10]
        r = np.corrcoef(lf)
        np.fill_diagonal(r, np.nan)
        hg = np.abs(hilbert(sosfiltfilt(sos_hg, x, axis=1), axis=1)) ** 2
        hs = I.head_speed(b, "ms_axis", require_full=True)
        head = I.head_speed_per_ms(*hs, n) if hs is not None else None
        sac = E.saccade_events(b)
        on = sac["on_ms"].to_numpy(int)
        on = on[(on > 1000) & (on < n - 1000)]
        nb = n // 1000
        for c in range(nch):
            f, p = welch(x[c, ok], fs=fs, nperseg=2 * fs)
            band = lambda lo, hi: 10 * np.log10(p[(f >= lo) & (f <= hi)].mean())
            line = 10 * np.log10(p[np.argmin(abs(f - 50))] /
                                 p[((f >= 45) & (f <= 48)) | ((f >= 52) & (f <= 55))].mean())
            rh = np.nan
            if head is not None:
                hb = np.nanmean(head[:nb * 1000].reshape(nb, 1000), 1)
                gb = hg[c, :nb * 1000].reshape(nb, 1000).mean(1)
                okb = ok[:nb * 1000].reshape(nb, 1000).all(1) & np.isfinite(hb)
                rh = spearmanr(gb[okb], hb[okb]).statistic
            post = np.mean([hg[c, t:t + 100].mean() for t in on])
            pre = np.mean([hg[c, t - 600:t - 300].mean() for t in on])
            rows.append(dict(block=b.block, ch=c + 1, rsd_uv=rsd[c], lf_db=band(1, 30), hg_db=band(80, 200),
                             line50_db=line, r_lf_median=np.nanmedian(r[c]), r_hg_head=rh,
                             sacc_hg_jump_db=10 * np.log10(post / pre)))
        print(b.name, flush=True)
    d = pd.DataFrame(rows)
    d["hg_minus_lf_db"] = d["hg_db"] - d["lf_db"]
    t = d.drop(columns="block").groupby("ch").median().round(2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "channel_metrics_per_block.csv", index=False)
    t.to_csv(out / "channel_table.csv")
    print(t.to_string())


if __name__ == "__main__":
    main()
