# Eye-defined states in the LFP spectrum: PV_210, day 3

Report for the 2026-12-07 lab talk. Written 2026-12-07. The commands that rebuild every file here are in `recipes.md`.

## The question

Do periods defined only from the eyes show up in the LFP spectrum? Two eye measures were used:

1. **Saccade rate:** *quiet* (few saccades) against *active* (many saccades).
2. **Pupil diameter:** *small* against *large*.

## The answer, in short

**Saccade rate: yes.** Active periods have more power above ~13 Hz and less power at 4–8 Hz (theta) than quiet periods.

| Band | Change in active periods (ch 17, all controls applied) |
|---|---|
| θ 4–8 Hz | about −1 dB |
| γ 30–80 Hz | about +1 dB |
| high γ 80–200 Hz | about +1.4 dB |

- Every one of the 6 blocks goes the same way.
- The difference holds after removing every stretch near a saccade, after removing every stretch with head movement, and after re-referencing to the common average.
- With the common average, the pattern (theta down, gamma up) is on most of the 32 channels.
- Head movement on its own changes the spectrum differently: it *raises* theta. So the state difference is not explained by head movement.

**Pupil: weak.** Large-pupil periods differ from small-pupil ones by only about −0.6 dB in theta and +0.15–0.2 dB in gamma. The gamma difference is no longer consistent across blocks once head movement is removed (p = 0.09).

Read this as a description of one animal on one day, with blocks as the n. It is not yet a finding about lizards in general (see *Limits*).

## Data used

**Recording**
- Animal PV_210, day 3, recorded 2026-12-03.
- Blocks 013, 015, 016, 017, 018 and 019, under `/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03/block_NNN/`.
- Each block is 31–35 min.
- Block 012 has no saccade table (it was reset by the sync run), and block 014 has none either (3.4 min). Both are left out.

**Inputs per block**

| What | File | Used as |
|---|---|---|
| LFP | `oe_files/*/Record Node */*_CH{1..32}.continuous` (Open Ephys legacy format, 20 kHz) | µV via `bitVolts`. Channel numbers are Open Ephys numbers, not probe positions. |
| Time axis | `analysis/final_sync_df.csv` (`ms_axis` = Open Ephys sample / 20) | Every signal is placed on this axis. Arena frame → ms goes through this table. |
| Saccades | `analysis/saccades/saccade_events.csv` | Rows with `bad_detections` are dropped. A concurrent pair (same `Main`) counts as **one** event; monocular saccades count once each. |
| Eye tracking | `analysis/{left,right}_eye_data_raw_verified.csv` (via `resolve_eye_csv`) | `k_phi` (both eyes) tells whether an eye was tracked. `major_ax` of the **right** eye is the pupil (the left pupil is noisy on the old DLC model). |
| Strikes | `load_block_events(..., camera="top")` in `event_clips.py` | ±10 s around every strike is excluded (the strike artifact reaches millivolts). 11 strikes in these blocks; 017 has none. |
| Head IMU | `imu/Recording_*.csv`, `Gyro Vec` column | Head angular speed \|gyro\| in °/s. Row *k* = arena frame *k* (one row per arena TTL); the IMU's own clock is 20–30 s off and is not used. |

Nothing was written to the blocks.

**Saccade events and thresholds per block**

| Block | Saccade events | 30th / 70th pct. saccade rate [1/s] | 30th / 70th pct. pupil [z] | Strikes |
|---|---|---|---|---|
| 013 | 655 | 0.00 / 0.15 | −0.40 / 0.30 | 2 |
| 015 | 869 | 0.00 / 0.37 | −0.48 / 0.39 | 2 |
| 016 | 1232 | 0.00 / 0.47 | −0.44 / 0.44 | 3 |
| 017 | 640 | 0.00 / 0.35 | −0.46 / 0.33 | 0 |
| 018 | 835 | 0.00 / 0.40 | −0.34 / 0.41 | 2 |
| 019 | 899 | 0.01 / 0.41 | −0.08 / 0.45 | 2 |

The 30th percentile of saccade rate is close to zero in every block. So "quiet" in practice means **no saccade for at least a few seconds**.

## Algorithm

### Step 1. LFP at 1 kHz (`lfp_common.build_cache`)
1. Each channel is read record by record and placed at its timestamp.
2. It is downsampled 20 kHz → 1 kHz with `scipy.signal.resample_poly(x, 1, 20)` (polyphase FIR with a built-in anti-alias filter).
3. Sample *k* then sits at *k* ms on `ms_axis`.
4. Missing records would be marked bad. There were none in these 6 blocks.

### Step 2. State traces on a 100 ms grid (`state_spectra.block_states`)

**Excluded everywhere**
- ±10 s around each strike.
- LFP gaps (none in practice).
- In total, 96.8–100% of each block stays usable.

**Saccade rate**
1. Event onsets are counted in 100 ms bins.
2. The counts are smoothed with a Gaussian, σ = 1 s, in events/s.
3. The rate is set to *missing* wherever either eye was untracked: both eyes need a finite `k_phi` within 100 ms, and the smoothed tracked fraction (σ = 2 s) must be > 0.9. Otherwise a tracking loss would look like "no saccades".
4. The rate is usable over 76% of block 013 and 92–98% of the other blocks.

**Pupil**
1. Right-eye `major_ax` is interpolated onto the grid. Gaps > 0.5 s stay missing.
2. It is smoothed with a normalised Gaussian (σ = 0.5 s) that ignores missing samples.
3. It is z-scored per block.

**States**
- Per block, over usable bins only, the 30th and 70th percentiles are found:
  - low state (quiet / small pupil) = trace ≤ 30th percentile;
  - high state (active / large pupil) = trace ≥ 70th percentile.
- A stretch only counts if it stays in the state for **more than 3 s** (more than 30 consecutive bins). These stretches are the *epochs*.
- Epochs over the 6 blocks:

  | State | Total time | Epochs per block |
  |---|---|---|
  | quiet | 50.3 min | 49–65 |
  | active | 39.7 min | 58–94 |
  | small pupil | 48.4 min | 42–56 |
  | large pupil | 48.2 min | 44–63 |

  Per-block counts and durations are in `table_epochs_per_block.csv`.

### Step 3. Spectra in 2 s windows (Figures 2, 3, S2; `state_spectra.py`)
1. Each epoch is cut into 2 s windows with a 1 s step. Each window is demeaned and Hann-windowed.
2. Each window gets a one-sided periodogram in µV²/Hz. Resolution is 0.5 Hz; the figures show 1–200 Hz.
3. A window is dropped on a channel when its peak |x| exceeds 8 × that channel's robust sd. The robust sd is 1.4826 × MAD, computed on every 50th sample of the block.
4. Per block and state, the surviving windows are averaged.
5. Across blocks:
   - the state spectra are geometric means;
   - the difference is 10·log10(high / low) per block, then mean ± sem over the 6 blocks;
   - the band value is 10·log10 of the ratio of mean power inside each band.

### Step 4. Controls in 0.5 s windows (Figures 4–6, S1; `state_spectra_head.py`)
1. The same epochs are cut into 0.5 s Hann windows with a 0.25 s step (2 Hz resolution; the figures show 4–200 Hz, so delta is not resolved).
2. **no saccade within 300 ms:** a window is kept only if no saccade, from onset to offset, either eye, falls inside it or within 300 ms on either side.
3. **… and head still:** a window is also kept only if head speed stays below 5 °/s everywhere from 300 ms before it to 300 ms after it. Windows outside the IMU's coverage are dropped.
   - The head is nearly always still: the median speed is 0.2–0.6 °/s per block.
   - "Moving" for the head bar chart means a peak above 20 °/s inside the window.
4. **Reference, head moving vs still:** over the whole block (strikes excluded), windows whose head peak exceeds 20 °/s are compared with saccade-free, head-still windows.
   - Saccades are allowed in the moving windows, because head movements almost never come without one: requiring none left 0–8 windows per block.
   - This line shows what head movement alone does to the spectrum.
5. **Common-average reference (CAR):** before anything else, every channel minus the mean of all channels except 7, 8 and 25.
   - Those three carry a sharp artifact locked to saccade onset and a large broadband increase with movement, so they are kept out of the average.
   - CAR removes whatever all channels share: volume-conducted signal, reference noise, and much of any muscle signal.
6. Windows kept over the 6 blocks:

   | State | No saccade within 300 ms | … and head still |
   |---|---|---|
   | quiet | 11,578 | 9,866 |
   | active | 3,877 (of 8,917 in all) | 2,998 |
   | small pupil | 9,378 | 8,009 |
   | large pupil | 8,596 | 7,208 |

### Statistics
- Blocks are the n (6). Each band uses a two-sided Wilcoxon signed-rank test on the 6 per-block dB values.
- With n = 6, the smallest possible p is 0.031, reached when all 6 blocks go the same way. **p = 0.03 here means "all 6 blocks agree"**, nothing more.
- No correction across the 5–6 bands or the 32 channels.

### The channel
- **Ch 17** is the channel with the clearest saccade-triggered LFP response: highest peak |mean|/sem over 0–500 ms, and the same shape in every block (median r = 0.78). See `../../lfp/saccade_filter_tuning/channel_pick.png`.
- Ch 18 gives the same results, within a few tenths of a dB (`ch18` files in the source folders).

## Figures

### Figure 1: `fig1_state_definition_block016.png`. How the states are defined
**What it shows:** one block (016), the whole 31 min.
- **Top:** the smoothed saccade rate (black) with one tick per saccade event. Dashed lines are the 30th (blue) and 70th (orange) percentiles. Blue spans are quiet epochs and orange spans are active epochs, each held > 3 s. Grey marks excluded time: strikes ±10 s and tracking loss.
- **Bottom:** the same for the right pupil (z).
- In this block, active and large-pupil periods gather in the second half. That is not the general rule: across blocks, the share of active time in the second half is 0.70, 0.45, 0.76, 0.33, 0.38 and 0.19 (blocks 013–019). The states are not one early-vs-late split (see *Limits*).

**Recipe**
1. `state_spectra.block_states("016", ...)`, exactly as in Step 2.
2. The plot is `state_spectra.fig_timeline("016")`.

### Figure 2: `fig2_saccade_states_ch17.png`. Saccade rate: active vs quiet, ch 17, 2 s windows
**What it shows**
- **Left:** the spectrum in each state. Thin lines are blocks; the thick line is the geometric mean.
- **Middle:** active vs quiet in dB, with blocks in grey and mean ± sem in black.
- **Right:** the same per band. Dots are blocks; numbers are Wilcoxon p.
- This is the first-pass analysis, with no controls. It is the only one that shows delta.

| Band | δ 1–4 | θ 4–8 | α 8–13 | β 13–30 | γ 30–80 | high γ 80–200 |
|---|---|---|---|---|---|---|
| active vs quiet [dB] | −0.58 | +0.25 | +0.38 | +0.70 | +1.49 | +2.05 |
| p (6 blocks) | 0.09 | 0.22 | 0.03 | 0.03 | 0.03 | 0.03 |

Part of this mixes in the saccades themselves. Figure 4 removes them.

**Recipe**
1. Steps 1–3 on ch 17, raw reference.
2. Plot with `state_spectra.fig_psd(psd, meta, "saccade", 17)`.
3. The numbers are in `table_bands_2s_windows.csv` (rows `state = saccade, ch = 17`, with per-block columns).

### Figure 3: `fig3_pupil_states_ch17.png`. Pupil: large vs small, ch 17, 2 s windows
**What it shows:** laid out as Figure 2.

| Band | δ 1–4 | θ 4–8 | α 8–13 | β 13–30 | γ 30–80 | high γ 80–200 |
|---|---|---|---|---|---|---|
| large vs small pupil [dB] | −0.53 | −0.14 | 0.00 | +0.11 | +0.28 | +0.29 |
| p | 0.03 | 0.31 | 0.84 | 0.56 | 0.03 | 0.06 |

The spectra of the two states are almost on top of each other.

**Recipe**
1. As Figure 2, with `"pupil"` in place of `"saccade"`.
2. The numbers are in `table_bands_2s_windows.csv` (rows `state = pupil, ch = 17`).

### Figure 4: `fig4_saccade_states_controls_ch17_CAR.png`. The main result: active vs quiet with all controls, ch 17
**What it shows:** the most controlled version, and the one to show.
- **Left:** active vs quiet, mean ± sem over blocks, for:
  - windows with no saccade within 300 ms (grey);
  - … and the head still (black);
  - the reference, head moving vs still (purple, dashed).
- **Middle:** the per-band values for both window sets.
- **Right:** the share of windows with the head moving (> 20 °/s) in each state. Quiet: 0% in 5 blocks. Active: 20–37%.

| Band (CAR) | θ 4–8 | α 8–13 | β 13–30 | γ 30–80 | high γ 80–200 |
|---|---|---|---|---|---|
| no saccade [dB] | −1.19 | −0.22 | +0.35 | +1.17 | +1.51 |
| no saccade + head still [dB] | **−1.07** | −0.26 | **+0.36** | **+1.04** | **+1.40** |
| p (head still) | 0.03 | 0.06 | 0.03 | 0.03 | 0.03 |
| reference: head moving vs still [dB] | **+0.92** | +0.15 | +0.19 | +1.07 | +1.54 |

**How to read it**
- Removing the head-moving windows changes the result by about 0.1 dB.
- Head movement raises gamma too, but it *raises* theta, while the active state *lowers* it. The two patterns are different.

**Recipe**
1. Step 1. Then CAR: subtract the mean of channels 1–32 except 7, 8 and 25.
2. Steps 2 and 4 on ch 17.
3. `state_spectra_head.py --ref car`; plot with `fig_check(psd, counts, ref, "saccade", 17)`.
4. The numbers are in `table_bands_controls_ch17_CAR.csv`.

### Figure 5: `fig5_saccade_states_controls_all_channels_CAR.png`. The same on every channel
**What it shows:** active vs quiet in dB, mean over blocks, channel × frequency, CAR, in three panels:
1. no saccade within 300 ms;
2. … and the head still;
3. the reference, head moving vs still.

**How to read it**
- With the head still, most channels show the same tilt: blue (lower) at 4–8 Hz and red (higher) above ~25 Hz. It is strongest on channels 9–13 and 17–18.
- Channels 7, 8 and 25 behave differently: a large increase at low frequency. Head movement alone (panel 3) lights up channels 7–8, 14–16 and 25–27 across all frequencies, and raises theta everywhere.

**Recipe:** as Figure 4, all channels; `fig_channels(psd, ref, "saccade")`.

### Figure 6: `fig6_pupil_states_controls_ch17_CAR.png`. Pupil with all controls, ch 17
**What it shows:** laid out as Figure 4.

| Band (CAR) | θ 4–8 | α 8–13 | β 13–30 | γ 30–80 | high γ 80–200 |
|---|---|---|---|---|---|
| no saccade + head still [dB] | −0.60 | −0.34 | −0.14 | +0.14 | +0.18 |
| p | 0.03 | 0.16 | 0.56 | 0.09 | 0.09 |

- The pupil effect points the same way as the saccade effect (theta down, gamma up) but is several times smaller, and only theta agrees in all 6 blocks.
- The head moves a little more in large-pupil periods: 6–15% of windows against 2–10% (block 019 aside, where the IMU does not fit).

**Recipe:** as Figure 4 with `"pupil"`.

### Figure S1: `figS1_saccade_states_controls_ch17_raw_reference.png`. Figure 4 without CAR
**What it shows:** the same controls on the raw (single-ended) signal.

| Band (raw) | θ 4–8 | α 8–13 | β 13–30 | γ 30–80 | high γ 80–200 |
|---|---|---|---|---|---|
| no saccade + head still [dB] | −0.83 | −0.11 | +0.50 | +1.04 | +1.46 |
| reference: head moving vs still [dB] | +1.42 | +0.73 | +0.61 | +1.20 | +1.66 |

It agrees with Figure 4, so the result does not depend on the reference.

**Recipe:** `state_spectra_head.py` (no `--ref`); the numbers are in `table_bands_controls_ch17_raw_reference.csv`.

### Figure S2: `figS2_saccade_states_all_channels_2s_windows.png`. First pass on every channel
**What it shows**
- **Left:** active vs quiet [dB], channel × frequency, 2 s windows, raw reference, no controls.
- **Right:** the mean divided by the sem over blocks.

Without controls, channels 7–8 and 25 dominate below 30 Hz. Kept for completeness; Figure 5 supersedes it.

**Recipe:** `state_spectra.fig_all_channels(psd, "saccade")`.

## Tables
| File | Contents |
|---|---|
| `table_epochs_per_block.csv` | per block and state: number of epochs, seconds, number of 2 s windows |
| `table_bands_2s_windows.csv` | Figures 2–3: dB per band for ch 17 and 18, mean, min, max, p, and each block's value |
| `table_bands_controls_ch17_CAR.csv` | Figures 4 and 6: dB per band, ch 17, CAR. `windows = clean` is no saccade; `still` is also head still; `head_ref` is head moving vs still |
| `table_bands_controls_ch17_raw_reference.csv` | Figure S1: the same without CAR |

## Limits: read before presenting
1. **One animal, one day, n = 6 blocks.** The blocks are consecutive recordings, not independent animals. p = 0.03 is the floor for n = 6, and there is no correction across bands.
2. **State and task phase are not separated.** Within a block, states come in long stretches (Figure 1) that may line up with what the arena was showing (bugs on or off) or with the hunt. Slow drift alone is unlikely to explain it: active time sits mostly late in blocks 013 and 016 but mostly early in 015, 017, 018 and 019 (share in the second half: 0.70, 0.45, 0.76, 0.33, 0.38, 0.19), yet all 6 blocks show the same spectral difference. Bugs-on vs off was not controlled.
3. **Saccade responses can outlast the 300 ms cut.** The saccade-triggered LFP lasts ~600 ms. A cut of 600–1000 ms would close this off, at the cost of fewer active windows.
4. **Head movement is rotation only.** Only angular speed is used. Body translation (accelerometer) was not used.
5. **Block 019's IMU file does not fit the block.** It covers only the first half, its clock starts before block 016, and in 019's quiet periods the head is "moving" 24% of the time (0% in every other block). Its head-still windows are few (143 quiet). Without 019, the head-still result is the same (ch 17 γ +0.9 to +1.5 dB in all 5 blocks).
6. **Pupil is the right eye only, and pupil also follows light.** Screen and arena brightness changes move the pupil without any change of state.
7. **Channels are Open Ephys numbers, not positions.** Nothing here says where on the probe the effect is largest.
8. **Delta (1–4 Hz)** is only measured in the 2 s windows, before any control.

## Code
In `~/Projects/PETS/development/talk_figures/`; **not committed** as of this report (repository HEAD `04fce91`). The LFP cache and all outputs are under `~/Projects/PETS/outputs/talk_2026_12_07/` (gitignored).

| Script | Does |
|---|---|
| `lfp_common.py` | loaders (LFP, saccades, eye traces, strikes, head IMU); builds the 1 kHz cache |
| `state_spectra.py` | state definitions, 2 s spectra, Figures 1–3 and S2 |
| `state_spectra_clean.py` | first saccade-free check (0.5 s windows); its constants are reused by the next script |
| `state_spectra_head.py` | saccade-free + head-still controls, the head reference, `--ref car`; Figures 4–6 and S1 |
| `make_spectral_report.py` | copies the final figures and tables into this folder |
