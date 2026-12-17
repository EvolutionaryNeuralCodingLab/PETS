# Recipes: rebuild the spectral-state report

Run everything from the PETS repository with the `eye_repo_mac` environment. Each step reads only from the blocks and never writes to them.

## Before you start

**You need**
- The data drive mounted at `/Volumes/Data` (blocks under `/Volumes/Data/Nimrod/experiments/PV_210/2026_12_03/`).
- `~/miniforge3/envs/eye_repo_mac` (numpy, scipy, pandas, matplotlib).
- About 1.5 GB free for the LFP cache.

Go to the repository:

```bash
cd ~/Projects/PETS
```

Set the Python to use:

```bash
PY=~/miniforge3/envs/eye_repo_mac/bin/python
```

**Caches**
- Intermediate results go to `outputs/talk_2026_12_07/cache/`. Each step reuses its cache unless told to recompute (`--force`).
- To rebuild from nothing, delete that folder first. The LFP step then takes about 17 min with six blocks in parallel (about 40 min in series). Steps 2–5 together took under 10 min on 2026-12-07.

## 1. LFP at 1 kHz: all 32 channels, one file per block

Builds `cache/lfp1k_<block>.npz`; a block whose file already exists is skipped. Run the six blocks in parallel:

```bash
for b in 013 015 016 017 018 019; do $PY development/ephys_analysis/talk_figures/lfp_common.py $b & done; wait
```

Or in series:

```bash
$PY development/ephys_analysis/talk_figures/lfp_common.py
```

## 2. States and 2 s spectra: Figures 1, 2, 3, S2 and the first band table

`--force` recomputes `cache/state_spectra.npz`.

```bash
$PY development/ephys_analysis/talk_figures/state_spectra.py --ch 17 18 --force
```

Writes to `outputs/talk_2026_12_07/spectral/`:
- `states_timeline_block016.png`
- `psd_{saccade,pupil}_ch{17,18}.png`
- `psd_{saccade,pupil}_all_channels.png`
- `epochs_summary.csv`
- `bands.csv`

## 3. Controls, raw reference: Figure S1

No saccade within 300 ms, the head still, and the head-movement reference.

```bash
$PY development/ephys_analysis/talk_figures/state_spectra_head.py --force
```

Writes to `spectral/head_check/`:
- `head_{saccade,pupil}_ch{17,18}.png`
- `head_{saccade,pupil}_all_channels.png`
- `bands_ch17.csv`

## 4. Controls, common-average reference: Figures 4, 5, 6

```bash
$PY development/ephys_analysis/talk_figures/state_spectra_head.py --ref car --force
```

Writes the same files to `spectral/head_check_car/`.

## 5. Gather the report

Copies the chosen figures and tables into `spectral/report/` under their report names. It overwrites those copies and leaves `caption.md` and `recipes.md` alone.

```bash
$PY development/ephys_analysis/talk_figures/make_spectral_report.py
```

## 6. The 5-slide deck (optional)

Builds `spectral_states_PV210_d3.pptx` from the figures in this folder. Each slide has a title, a one-line takeaway and the figure; the explanation is in the speaker notes. It needs Node and `pptxgenjs`; on 2026-12-07 these were Node 26 from `~/.channels/` and `pptxgenjs` installed with `npm install pptxgenjs` into a scratch folder. `SKILL` is the folder of the Claude pptx skill, used only for `scripts/apply_theme.js`.

```bash
NODE_PATH=<scratch>/node_modules SKILL=<pptx skill dir> REPORT=outputs/talk_2026_12_07/spectral/report node development/ephys_analysis/talk_figures/make_spectral_deck.js
```

The deck uses figures 1, 2, 4, 5 and 6. Slide notes are written in the script.

## Which file comes from which step

| Report file | Step | Source |
|---|---|---|
| `fig1_state_definition_block016.png` | 2 | `spectral/states_timeline_block016.png` |
| `fig2_saccade_states_ch17.png` | 2 | `spectral/psd_saccade_ch17.png` |
| `fig3_pupil_states_ch17.png` | 2 | `spectral/psd_pupil_ch17.png` |
| `fig4_saccade_states_controls_ch17_CAR.png` | 4 | `spectral/head_check_car/head_saccade_ch17.png` |
| `fig5_saccade_states_controls_all_channels_CAR.png` | 4 | `spectral/head_check_car/head_saccade_all_channels.png` |
| `fig6_pupil_states_controls_ch17_CAR.png` | 4 | `spectral/head_check_car/head_pupil_ch17.png` |
| `figS1_saccade_states_controls_ch17_raw_reference.png` | 3 | `spectral/head_check/head_saccade_ch17.png` |
| `figS2_saccade_states_all_channels_2s_windows.png` | 2 | `spectral/psd_saccade_all_channels.png` |
| `table_epochs_per_block.csv` | 2 | `spectral/epochs_summary.csv` |
| `table_bands_2s_windows.csv` | 2 | `spectral/bands.csv` |
| `table_bands_controls_ch17_CAR.csv` | 4 | `spectral/head_check_car/bands_ch17.csv` |
| `table_bands_controls_ch17_raw_reference.csv` | 3 | `spectral/head_check/bands_ch17.csv` |

## Parameters

They are set at the top of each script.

| Parameter | Value | Where |
|---|---|---|
| blocks | 013, 015, 016, 017, 018, 019 | `lfp_common.BLOCKS` |
| state grid | 100 ms | `state_spectra.DT` |
| saccade-rate smoothing | Gaussian σ 1 s | `state_spectra.block_states` |
| both eyes tracked | smoothed tracked fraction (σ 2 s) > 0.9 | `state_spectra.block_states` |
| pupil | right eye `major_ax`, gaps ≤ 0.5 s filled, Gaussian σ 0.5 s, z per block | `state_spectra.block_states` |
| state thresholds | 30th / 70th percentile per block | `state_spectra.LO_P`, `HI_P` |
| minimum epoch | > 3 s | `state_spectra.MIN_DUR_MS` |
| strike exclusion | ±10 s | `state_spectra.block_states` |
| 2 s spectra | 2000 ms Hann window, 1000 ms step, reject peak > 8 × robust sd | `state_spectra.WIN`, `STEP`, `_psd_windows` |
| control spectra | 500 ms Hann window, 250 ms step | `state_spectra_clean.WIN`, `STEP` |
| saccade-free margin | 300 ms around onset–offset | `state_spectra_clean.MARGIN` |
| head still / moving | < 5 °/s (window ± 300 ms) / peak > 20 °/s | `state_spectra_head.STILL`, `MOVING` |
| CAR | mean of all channels except 7, 8, 25 | `state_spectra_head.CAR_EXCLUDE` |
| bands | δ 1–4 (2 s only), θ 4–8, α 8–13, β 13–30, γ 30–80, high γ 80–200 Hz | `state_spectra.BANDS`, `state_spectra_clean.BANDS` |

## Check that a rebuild matches

The report's numbers should come back exactly, because nothing in the analysis is random. This was checked on 2026-12-07: a rebuild of steps 2–5 from deleted caches gave identical band tables.

To check a rebuild yourself, save the report's tables first:

```bash
mkdir -p /tmp/spectral_before && cp outputs/talk_2026_12_07/spectral/report/table_*.csv /tmp/spectral_before/
```

Then run steps 2–5, and compare:

```bash
for f in /tmp/spectral_before/*.csv; do diff -q "$f" "outputs/talk_2026_12_07/spectral/report/$(basename "$f")" && echo "same: $(basename "$f")"; done
```

## Code version

The scripts are in `development/ephys_analysis/talk_figures/`. They are **not committed** as of 2026-12-07 (repository HEAD `04fce91`). Commit them before relying on these recipes later.
