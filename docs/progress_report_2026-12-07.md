# Progress report of 2026-12-07: what made each figure

This is the record of the analyses shown at the lab progress report on 2026-12-07 (PV_210, day 3 = `2026_12_03`). Every figure and number below can be traced to a script in this repository at the tag `progress-report-2026-12-07`, the command that ran it, and its settings.

The scripts are kept **as they ran**, not tidied:
- `development/ephys_analysis/talk_figures/` holds the analyses.
- `development/ephys_analysis/talk_figures/recovered_2026-12-06/` holds scratch scripts recovered from a session transcript; see its README.
- `development/ephys_analysis/server_batch/` and `development/ephys_analysis/arena_brightness/` hold the preprocessing.

They have day 3 and their block lists written into the code. The generalized versions are planned in Channels `data-analysis/drafts/pets-consolidation-plan-2026-12-08.md`. They will replace these scripts only after they reproduce these numbers.

**Deck:** `Progress_report_8_final.pptx`, on Nimrod's Mac in `~/Documents/Presentations/Progress reports/` (61 slides, 940 MB). The PV_210 analyses are slides 32–41; see *What the deck showed* below.
**Outputs:**
- In the repo, `outputs/talk_2026_12_07/` (gitignored).
- Copied, with the clips but without the LFP cache, to the lab drive at `PV_210/_analysis/progress_report_2026-12-07/`.
- The deck's own PV_210 pictures, exactly as embedded, are in `as_shown_in_deck/` in that folder.

## What the deck showed (slides 32–41)

Each picture was matched to the outputs byte for byte.

| Slide | Title on the slide | Picture | Made by |
|---|---|---|---|
| 32 | Electrode placement for this data | photo | (not from this code) |
| 33 | (video) | `clips/strikes_d3_eyes_ch18.mp4`: every day-3 strike, eyes + arena + LFP ch 18 | `strike_montage.py` |
| 34 | Spectrogramming the behavioural state change (first try) | an **earlier render** of `bug_appearance_lfp/bug_first_large_saccade_ch17_spectrogram_of_mean.png` (164 trials, 6 blocks). The script was re-run at 03:07 on Dec 7 and overwrote the file; the deck's own copy is `as_shown_in_deck/slide34_image64.png` | `bug_appearance_lfp.py` |
| 35 | Per-trial baseline (5 s before the bug appears) | `bug_appearance_lfp/bug_first_large_saccade_ch17.png` | `bug_appearance_lfp.py` |
| 36 | Zooming in | `bug_appearance_lfp/bug_first_large_saccade_ch17_zoom_pre2s.png` (with 35's picture) | `bug_appearance_lfp.py` |
| 37 | "The LFP trace looks dirty … maybe some pre-saccade effect" | `lfp/saccade_types_bp1_40/ch17_saccade_types_pm1s_all.png`: **all saccade sizes**, BP 1–40, ±1 s, ch 17 (2,395 / 942 / 1,242) | `saccade_lfp_types.py --all-sizes` |
| 38 | "Maybe spikes?" | `spikes/saccade_types_pm1s.png` and `spikes/saccade_types_pm5s.png` | `population_psth.py` |
| 39 | Spectral contents per state (eye movements) | `spectral/report/fig1_state_definition_block016.png` | `state_spectra.py` |
| 40 | … (eye movements and pupil) | `spectral/report/fig2_saccade_states_ch17.png` | `state_spectra.py` |
| 41 | … (eye movements and pupil) | `spectral/report/fig3_pupil_states_ch17.png` | `state_spectra.py` |

**Made but not in the final deck:**
- the peri-event saccade rate and bugs on/off plots;
- the per-block and pooled saccade LFP, and the strike LFP;
- the larger-saccade LFP versions;
- the spectral controls (CAR, head still, slides of the 5-slide spectral deck);
- the head-moving spike plots;
- the single event clips.

They stay documented below because they informed what was shown. Slide 43's "bonus" vestibular videos are older material.

Run from the repo root with `PY=~/miniforge3/envs/eye_repo_mac/bin/python`, the data drive at `/Volumes/Data`. Nothing writes into a block folder.

## Data

| | |
|---|---|
| Animal / day | PV_210, day 3, recorded 2026-12-03 |
| Blocks | **013, 015, 016, 017, 018, 019**. 012 left out: its eye data was reset by the Dec 6 sync run and it has no saccade table yet. 014 left out: 3.4 min, no saccade table |
| Time axis | `analysis/final_sync_df.csv`, `ms_axis` = Open Ephys sample / 20 |
| Saccades | `analysis/saccades/saccade_events.csv` (bad detections dropped). A concurrent pair counts as one event; L-only and R-only are their own groups. Exception: the Dec 6 scripts used right-eye onsets from `saccade_synced.csv` |
| Strikes, bugs | `arena_videos/screen_touches.csv`, `trials_data.csv` → arena frame (`frames_timestamps/top_*.csv`) → `ms_axis` (`event_clips.load_block_events`). 15 strikes on day 3 (11 in the six blocks; 017 has none) |
| LFP | 32 channels, legacy `.continuous`, 20 kHz → 1 kHz. Channel numbers are Open Ephys numbers, not probe positions |
| Head IMU | `imu/Recording_*.csv`: row *k* = arena frame *k*. The IMU's own clock is 20–30 s off and isn't used. 019's file covers only about the first half of the block |
| Spikes | Day-3 Kilosort 4 day sort, curated in Phy (`spikeSorting_day/`, tag `day_units_2026-12-07`): 7 MUA units summed |
| Code state underneath | `OERecording` fixes d43b1e6; LED-edge sync fix 87ed09e; auto-sync `development/ephys_analysis/server_batch/autosync_batch.py` (Dec 5 runs) |

## Settings used throughout the LFP figures

| Setting | Value |
|---|---|
| Larger saccades | top 30% by angular magnitude, within each block and group |
| Strike exclusion | no saccade within 10 s of a strike |
| Baseline | mean of −300..−100 ms per trial |
| Trial rejection | trial sd > 5× the median trial sd |
| Filter | zero-phase Butterworth order 3 on the whole 1 kHz block; the talk used BP 1–40 Hz |
| Channels shown | 17 (chosen by `saccade_lfp_tuning.pick_channel`) and 18 |

## Figures, scripts, counts

### Behaviour and timing

| Figure / number | Script | Command | Counts / result |
|---|---|---|---|
| `figures/peri_event_saccade_rate_d3.png` | `recovered_2026-12-06/peri.py` | `$PY …/peri.py` | 177 bug trials, 11 strikes. The rate ramps ~3 s into the strike, peaking ~5/s against ~0.25/s at baseline. Flat at bug onset |
| `figures/saccade_rate_bugs_on_off_d3.png` | `recovered_2026-12-06/survey.py` → `bars.py` | as logged | saccades/min, bugs on / off: 013 16.2/19.4 · 015 26.8/28.5 · 016 37.6/47.2 · 017 19.8/20.8 · 018 28.0/27.5 · 019 29.5/31.0 |
| Strike → OE timing; IMU witness | `recovered_2026-12-06/synccheck.py`, `bad.py`, `imu2.py` | as logged | ±1–3 arena frames (17–50 ms). IMU gyro peak within ±3 frames of the touch for 12 of 14 strikes |
| Arena camera vs OE vs eyes | `development/ephys_analysis/arena_brightness/arena_sync_check.py` (run by `autosync_batch.py --arena-check`) | | `analysis/arena_sync_check.csv` per block |

### LFP

| Figure | Script | Command | Counts |
|---|---|---|---|
| LFP cache (1 kHz, all channels) | `lfp_common.py` | `for b in 013 015 016 017 018 019; do $PY development/ephys_analysis/talk_figures/lfp_common.py $b & done; wait` | `cache/lfp1k_<block>.npz` |
| Per-block 32-channel saccade LFP, overlay, pooled heatmap | `recovered_2026-12-06/sta.py` → `plot_sta.py` → `pool.py` | as logged | right-eye onsets, n = 265–608 per block (≈2,530 in all). The random-time control is flat |
| Strike LFP ±20 s | `recovered_2026-12-06/strike_lfp.py` → `plot_strike.py` | as logged | 15 strikes (012 included) |
| Filter comparison, channel pick | `saccade_lfp_tuning.py` | `$PY development/ephys_analysis/talk_figures/saccade_lfp_tuning.py` | `lfp/saccade_filter_tuning/` (`events_used.csv`, `channel_pick.csv`) |
| **Saccade types, BP 1–40, larger saccades** | `saccade_lfp_types.py` | `$PY development/ephys_analysis/talk_figures/saccade_lfp_types.py --channels 17 18` | ±1 s, ch 17: binocular 716, L-only 284, R-only 373 (`summary.json`) |
| **Saccade types, all sizes** | same | `… --channels 17 18 --all-sizes` | ±1 s, ch 17: 2,395 / 942 / 1,242 (`summary_all.json`) |
| LFP after bug appearance | `bug_appearance_lfp.py` | `$PY development/ephys_analysis/talk_figures/bug_appearance_lfp.py --ch 17` | `bug_appearance_lfp/events_used_ch17.csv` |

### Spectral states

The full recipe, parameters and caption are in `development/ephys_analysis/talk_figures/spectral_report/recipes.md` and `caption.md` (copies of the report folder's own). In short:

| Step | Command |
|---|---|
| States and 2 s spectra | `$PY development/ephys_analysis/talk_figures/state_spectra.py --ch 17 18 --force` |
| Controls, raw reference | `$PY development/ephys_analysis/talk_figures/state_spectra_head.py --force` |
| Controls, common average | `$PY development/ephys_analysis/talk_figures/state_spectra_head.py --ref car --force` |
| Gather the report | `$PY development/ephys_analysis/talk_figures/make_spectral_report.py` |

Result:
- **Saccade-rate states:** in active periods, θ 4–8 Hz is about −1 dB, γ 30–80 about +1 dB and high γ about +1.4 dB (ch 17, all controls). The direction is the same in all 6 blocks.
- **Pupil states:** the difference is weak.

A rebuild from deleted caches gave identical band tables (checked 2026-12-07).

### Spikes

| Figure | Script | Command | Counts |
|---|---|---|---|
| Population rate by saccade type, ±1 s / ±5 s | `population_psth.py` (moved from `outputs/…/spikes/`) | `$PY development/ephys_analysis/talk_figures/population_psth.py outputs/talk_2026_12_07/spikes 1` (and `5`) | binocular 2,642, L-only 1,111, R-only 1,377 (all six blocks) |
| Head moving vs still | same | same | blocks 013, 015–018 (019's IMU is short). Head moving = \|gyro\| > 5 °/s within 50 ms |

### Videos

| Clip | Script | Command |
|---|---|---|
| One clip per event (right eye · arena · left eye, φ/θ/pupil traces, slowed by re-timing real frames) | `event_clips.py` | `$PY development/ephys_analysis/talk_figures/event_clips.py <block> --all-strikes --pre 3000 --post 2000 --slow 4`; `--trial N` / `--ms T` for the others |
| Every strike in one video, with LFP ch 18 | `strike_montage.py` | `$PY development/ephys_analysis/talk_figures/strike_montage.py` |

The clip list is in Channels `data-analysis/drafts/pv210-event-curation-2026-12-07.md`.

### Deck and diagrams

| Script | What |
|---|---|
| `build_deck_2026_12_07_v5.py` | builds the deck from the fifth outline, reusing the Feb 2026 deck |
| `diagrams_f_2026_12_07.py` | slide diagrams |
| `make_sync_flowchart.js`, `make_sync_flowchart_simple.js` | acquisition and sync flowcharts |
| `make_spectral_deck.js` | the 5-slide spectral deck |

## Known limits, as presented

- One animal, one day; blocks are the n.
- Left eye on the old DLC model: hazy, and its pupil size is about 1.7× noisier. Pupil states use the right eye.
- The biggest "saccades" (80–90°) are likely tracking errors.
- Head movement comes from the IMU only. 019's IMU covers half the block.
- Channel numbers aren't mapped to probe geometry.
