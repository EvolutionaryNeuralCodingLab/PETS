# Ephys analysis: saccades, LFP, spikes, eye-defined states

`src/eye_tracking_system_tools/ephys_analysis/` turns synced, saccade-detected PETS blocks into
the figures and tables of the progress report of 2026-12-07, and of the paper. All settings
come from one YAML config, and every run writes down what it used.

```bash
python -m eye_tracking_system_tools.ephys_analysis --config configs/ephys_analysis_PV_210.yaml \
    [--only saccade_lfp spectral_states] [--tag <name>] [--results-root <dir>] [--dry-run]
python -m eye_tracking_system_tools.ephys_analysis --config ... --cache-only    # LFP caches only
```

## Where things go

| What | Where | Notes |
|---|---|---|
| LFP cache, one per block | `<block>/analysis/ephys_analysis/lfp_1000hz.npz` (+ `.json`) | Built once (`resample_poly` to 1 kHz, all 32 channels). Never overwritten; delete it by hand to rebuild. |
| One run | `<root>/<animal>/_analysis/ephys_analysis/<analysis>/<YYYY-MM-DD>_<tag>/` | Refused if the folder exists. Written to `<folder>.partial` and renamed only when complete. |
| What a run used | `run_manifest.json` and `README.md` in the run folder | git commit and dirty state, package versions, the full config, each input file's size and time, counts, notes |

The blocks themselves are only read.

## Time base

- `ms_axis` = Open Ephys sample (counted from the block's first sample) / 20. LFP cache sample *k* is ms *k*.
- `saccade_start_timestamp / 20` = `saccade_on_ms` exactly.
- `spike_times.npy` (from `day_sort split`) holds samples of the block's own binary, with the same origin.
- Arena events (bug trials, strikes) come from the arena's own frame clock (`Arena_TTL`), mapped
  to `ms_axis` through the block's sync table.

## The analyses

Defaults are in `config.py` and are the progress-report settings. A config lists only what differs.

| Analysis | What | Main settings |
|---|---|---|
| `saccade_lfp` | Saccade-triggered LFP per channel: concurrent, mono L, mono R on one axis; mean ± SEM | band 1–40 Hz (3rd-order zero-phase Butterworth); windows ±1 s, ±5 s; baseline −300…−100 ms; trials past 5 robust SD dropped; "large" = top 30% by size **within block and group**; saccades within 10 s of a strike dropped; `channel_pick` scores every channel |
| `saccade_psth` | Saccade-triggered population rate (pooled MUA units), by type and head moving vs still | 10 ms bins, Gaussian smoothing sd 2 bins (reflect pad); head moving = IMU gyro > 5 °/s within ±50 ms; blocks whose IMU doesn't span the arena video are left out |
| `spectral_states` | LFP spectrum in eye-defined states, with controls and a head-movement reference | see below |
| `bug_saccade_lfp` | LFP and spectrogram around the first large saccade after each bug appearance, catch trials, a zoom | "large" = top 30% **of the whole block**, all groups; −5…+20 s; band 0.5–40 Hz |
| `peri_event_rate` | Saccade rate around bug appearance and around strikes | ±5 s, 250 ms bins |

### Eye-defined states (`spectral_states`)

- Everything on a 100 ms grid. Grid points within 10 s of a strike, or where the LFP is
  flagged, are left out. So is any time when either eye is untracked: both eyes must be
  tracked in more than 90% of a 2 s Gaussian window.
- **Saccade rate**: onsets smoothed with sd 1 s. **Pupil**: right eye `major_ax`, gaps
  ≤ 500 ms bridged, smoothed with sd 0.5 s, z-scored over the block.
- **Low** state: the signal is at or below its 30th percentile. **High** state: at or above
  its 70th. In both cases it must stay there for more than 3 s.
- Spectra: 2 s Hann windows with a 1 s step. A window is dropped if any sample exceeds 8×
  that channel's robust SD.
- Controls use 0.5 s windows with a 250 ms step:
  - no saccade within 300 ms of the window;
  - head still (< 5 °/s) vs moving (> 20 °/s);
  - common average reference, leaving out ch 7, 8 and 25.
- Bands: δ 1–4, θ 4–8, α 8–13, β 13–30, γ 30–80, high γ 80–200 Hz. Low vs high is compared
  with a Wilcoxon test across blocks.

## Choices that differ between analyses (kept, on purpose, as the progress report ran them)

The progress-report analyses were written separately. They don't all pick saccades the same
way. The package keeps each one's choice as a setting, so the report figures are reproduced
exactly. A new analysis should choose explicitly.

| Setting | `saccade_lfp`, `spectral_states`, `bug_saccade_lfp` | `saccade_psth` |
|---|---|---|
| `pair_onset` (a concurrent pair's time) | `earliest` of the two eyes | `L` (the left eye's row) |
| `pair_requires_both` | true | false |
| `strike_exclusion_ms` | 10 000 | none |

"Large" also differs: within block and group in `saccade_lfp`, but over the whole block in
`bug_saccade_lfp`.

## Known data issues

- **`peri_event_rate` with `table: synced` counts concurrent saccades only.**
  `saccade_synced.csv` holds only the concurrent (binocular) pairs. So the report's
  "right-eye" saccade rate around bugs and strikes was the rate of **binocular saccades,
  timed by the right eye**, not of all right-eye saccades. `table: events` (`saccade_events.csv`)
  gives every saccade of the chosen eye.
- IMU: `saccade_psth` puts the IMU on the arena's frame clock (`Arena_TTL`). It needs an IMU
  file that spans the whole arena video, so PV_210 block_019 is left out. `spectral_states`
  uses `ms_axis` and has no such need.
- If a block has more than one IMU file, the one named after the top camera is used.
- `bad_detections` in the saccade tables: rows marked True are dropped. All values are False
  on PV_210 day 3, so it removes nothing there.

## Reproducing the 2026-12-07 progress report

`configs/ephys_analysis_PV_210.yaml` with `--tag progress_report_2026-12-07` reproduces:

- the saccade LFP, PSTH, spectral-state and bug-appearance figures of
  [progress_report_2026-12-07.md](progress_report_2026-12-07.md),
- on PV_210 day 3 (2026_12_03), blocks 013, 015–019.

`tests/test_ephys_analysis_pv210.py` checks the counts and curves against the stored report
outputs. It is skipped when the lab drive isn't mounted. The report's own scripts stay, as they
ran, in `development/ephys_analysis/talk_figures/`.

Day 1–2 and day 4 enter only through this package: add their blocks to a config.

## Videos

`ephys_analysis.video` makes synchronized eye | arena | eye videos with traces and events. They
are read-only on the blocks.

```bash
python -m eye_tracking_system_tools.ephys_analysis.video.event_clips <block> --list
python -m eye_tracking_system_tools.ephys_analysis.video.event_clips <block> --strike 1 --slow 4
python -m eye_tracking_system_tools.ephys_analysis.video.strike_montage --day-dir <day> --blocks 013 015 --channel 18
```
