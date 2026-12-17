# Left eye on hazy videos: plan (2026-12-09)

The left eye (RPI_53 on PV_210) shows haze; its ellipses flicker or go missing while the right eye is fine.
This is a side-quest of the pipeline work: fix the left eye, and make a DLC change carry cleanly through a block.

## The chain a DLC change has to travel

```
DLC csv (per eye video, chosen by resolve_dlc_csv)
 -> BlockSync.read_dlc_data(threshold_to_use)   -> analysis/le_df.csv, re_df.csv
 -> jitter correction, LED-blink epochs, find_jittery_frames removal
 -> create_eye_data + export_eye_data_2d         -> left/right_eye_data.csv
 -> GUI Verify (manual)                          -> noise_epochs_<eye>.csv, *_degrees_raw_verified.csv
 -> GUI Saccades                                 -> saccade_events.csv, ...
 -> ephys_analysis (saccade_psth, ...)
```

Facts that shape the plan:

- `read_dlc_data` takes **one** threshold for both eyes. A left-only change needs a per-eye threshold.
- Defaults differ: `autosync_batch.py` uses 0.7, the GUI config (`config_io.py`) 0.95. Each block's
  `analysis/autosync_report.json` records what it got; check it before comparing.
- `resolve_dlc_csv` picks one csv among several in the eye folder, so a retrained model's csv can sit
  beside the old one (new scorer name), nothing overwritten.
- The sync does not change, so frame numbers stay; manual noise epochs stay valid. Everything from the
  ellipses down goes stale: eye data, verified tables, saccades, PSTHs.

## Step A: check one section (decides the rest)

One block, 1-2 minutes where the left eye fails.

1. Per frame, left vs right: number of pupil keypoints above 0.95 / 0.7 / 0.5 / 0.3.
2. Refit ellipses at each cutoff (`analysis/dlc_validation/ellipse_qc.py` takes `likelihood_p_cutoff`
   and gives fit residuals).
3. One clip: keypoints coloured by likelihood, the ellipse per cutoff side by side.

The question: does the haze **lower the likelihood of right points** (a lower cutoff fixes it) or
**move the points to wrong places** (a lower cutoff lets errors in; retrain)?

## Step B: if a lower cutoff is enough

- Add a per-eye threshold (left/right) to `read_dlc_data`, the batch and the GUI config.
- Re-run from DLC on the hazy blocks (below).

## Step C: if it is not

- Extract outlier frames from the hazy left-eye videos, across blocks (and animals if they share it).
- Label them, merge into the DLC project, train a new iteration.
- Analyze the left-eye videos only; the new csv goes beside the old one.
- Re-run from DLC on the processed blocks before new data (PV_210 days 1-2, 4) goes in.

## "Re-run from DLC": one step, one block, one eye

1. Move the current outputs from le_df/re_df down aside into `analysis/_superseded_<time>_<why>/`.
2. Refit with the chosen csv and threshold.
3. Re-apply jitter correction, LED-blink epochs and the manual noise epochs.
4. Rebuild the eye data.
5. Write `run_manifest.json` (commit, config, csv, threshold, counts) and mark Verify and saccades
   as needing a redo.

Follows the data-analysis rules: nothing is lost, runs come from a config, each leaves a manifest,
and nothing is written on the compute server without a yes for that command.
