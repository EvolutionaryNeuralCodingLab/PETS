# Batch preprocessing (headless)

`src/eye_tracking_system_tools/preprocessing/batch/` holds the steps that take a day of raw
blocks to "ready for verification and saccade detection" without someone at the GUI, plus
spike sorting. They were first run on PV_210, 2026-12-03 (day 3) on the lab's compute server.
The originals that ran then are kept unchanged in `development/ephys_analysis/server_batch/`.

```bash
python -m eye_tracking_system_tools.preprocessing.batch            # list the steps
python -m eye_tracking_system_tools.preprocessing.batch <step> --help
```

Every step **only adds** files. If a block already has a step's output, that block is skipped.
`autosync`, which rewrites the sync files, first copies every existing `analysis/*.csv` and
`*.json` to `analysis/_superseded_<time>_autosync/`. Nothing is deleted. On the server, `--root` defaults to `/media/sil1/Data/Nimrod/experiments`.
On the Mac, pass `--root /Volumes/Data/Nimrod/experiments`.

## Eye ↔ arena ↔ Open Ephys sync, in order

| # | Step | Where | Writes (per block) | Stops a block when |
|---|---|---|---|---|
| 1 | `oe_parse --line-map <ttl_manual_mapping.json>` | server | `oe_files/<rec>/events.csv`, `parsed_events.csv`, `ttl_manual_mapping.json` | the eye-line edge counts differ from the LE/RE frame counts by > `--tol` (1%), the eyes fit better swapped, or the arena line has no gap → **CHECK** |
| 2 | `brightness` | server | `analysis/eye_brightness_values_dict.pkl` (automatic ROI) | eye videos missing |
| 3 | `pick_jitter_rois` | **Mac** (opens the GUI's ROI dialog) | `analysis/jitter_rois.json` | you press Cancel |
| 4 | `jitter` | server | `analysis/jitter_report_dict.pkl` (the GUI's format) | no `jitter_rois.json` |
| 5 | `autosync` | server | the Sync tab's steps 2–5: final sync, DLC, jitter correction; `analysis/autosync_report.json` | < 5 LED blinks, < 90% of blinks within ±1 row of the median lag, or the lag drifts ≥ 1 row → **FLAGGED**, nothing written |

The line map in step 1 comes from one block that was checked by hand in the GUI's Manual TTL
dialog. For PV_210 it is block_012: Arena_TTL 2, L_eye_TTL 8, R_eye_TTL 7, LED_driver 1,
Arena_IR 4. Each block is then checked against that map, as the table describes.

After step 5, open the block in the preprocessing GUI to verify it and detect saccades.

## Spike sorting

| Step | What |
|---|---|
| `oe_to_kilosort_bin` | `.continuous` → int16 interleaved binary. Every record is placed by its timestamp: bin sample *i* = OE sample `first_timestamp + i`. `--blank-ttl 1` bridges the LED-driver edges (−1…+5 ms). |
| `run_kilosort4` | Kilosort 4 with every value from the lab's GUI backup of 2025-12-28. `--set k=v` changes one value; changes are written to `run_settings.json`. |
| `mark_artifacts` | TTL and whole-probe "jolt" stretches → `artifact_intervals.tsv`, `spikes_in_artifact.npy`. Kilosort's own files are not touched. |
| `ks_pipeline` | One block end to end ("fix1": `min_template_size 10, nt 61, artifact_threshold 3600`). Work happens on local disk; only the last step copies to `<Record Node>/spikeSorting/`, through a `.partial` folder. |
| `day_sort join / columns / split` | One sort for a whole day. `join` places the per-block binaries end to end, with 100 ms linear junctions. `columns` adds Phy columns. After curation, `split` writes each block's `spikeSorting/day_units_<tag>/`, with spike times in that block's own samples. |

The Kilosort steps need a Kilosort environment, which may not have the rest of PETS. Run
them by file path, `python <path>/run_kilosort4.py …`, since they import nothing from PETS.
`ks_pipeline` calls the other three by path.

PV_210 day 3: `day_units_2026-12-07`, 7 MUA units, used by `saccade_psth` in
[ephys_analysis.md](ephys_analysis.md).
