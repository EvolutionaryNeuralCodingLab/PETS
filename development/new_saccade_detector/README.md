# New saccade detector

A new detector, beside the old one, that finds every eye movement in a block, names its kind and says why. Built in stages on the branch `new-saccade-detector`. The old detector is never changed. In progress.

## Stage 1: safe start (2026-12-27)
`tests/test_old_saccade_detector_unchanged.py` checks that the old detector gives exactly what it gave before this work: every value of every column on the two sample blocks (2,889 and 1,186 events), and a made-up trace that needs no data.

- `tests/data/old_saccade_detector_fingerprint.json` holds counts and hashes only, because this repository is public. The full tables are saved beside it in `outputs/old_detector_baseline/`, which git ignores; `tests/old_detector_fingerprint.py` makes both.
- The hashes are exact, and were made on a Mac. Another kind of computer may round the last digit differently and fail without a real change.

## Stage 2: finding movements (2026-12-27)
`src/eye_tracking_system_tools/analysis/eye_movements.py`, with its settings in `configs/eye_movements.yaml`. It finds and measures; it does not yet judge bad data or name kinds, so its counts include movements beside lost frames.

- **Real video time.** The eye cameras run at about 62.4 frames a second and the synced table has 60 rows a second, so one row in 25 steps over a video frame. Speed is therefore in degrees per second, with the frame time measured from each trace. The threshold is 48 deg/s (0.8 deg per 60 Hz frame).
- **Roles beyond the plan:** `dip`, the one slow frame a movement was joined over, and `slow`, a frame of a movement that never crosses the threshold.
- **Slow movements** are found on the net movement over 5 frames. Known drifts of 1.5 to 4 deg are found whole from 12 deg/s up on PV_288 and from 6 deg/s up on PV_143; slower ones are found in part or not at all.
- **An ending has no fixed length** (Nimrod, 2026-12-27): it lasts while the eye clearly keeps moving the same way. The start still looks back 2 frames at most. When one noisy frame breaks an ending, the rest is a slow movement of its own, marked `continues_last` (7 to 8% of fast movements).

## Stage 3: setting aside bad data (2026-12-27)
`set_aside` in the same file works on the finished table, so a limit can change without finding the movements again. Every movement gets a `quality` (`good`, `small`, `suspect`, `artifact`), a `reason`, and `counted`. Nothing is removed.

- **Bridged:** a single lost frame, crossed fast and within 60 deg of every moving frame beside it, stays inside its movement. The lost frame has role `missing` and no speed.
- **Near a gap is not the same as not real.** On PV_288 the video confirms 83 to 92% of fast movements set aside for a gap, about as many as of the good ones (92 to 94%); on PV_143's left eye 39% against 91%. The rule also takes about a quarter of the movements over 20 deg on PV_288.

## Stage 4: naming the kinds (2026-12-27)
`analysis/eye_movement_kinds.py` names each movement and says why; `analysis/head_turn.py` learns, for each eye, what the eye does to make up for a head turn. The link is learned only from slow eye movement, and each movement is judged with a link learned from other parts of the block. `find_and_name(left, right, head)` runs everything.

- Two limits the plan did not have: the head must turn at least 0.5 deg, and must explain at least a quarter of the movement's size. The second moves many movements between `compensation`, `unclear` and `slow drift`, so it is reported with every run of `name_kinds.py`.
- The link gets the direction right far above chance, but predicts only 27% of the slow movement it was not learned from. Trust the direction, not the size.

## Stage 5: look at everything (2026-12-30)
**The camera's own motion had slipped through as eye movement**, so stage 5 was done twice. `src/.../analysis/camera_motion.py` now takes it out first: the skin around the eye is followed from frame to frame, and the pupil's raw position is corrected by it. This replaces the correction stored in the block's tables; nothing in the block is changed.

- **Lids.** The lids and the skin near them move with the eye, out to 160 to 210 px in six eyes of three animals (`lids.py`). Everything within 200 px is left out; with a smaller circle saccades came out 8 to 12% too small in three of the eyes.
- **Mirrored tables.** Older tables count x from the other side of the picture. The code finds out by itself, also in a hazy eye.
- **Jolts bend the picture**, because the camera reads it row by row. In such frames the shift may change with height, and is read at the eye.
- **Unknown steps.** When too few skin points agree, both frames count as lost, and no movement crosses them.
- **Limits changed here:** one lost frame is filled and the movement tagged `interpolated` (this replaces `bridged` from stage 3), longer gaps set aside only what touches them (`near_gap_frames: 1`), and a movement with a fast part needs 1.5 deg (`trust_limit_fast_deg`).
- **`one_eye_only`** (Nimrod, 2026-12-30) flags saccades during which the other eye was tracked and stood still. They are counted. The video confirmed 28 of 91 on three blocks, so check them before saying anything about eyes that move separately.
- `least_speed_deg_s` is a fixed lower speed limit for endings, not used unless it is set.

**Against the old detector**, event by event, on three blocks (`compare.py`): 37 to 51% of its marks are still saccades. Its net size is 62 to 80% of what the video shows, because the first step is left out; the new size is 95%.

The page holds video frames, so it stays off GitHub.

## Files
| File | What it does |
|---|---|
| `tests/test_eye_movements.py`, `tests/test_camera_motion.py` | made-up traces and films with exact answers, and known movements in the quiet parts of the sample blocks |
| `tests/known_movements.py` | the longer table of the same, for any setting |
| `clean_traces.py` | the camera's motion measured and taken out, one eye at a time (1 to 2 minutes; longer from a network drive) |
| `check_cleaning.py` | a second measure of camera and pupil, by matching patches between a movement's first and last frame |
| `compare.py` | old and new detector, event by event |
| `evidence.py` | what each limit does |
| `lids.py` | how far from the pupil the skin moves with the eye |
| `formats.py` | CSV, pickle and JSON, timed |
| `cut_examples.py`, `explain.py`, `make_page.py`, `page.html` | the review page |
| `dark_pupil.py` | an older second measure of the pupil; fails in a hazy eye |
| `name_kinds.py` | the kinds on one block, against chance, and with the Kerr reference moved |
| `kerr.py` | the angles with the Kerr reference moved |
| `run_block.py`, `examples.py`, `kind_examples.py` | stages 2 and 4, on the stored traces |
| `set_aside.py`, `bridged.py` | stage 3. They need the code as it was at commit f2c70bf, and no longer run |

Order for the page: `clean_traces.py`, `check_cleaning.py` and `lids.py` for each eye; `compare.py`, `evidence.py`, `name_kinds.py`, `explain.py` and `cut_examples.py` for each block; `formats.py`; then `make_page.py <file>`. Another block can be added in `outputs/new_saccade_detector/extra_blocks.json`, which git ignores.

## Running it
PETS may be installed from another folder, so point Python at this one:

```bash
PYTHONPATH=$PWD:$PWD/src python -m pytest -q tests/test_old_saccade_detector_unchanged.py tests/test_eye_movements.py tests/test_eye_movement_kinds.py tests/test_camera_motion.py
```

The sample blocks are read from `~/sample_data`, or from `PETS_SAMPLE_DATA`.
